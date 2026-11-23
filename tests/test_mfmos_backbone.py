"""MF-MOS block parity, shared layouts and historical checkpoint compatibility."""
import ast
import copy
import datetime
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Tuple
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]
from helper.mos_backbone import backbone_settings
from mos_models import build_mos_model
from mos_models.salsanext_parts import ResContextBlock, ResBlock, UpBlock, SalsaNextEncoder, SalsaNextDecoder
from test_mfmos_residual import config, make_fixture
import generate_mfmos_residuals as preparation
import train_temporal_mos_e2e as trainer
import evaluate_mos_benchmark as benchmark


def strip_config(variant='attention'):
    cfg = config(variant)
    cfg['model_params'].update(grid_height=32, grid_width=256)
    cfg['mos_model_params'].update(backbone_variant='mfmos_motion', dropout=.2)
    return cfg


def distributed_strip_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=2,
                            timeout=datetime.timedelta(seconds=90))
    try:
        for variant in ('stack','attention','range'):
            cfg = strip_config('stack' if variant == 'stack' else 'attention')
            if variant == 'range':
                cfg['mos_model_params'].update(name='salsanext_temporal_e2e',in_channels=5)
                cfg['mos_data_params'].update(input_mode='range_xyz_intensity',normalization='paper_normalization',previous_offsets=[8])
            torch.manual_seed(17)
            model = trainer.wrap_distributed(build_mos_model(cfg),torch.device('cpu'))
            generator = torch.Generator().manual_seed(rank+9)
            samples = []
            for i in range(3):
                if variant == 'range':
                    x = torch.rand(2,5,32,256,generator=generator)
                    valid = torch.ones(2,32,256,dtype=torch.bool)
                    offset = torch.tensor([-.8,0.])
                else:
                    x = torch.rand(8,32,256,generator=generator)
                    valid = torch.ones_like(x,dtype=torch.bool)
                    offset = torch.tensor([1,4,7,10,13,16,19,22.])
                samples.append((x,valid,offset,torch.randint(2,(32,256),generator=generator),
                                dict(seq_id='00',frame_stem=str(i),residual_stride=3)))
            loader = torch.utils.data.DataLoader(samples,batch_size=1)
            criterion = trainer.make_criterion(cfg,torch.device('cpu'))
            optimizer = trainer.make_optimizer(model.parameters(),cfg['mos_train_params'])
            for _ in range(2):
                result = trainer.run_phase(model,loader,criterion,torch.device('cpu'),optimizer,
                    torch.amp.GradScaler('cuda',enabled=False),accumulation=2,max_batches=2)
                assert result['samples'] == 4
            digest = hashlib.sha256(torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy().tobytes()).hexdigest()
            digests = [None,None]
            dist.all_gather_object(digests,digest)
            assert len(set(digests)) == 1
            val = torch.utils.data.DataLoader(samples if rank == 0 else samples[:1],batch_size=1)
            assert trainer.run_phase(model,val,criterion,torch.device('cpu'))['samples'] == 4
    finally:
        dist.destroy_process_group()


class MFMOSBackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT/'tests/reference/mfmos_baseblocks.py'
        data = path.read_bytes()
        cls.reference_blob = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        tree = ast.parse(data)
        nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                 and n.name in {'ResContextBlock', 'ResBlock', 'UpBlock', 'pixelshuffle'}]
        for node in nodes:
            node.decorator_list = []
        cls.reference = dict(torch=torch, nn=nn, F=torch.nn.functional, Tuple=Tuple)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), cls.reference)

    def test_upstream_blocks_forward_and_backward(self):
        self.assertEqual(self.reference_blob, 'c32678616d5e4c600c47663b077adacd7f4185ca')
        cases = [
            (ResContextBlock(8,32), self.reference['ResContextBlock'](8,32), [(2,8,8,32)]),
            (ResBlock(32,64,.2,kernel_size=(2,4),pool_stride=(2,4),pool_padding=0),
             self.reference['ResBlock'](32,64,.2,kernel_size=(2,4)), [(2,32,8,32)]),
            (ResBlock(256,256,.2,pooling=False),
             self.reference['ResBlock'](256,256,.2,pooling=False), [(2,256,2,1)]),
            (UpBlock(256,128,.2,upsample_factor=(2,4)),
             self.reference['UpBlock'](256,128,.2), [(2,256,2,1),(2,256,4,4)]),
        ]
        for actual, expected, shapes in cases:
            with self.subTest(block=type(actual).__name__, shapes=shapes):
                expected.load_state_dict(actual.state_dict(), strict=True)
                actual.eval(); expected.eval()
                inputs = [torch.randn(shape, requires_grad=True) for shape in shapes]
                reference_inputs = [x.detach().clone().requires_grad_() for x in inputs]
                a, b = actual(*inputs), expected(*reference_inputs)
                a = a if isinstance(a, tuple) else (a,)
                b = b if isinstance(b, tuple) else (b,)
                for output, reference in zip(a, b):
                    torch.testing.assert_close(output, reference, atol=0, rtol=0)
                sum(x.square().mean() for x in a).backward()
                sum(x.square().mean() for x in b).backward()
                for x, y in zip(inputs, reference_inputs):
                    torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0)
                for x, y in zip(actual.parameters(), expected.parameters()):
                    torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0)

    def test_full_resolution_shapes_and_legacy_state(self):
        with torch.device('meta'):
            encoder = SalsaNextEncoder(8,.2,'mfmos_motion')
            decoder = SalsaNextDecoder(2,.2,'mfmos_motion')
            z, skips = encoder(torch.empty(1,8,64,2048))
            self.assertEqual(z.shape, (1,256,4,8))
            self.assertEqual([s.shape[-2:] for s in skips], [(64,2048),(32,512),(16,128),(8,32)])
            self.assertEqual(decoder(z,skips).shape, (1,2,64,2048))
            self.assertEqual(decoder.up_block1.conv1.in_channels, 288)
        torch.manual_seed(81)
        default = SalsaNextEncoder(5,.1)
        torch.manual_seed(81)
        explicit = SalsaNextEncoder(5,.1,'legacy')
        self.assertEqual(set(default.state_dict()), set(explicit.state_dict()))
        self.assertIn('down_cntx3.conv1.weight', default.state_dict())
        for name, value in default.state_dict().items():
            torch.testing.assert_close(value, explicit.state_dict()[name], atol=0, rtol=0)
        with self.assertRaises(RuntimeError):
            SalsaNextEncoder(5,.1,'mfmos_motion').load_state_dict(default.state_dict(),strict=True)

    def test_all_input_paths_backward_and_reconstruction(self):
        for variant in ('stack', 'attention', 'range'):
            cfg = strip_config('stack' if variant == 'stack' else 'attention')
            if variant == 'range':
                cfg['mos_model_params'].update(name='salsanext_temporal_e2e',in_channels=5)
                cfg['mos_data_params'].update(input_mode='range_xyz_intensity',normalization='paper_normalization',previous_offsets=[8])
            model = build_mos_model(cfg)
            if variant == 'range':
                x = torch.rand(1,2,5,32,256)
                valid = torch.ones(1,2,32,256,dtype=torch.bool)
                offset = torch.tensor([[-.8,0.]])
            else:
                x = torch.rand(1,8,32,256)
                valid = torch.ones_like(x,dtype=torch.bool)
                offset = torch.tensor([[1,4,7,10,13,16,19,22.]])
            logits = model(x,valid,offset)
            self.assertEqual(logits.shape,(1,2,32,256))
            nn.functional.cross_entropy(logits,torch.randint(2,(1,32,256))).backward()
            self.assertEqual(trainer.gradient_health(model),dict(missing=[],nonfinite=[],inactive_modules=[]))
            restored = build_mos_model(cfg)
            restored.load_state_dict(model.state_dict(),strict=True)
            model.eval(); restored.eval()
            with torch.no_grad():
                torch.testing.assert_close(model(x,valid,offset),restored(x,valid,offset),atol=0,rtol=0)
                self.assertTrue(torch.isfinite(model(x*0,valid & False,offset)).all())

    def test_current_bottleneck_movable_head(self):
        cfg = strip_config()
        cfg['mos_model_params'].update(name='salsanext_temporal_e2e',in_channels=5,
                                      movable_branch='current_bottleneck',semantic_fusion='none')
        cfg['mos_data_params'].update(input_mode='range_xyz_intensity',normalization='paper_normalization',previous_offsets=[8])
        cfg['mos_auxiliary'] = dict(enabled=True,task='movable')
        model = build_mos_model(cfg)
        logits, aux = model(torch.rand(1,2,5,32,256),torch.ones(1,2,32,256,dtype=torch.bool),
                            torch.tensor([[-.8,0.]]),return_aux=True)
        self.assertEqual(logits.shape,aux.shape)
        (logits.square().mean()+aux.square().mean()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_invalid_grid_pretraining_and_resume_mismatch(self):
        cfg = strip_config()
        cfg['model_params']['grid_width'] = 64
        with self.assertRaisesRegex(ValueError,'256'):
            build_mos_model(cfg)
        cfg = strip_config()
        cfg['mos_train_params']['pretrained_path'] = 'old-mae.pt'
        with self.assertRaisesRegex(ValueError,'from scratch'):
            backbone_settings(cfg)
        cfg = strip_config()
        with self.assertRaisesRegex(ValueError,'Resume config mismatch'):
            trainer.validate_resume_model_params(config(),cfg)
        cfg = config()
        explicit = copy.deepcopy(cfg)
        explicit['mos_model_params']['backbone_variant']='legacy'
        trainer.validate_resume_model_params(cfg,explicit)

    def test_new_comparison_configs(self):
        for name in ('residual_stack','residual_attention','temporal_e2e'):
            path = ROOT/f'src/configs/mos_semanticKitti_{name}_mfmos_motion.yaml'
            _, cfg = trainer.read_config(path)
            self.assertEqual(backbone_settings(cfg),'mfmos_motion')
            self.assertEqual(cfg['mos_model_params']['dropout'],.2)
            self.assertFalse(cfg['mos_augmentation']['enabled'])
            self.assertEqual(cfg['mos_train_params']['batch_size'],8)
            self.assertEqual(cfg['mos_train_params']['gradient_accumulation'],1)
            self.assertEqual(cfg['mos_train_params']['num_workers'],2)

    def test_training_resume_and_benchmark_checkpoint(self):
        with tempfile.TemporaryDirectory(prefix='mfmos-strip-train-') as temporary:
            cfg, path = make_fixture(Path(temporary)/'sequences')
            cfg['model_params'].update(grid_height=32,grid_width=256)
            cfg['mos_model_params'].update(backbone_variant='mfmos_motion',dropout=.2)
            path.write_text(yaml.safe_dump(cfg))
            preparation.main(['--cfg_path',str(path),'--splits','train','val'])
            args = SimpleNamespace(cfg_path=str(path),log_root=temporary+'/runs',pretrained_path=None,
                dataset_root=None,resume=None,epochs=1,batch_size=1,num_workers=0,max_batches=1,
                dry_run=False,diagnose_validation=False)
            trainer.train(args,torch.device('cpu'))
            checkpoint = next(Path(args.log_root).glob('*/checkpoints/last.pt'))
            saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
            self.assertEqual(saved['config']['run_metadata']['backbone']['pooling_stride'],[2,4])
            self.assertEqual(saved['epoch'],1)
            model, loaded_cfg, _ = benchmark.load_adapter(checkpoint,torch.device('cpu'))
            self.assertEqual(loaded_cfg['mos_model_params']['backbone_variant'],'mfmos_motion')
            args.resume = str(checkpoint)
            args.log_root = temporary+'/resumed'
            args.epochs = 2
            trainer.train(args,torch.device('cpu'))
            resumed = next(Path(args.log_root).glob('*/checkpoints/last.pt'))
            self.assertEqual(torch.load(resumed,map_location='cpu',weights_only=False)['epoch'],2)

    def test_two_rank_accumulation_and_uneven_validation(self):
        with tempfile.TemporaryDirectory(prefix='mfmos-strip-ddp-') as temporary:
            mp.spawn(distributed_strip_worker,args=(temporary+'/rendezvous',),nprocs=2,join=True)


if __name__ == '__main__':
    unittest.main()
