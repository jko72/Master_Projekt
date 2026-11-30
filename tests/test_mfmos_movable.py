"""Author parity, switch compatibility, data/gradient contracts and DDP training."""
import ast
import copy
import csv
import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]
from helper.mfmos_movable import (author_module, author_movable_weights, MFMOSMovableLoss,
                                  movable_counts, REFERENCE_ROOT)
from helper.mos_auxiliary import validate_auxiliary_config, corrected_task_loss
from helper.mos_eval_utils import metrics_from_counts
from mos_models import build_mos_model
from mos_models.mfmos_movable import MFMOSMovableBranch, MFMOSGuidance
import train_temporal_mos_e2e as trainer
import evaluate_mos_benchmark as benchmark
from test_mfmos_residual import make_fixture


def config(enabled=True):
    cfg = yaml.safe_load((ROOT/'src/configs/mos_semanticKitti_temporal_e2e_mfmos_movable.yaml').read_text())
    cfg['model_params'].update(grid_height=32, grid_width=256)
    cfg['mos_auxiliary']['enabled'] = enabled
    cfg['mos_train_params'].update(batch_size=1, num_workers=0)
    cfg['mos_log_params']['use_tensorboard'] = False
    return cfg


def example(batch=1):
    return (torch.randn(batch, 2, 5, 32, 256), torch.ones(batch, 2, 32, 256, dtype=torch.bool),
            torch.tensor([[-.8, 0.]]).expand(batch, 2))


def ddp_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + rendezvous, rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=120))
    try:
        cfg = config()
        torch.manual_seed(120 + rank)
        model = trainer.wrap_distributed(build_mos_model(cfg), torch.device('cpu'))
        criterion = trainer.make_criterion(cfg, torch.device('cpu'))
        optimizer = trainer.make_optimizer(model.parameters(), cfg['mos_train_params'])
        samples = []
        for i in range(3):
            x, valid, dt = (v[0] for v in example())
            mos = torch.randint(2, (32, 256))
            movable = torch.randint(1, 3, (32, 256))
            # Exercise an empty local auxiliary target with a labeled other rank.
            if rank == 1 and i == 0:
                movable.zero_()
            samples.append((x, valid, dt, mos, movable, dict(seq_id='00', frame_stem=str(i))))
        loader = torch.utils.data.DataLoader(samples, batch_size=1)
        for _ in range(2):
            result = trainer.run_phase(model, loader, criterion, torch.device('cpu'), optimizer,
                torch.amp.GradScaler('cuda', enabled=False), accumulation=2)
            assert result['samples'] == 6 and result['movable_num_classes'] == 3
            assert np.isfinite(result['multitask_loss_total'])
        digest = hashlib.sha256(torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy().tobytes()).hexdigest()
        digests = [None, None]
        dist.all_gather_object(digests, digest)
        assert len(set(digests)) == 1
        # No padding duplicates; unequal val shards must not deadlock.
        val = torch.utils.data.DataLoader(samples if rank == 0 else samples[:1], batch_size=1)
        result = trainer.run_phase(model, val, criterion, torch.device('cpu'))
        assert result['samples'] == 4
    finally:
        dist.destroy_process_group()


class MFMOSMovableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        tree = ast.parse((REFERENCE_ROOT/'reference_mfmos.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MFMOS')
        b = author_module('baseblocks')
        namespace = dict(torch=torch, nn=nn, F=torch.nn.functional,
                         MetaKernel=b.MetaKernel, ResContextBlock=b.ResContextBlock,
                         ResBlock=b.ResBlock, UpBlock=b.UpBlock)
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'reference_mfmos.py', 'exec'), namespace)
        cls.reference_class = namespace['MFMOS']

    def reference(self, batch=2):
        params = dict(train=dict(batch_size=batch, n_input_scans=8),
                      dataset=dict(sensor=dict(img_prop=dict(height=32, width=256))))
        return self.reference_class(3, 3, params).eval()

    def test_pinned_author_sources(self):
        expected = dict(baseblocks='e318145f6d3293c78656d318c6cb9f273d694300bd91dcf4c2f0ce5107d61710',
            lovasz_softmax='a4ca34b34da63cdde785e418f99b9c58f41a10be24497251eeab81627a137b08',
            reference_mfmos='0cf74c061cb708ef750307e6856d1ba90a02171b4a1b808efef067066ad9f0e1')
        for name, digest in expected.items():
            self.assertEqual(hashlib.sha256((REFERENCE_ROOT/(name+'.py')).read_bytes()).hexdigest(), digest)

    def test_semantic_branch_outputs_and_gradients_match_author(self):
        reference = self.reference()
        actual = MFMOSMovableBranch().eval()
        actual.load_state_dict({k: reference.state_dict()[k] for k in actual.state_dict()}, strict=True)
        image = torch.randn(2, 13, 32, 256, requires_grad=True)
        current = image[:, :5].detach().clone().requires_grad_()
        expected = reference(image)[2]
        logits, levels = actual(current)
        torch.testing.assert_close(logits.softmax(1), expected, atol=0, rtol=0)
        self.assertEqual([tuple(v.shape[1:]) for v in levels],
            [(32,32,256),(64,16,64),(128,8,16),(256,4,4),(256,2,1)])
        logits.softmax(1).square().mean().backward()
        expected.square().mean().backward()
        torch.testing.assert_close(current.grad, image.grad[:, :5], atol=0, rtol=0)
        for name, p in actual.named_parameters():
            torch.testing.assert_close(p.grad, dict(reference.named_parameters())[name].grad, atol=0, rtol=0)
        # Runtime batches are not fixed to the constructor's num_batch=1.
        self.assertEqual(actual(torch.randn(1,5,32,256))[0].shape, (1,3,32,256))

    def test_all_five_mga_operations_match_author_forward_backward(self):
        reference, actual = self.reference(), MFMOSGuidance()
        actual.load_state_dict({k: reference.state_dict()[k] for k in actual.state_dict()}, strict=True)
        for level, (name, channels) in enumerate(zip(actual.names, (32,64,128,256,256))):
            motion = torch.randn(2,channels,4,8,requires_grad=True)
            semantic = torch.randn_like(motion,requires_grad=True)
            m, s = (v.detach().clone().requires_grad_() for v in (motion,semantic))
            expected = reference.encoder_attention_module_MGA_tmc(m,s,
                getattr(reference,'conv1x1_'+name+'_channel_wise'), getattr(reference,'conv1x1_'+name+'_spatial'))
            result = actual(motion,semantic,level)
            torch.testing.assert_close(result,expected,atol=0,rtol=0)
            result.square().mean().backward();expected.square().mean().backward()
            torch.testing.assert_close(motion.grad,m.grad,atol=0,rtol=0)
            torch.testing.assert_close(semantic.grad,s.grad,atol=0,rtol=0)

    def test_loss_formula_weights_gradients_and_edge_cases(self):
        criterion = MFMOSMovableLoss()
        data = yaml.safe_load((REFERENCE_ROOT/'semantic-kitti-mos.raw.yaml').read_text())
        weights = torch.zeros(3)
        for label, frequency in data['content'].items():
            weights[data['movable_learning_map'][label]] += frequency
        weights = 1/(weights+.001);weights[0] = 0
        torch.testing.assert_close(weights, author_movable_weights(), atol=0, rtol=0)
        for extreme in (False, True):
            x = (torch.randn(2,3,4,8) * (100 if extreme else 1)).requires_grad_()
            y = torch.randint(0,3,(2,4,8));y[:,0] = 0
            clone = x.detach().clone().requires_grad_();prob = clone.softmax(1)
            expected = nn.NLLLoss(weight=weights.double())(prob.clamp(min=1e-8).log().double(),y).float()
            expected = expected + author_module('lovasz_softmax').Lovasz_softmax(ignore=0)(prob,y)
            result = criterion(x,y)
            torch.testing.assert_close(result,expected,atol=0,rtol=0)
            result.backward();expected.backward()
            torch.testing.assert_close(x.grad,clone.grad,atol=0,rtol=0)
            torch.testing.assert_close(corrected_task_loss(criterion,criterion.components(x,y),y),result,atol=0,rtol=0)
        for labels in (torch.zeros(1,2,2,dtype=torch.long),torch.tensor([[[0,0],[0,2]]])):
            x = torch.randn(1,3,2,2,requires_grad=True)
            result = criterion(x,labels);result.backward()
            self.assertTrue(torch.isfinite(result) and torch.isfinite(x.grad).all())

    def test_switch_off_checkpoint_and_initialization_compatibility(self):
        cfg = config()
        baseline = copy.deepcopy(cfg);baseline.pop('mos_auxiliary')
        torch.manual_seed(42);old = build_mos_model(baseline);rng = torch.get_rng_state()
        torch.manual_seed(42);off = build_mos_model(config(False))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(set(old.state_dict()),set(off.state_dict()))
        off.load_state_dict(old.state_dict(),strict=True)
        torch.manual_seed(42);on = build_mos_model(cfg)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for name, value in old.state_dict().items():
            torch.testing.assert_close(value,on.state_dict()[name],atol=0,rtol=0)
        old.eval();off.eval();inputs=example()
        with torch.no_grad():
            torch.testing.assert_close(old(*inputs),off(*inputs),atol=0,rtol=0)
        self.assertFalse(hasattr(off,'mfmos_movable'))

    def test_current_only_semantics_guidance_placement_and_inference_decoder(self):
        model = build_mos_model(config()).eval()
        calls=[];head_calls=[]
        h=model.mfmos_guidance.register_forward_hook(lambda m,a,o:calls.append((a[2],tuple(o.shape))))
        d=model.mfmos_movable.movable_logits.register_forward_hook(lambda *a:head_calls.append(1))
        inputs=example(2)
        with torch.no_grad():
            mos, bank=model(*inputs,return_feature_bank=True)
            self.assertEqual(len(head_calls),1)
            normal_calls=calls[:]
            changed=inputs[0].clone();changed[:,0]=torch.randn_like(changed[:,0])*10
            _,aux=model(*inputs,return_aux=True)
            _,aux_changed=model(changed,*inputs[1:],return_aux=True)
            torch.testing.assert_close(aux,aux_changed,atol=0,rtol=0)
            raw,_=model.encoder(inputs[0].reshape(4,5,32,256))
            torch.testing.assert_close(bank['encoded'][:,0],raw.reshape(2,2,256,2,1)[:,0],atol=0,rtol=0)
            for mode in ('full','mask_history','copy_current','bypass_temporal','shuffle_history'):
                pred=model.feature_usage_probe(bank,mode,torch.tensor([1,0]) if mode=='shuffle_history' else None)
                self.assertTrue(torch.isfinite(pred).all())
                if mode=='full':torch.testing.assert_close(pred,mos,atol=0,rtol=0)
        self.assertEqual([x[0] for x in normal_calls],list(range(5)))
        h.remove();d.remove()
        restored=build_mos_model(config()).eval();restored.load_state_dict(model.state_dict(),strict=True)
        with torch.no_grad():torch.testing.assert_close(restored(*inputs),model(*inputs),atol=0,rtol=0)

    def test_mos_and_movable_gradient_routes(self):
        model=build_mos_model(config()).eval();inputs=example()
        mos,aux=model(*inputs,return_aux=True)
        mos.square().mean().backward(retain_graph=True)
        self.assertGreater(float(model.mfmos_movable.downCntx.conv1.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.mfmos_guidance.conv1x1_conv1_spatial.weight.grad.abs().sum()),0)
        self.assertIsNone(model.mfmos_movable.movable_logits.weight.grad)
        model.zero_grad(set_to_none=True)
        aux.square().mean().backward()
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in model.temporal.parameters()))
        self.assertGreater(float(model.mfmos_movable.movable_logits.weight.grad.abs().sum()),0)

    def test_data_targets_and_standard_train_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            make_fixture(temporary)
            # Include unmovable, movable, moving and ignored raw semantics.
            for p in Path(temporary).glob('*/labels/*.label'):
                ids=np.resize(np.array([0,1,9,10,16,252],dtype=np.uint32),250)
                ids.tofile(p)
            cfg=config();cfg['dataset_path']=temporary
            cfg['mos_data_params'].update(train_sequences=['00'],val_sequences=['08'],test_sequences=['11'])
            loader=trainer.make_loader(cfg,'train',2,0,torch.device('cpu'))
            batch=next(iter(loader))
            self.assertEqual(len(batch),6)
            self.assertEqual(set(batch[4].unique().tolist()),{0,1,2})
            self.assertTrue(set(batch[3].unique().tolist()).issubset({-1,0,1}))
            off=copy.deepcopy(cfg);off['mos_auxiliary']['enabled']=False
            disabled=trainer.make_loader(off,'val',1,0,torch.device('cpu'))
            enabled=trainer.make_loader(cfg,'val',1,0,torch.device('cpu'))
            a,b=next(iter(disabled)),next(iter(enabled))
            for i in (0,1,2,3):torch.testing.assert_close(a[i],b[i],atol=0,rtol=0)
            model=build_mos_model(cfg);criterion=trainer.make_criterion(cfg,torch.device('cpu'))
            optimizer=trainer.make_optimizer(model.parameters(),cfg['mos_train_params'])
            result=trainer.run_phase(model,loader,criterion,torch.device('cpu'),optimizer,
                torch.amp.GradScaler('cuda',enabled=False),max_batches=2)
            self.assertTrue(np.isfinite(result['multitask_loss_total']))
            # run_phase intentionally clears gradients after each optimizer step.
            trainer.dry_run_step(model,*example(),torch.randint(2,(1,32,256)),criterion,optimizer,
                torch.amp.GradScaler('cuda',enabled=False),torch.device('cpu'),False,torch.float16)
            trainer.run_phase(model,enabled,criterion,torch.device('cpu'),max_batches=1)
            test=trainer.make_loader(cfg,'test',1,0,torch.device('cpu'))
            sample=next(iter(test));self.assertIsNone(sample[3]);self.assertIsNone(sample[4])
            model.eval()
            with torch.no_grad():self.assertEqual(model(*sample[:3]).shape,(1,2,32,256))
            checkpoint=Path(temporary)/'new.pt'
            torch.save(dict(config=cfg,model_state_dict=model.state_dict(),epoch=1),checkpoint)
            loaded,_,_=benchmark.load_adapter(checkpoint,torch.device('cpu'))
            self.assertEqual(loaded.movable_mode,'mfmos')

    def test_metric_ignore_predictions_and_configuration_guards(self):
        pred=torch.tensor([0,1,2,2,1,0]);target=torch.tensor([1,1,2,1,2,0])
        counts=movable_counts(pred,target)
        self.assertEqual([counts[k] for k in ('tp_moving','fp_moving','fn_moving','tn_static')],[1,1,1,1])
        self.assertEqual(counts['ignored_predictions_on_labeled_pixels'],1)
        self.assertAlmostEqual(metrics_from_counts(counts)['moving_iou'],1/3,places=7)
        for key,value in [('temporal_skip2',True),('semantic_fusion','bottleneck_gate'),
                          ('num_classes',3),('backbone_variant','legacy'),('dropout',.1)]:
            cfg=config();cfg['mos_model_params'][key]=value
            with self.assertRaises(ValueError):build_mos_model(cfg)
        for key,value in [('amp',True),('pretrained_path','old.pt')]:
            cfg=config();cfg['mos_train_params'][key]=value
            with self.assertRaises(ValueError):validate_auxiliary_config(cfg)

    def test_two_process_ddp_accumulation_empty_aux_and_unequal_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(ddp_worker,args=(str(Path(directory)/'rendezvous'),),nprocs=2,join=True)

    def test_epoch_entry_logging_checkpoint_and_resume_with_usage_probes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            make_fixture(root/'sequences')
            cfg=config();cfg['dataset_path']=str(root/'sequences')
            cfg['mos_data_params'].update(train_sequences=['00'],val_sequences=['08'],test_sequences=['11'])
            cfg['mos_train_params']['temporal_usage_tracking']['every_n_batches']=1
            path=root/'config.yaml';path.write_text(yaml.safe_dump(cfg))
            args=SimpleNamespace(cfg_path=str(path),log_root=str(root/'runs'),pretrained_path=None,
                dataset_root=None,resume=None,epochs=1,batch_size=1,num_workers=0,max_batches=2,
                dry_run=False,diagnose_validation=False)
            trainer.train(args,torch.device('cpu'))
            checkpoint=next(Path(args.log_root).glob('*/checkpoints/last.pt'))
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
            self.assertEqual(saved['auxiliary_metadata']['implementation'],'mfmos')
            self.assertEqual(saved['auxiliary_metadata']['movable']['ignore_index'],0)
            row=next(csv.DictReader(next(Path(args.log_root).glob('*/csv/epochs.csv')).open()))
            for key in ['train_movable_loss_total','val_movable_loss_total','train_multitask_loss_total',
                        'train_usage_probe_batches','val_movable_ignored_predictions_on_labeled_pixels']:
                self.assertIn(key,row)
            args.resume=str(checkpoint);args.log_root=str(root/'resumed');args.epochs=2
            trainer.train(args,torch.device('cpu'))
            resumed=next(Path(args.log_root).glob('*/checkpoints/last.pt'))
            self.assertEqual(torch.load(resumed,map_location='cpu',weights_only=False)['epoch'],2)
            cfg['mos_auxiliary']['enabled']=False;path.write_text(yaml.safe_dump(cfg))
            args.log_root=str(root/'invalid')
            with self.assertRaisesRegex(ValueError,'mos_auxiliary'):
                trainer.train(args,torch.device('cpu'))


if __name__=='__main__':
    unittest.main()
