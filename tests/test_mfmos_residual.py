"""MF-MOS reference parity and both opt-in residual-only end-to-end paths."""
import ast
import copy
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
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]
from helper import mfmos_residual as protocol
from helper.residual_helper import compute_residual_image, project_range_for_residual, transform_points
from helper.dataloader_helper import make_sequences
from mfmos_residual_dataset import MFMOSResidualDataset, residual_input
from mos_models import build_mos_model
import generate_mfmos_residuals as preparation
import train_temporal_mos_e2e as trainer
import evaluate_mos_benchmark as benchmark
import evaluate_temporal_mos_e2e as evaluator


def config(variant='attention'):
    cfg = yaml.safe_load((ROOT/f'src/configs/mos_semanticKitti_mfmos_residual_{variant}.yaml').read_text())
    cfg['model_params'].update(grid_height=32, grid_width=64)
    cfg['mos_data_params']['mfmos_residual']['cache_root'] = None
    cfg['mos_train_params'].update(batch_size=1, gradient_accumulation=1, num_workers=0)
    cfg['mos_log_params']['use_tensorboard'] = False
    return cfg


def make_fixture(root):
    root = Path(root)
    rng = np.random.default_rng(10)
    yaw = rng.uniform(-np.pi, np.pi, 250)
    pitch = rng.uniform(np.deg2rad(-23), np.deg2rad(2), 250)
    radius = rng.uniform(5, 40, 250)
    points = np.stack((radius*np.cos(pitch)*np.cos(yaw), radius*np.cos(pitch)*np.sin(yaw),
                       radius*np.sin(pitch), rng.uniform(0, 1, 250)), axis=1).astype(np.float32)
    labels = np.where(np.arange(250) % 7 == 0, 252, 10).astype(np.uint32)
    # Nontrivial camera/LiDAR calibration exercises pose conjugation.
    calibration = np.eye(4)
    calibration[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    calibration[:3, 3] = [.2, -.1, .3]
    for seq in ('00', '08', '11'):
        directory = root/seq
        (directory/'velodyne').mkdir(parents=True)
        if seq != '11':
            (directory/'labels').mkdir()
        poses = []
        for i in range(24):
            scan = points.copy()
            scan[::7, 0] += .04*i
            scan.tofile(directory/'velodyne'/f'{i:06d}.bin')
            if seq != '11':
                labels.tofile(directory/'labels'/f'{i:06d}.label')
            pose = np.eye(4)
            pose[:3, 3] = [.03*i, .01*i, 0]
            poses.append(' '.join(map(str, pose[:3].reshape(-1))))
        (directory/'poses.txt').write_text('\n'.join(poses)+'\n')
        (directory/'calib.txt').write_text('Tr: '+' '.join(map(str, calibration[:3].reshape(-1)))+'\n')
    manifest = root/'train.txt'
    manifest.write_text(''.join(f'00 {i:06d} 1\n' for i in (0, 1, 8, 23)))
    cfg = config()
    cfg['dataset_path'] = str(root)
    cfg['mos_data_params'].update(train_sequences=['00'], val_sequences=['08'], test_sequences=['11'])
    cfg['mos_data_params']['mfmos_residual'].update(train_manifest=str(manifest),
        train_manifest_sha256=protocol.file_sha256(manifest))
    path = root/'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    return cfg, path


def distributed_residual_worker(rank, rendezvous, cfg):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=2,
                            timeout=datetime.timedelta(seconds=90))
    try:
        for variant in ('stack','attention'):
            torch.manual_seed(100)
            local_cfg=copy.deepcopy(cfg)
            local_cfg['mos_model_params'].update(name='salsanext_residual_'+variant,
                in_channels=8 if variant=='stack' else 1)
            model=trainer.wrap_distributed(build_mos_model(local_cfg),torch.device('cpu'))
            generator=torch.Generator().manual_seed(rank+7)
            samples=[]
            for i in range(3):
                x=torch.rand(8,32,64,generator=generator)
                samples.append((x,torch.ones_like(x,dtype=torch.bool),
                    torch.tensor(protocol.offset_group(3),dtype=torch.float32),
                    torch.randint(0,2,(32,64),generator=generator),
                    dict(seq_id='00',frame_stem=str(i),residual_stride=3)))
            loader=torch.utils.data.DataLoader(samples,batch_size=1)
            criterion=trainer.make_criterion(local_cfg,torch.device('cpu'))
            optimizer=trainer.make_optimizer(model.parameters(),local_cfg['mos_train_params'])
            # Two optimizer steps exercise reducer state across accumulation boundaries.
            for _ in range(2):
                result=trainer.run_phase(model,loader,criterion,torch.device('cpu'),optimizer,
                    torch.amp.GradScaler('cuda',enabled=False),accumulation=2,max_batches=2)
                assert result['samples']==4
            digest=hashlib.sha256(torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy().tobytes()).hexdigest()
            digests=[None,None]
            dist.all_gather_object(digests,digest)
            assert len(set(digests))==1, digests
            val=torch.utils.data.DataLoader(samples if rank==0 else samples[:1],batch_size=1)
            result=trainer.run_phase(model,val,criterion,torch.device('cpu'))
            assert result['samples']==4
            assert result['residual_stride_3_count']==4
    finally:
        dist.destroy_process_group()


class ReferenceParityTests(unittest.TestCase):
    def test_author_projection_and_residual_values(self):
        # Execute only the unmodified upstream projection function; avoid upstream global RNG seeding.
        tree = ast.parse((ROOT/'tests/reference/mfmos_kitti_utils.py').read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'range_projection')
        scope = {'np': np}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'mfmos_reference', 'exec'), scope)
        reference = scope['range_projection']
        cfg = config()
        rng = np.random.default_rng(100)
        current = rng.normal(size=(1000, 4)).astype(np.float32)*12
        past = rng.normal(size=(900, 4)).astype(np.float32)*10
        # Filter-before-collision: a point <2m must not hide the valid 10m point.
        current = np.concatenate((current, np.array([[1, 0, 0, 0], [10, 0, 0, 0], [2, 0, 0, 0], [50, 0, 0, 0]], np.float32)))
        current_pose = np.eye(4); current_pose[:3, 3] = [3, -1, .2]
        past_pose = np.eye(4); past_pose[:3, 3] = [-1, .3, -.1]
        aligned = transform_points(past, np.linalg.inv(current_pose)@past_pose)
        def project(points):
            vertex = np.ones_like(points)
            vertex[:, :3] = points[:, :3]
            return reference(vertex, 32, 64, 3, -25, 50, 2)[:, :, 3]
        cur, old = project(current), project(aligned)
        expected_valid = (cur > 2) & (cur < 50) & (old > 2) & (old < 50)
        expected = np.zeros_like(cur)
        expected[expected_valid] = np.abs(cur[expected_valid]-old[expected_valid])/cur[expected_valid]
        actual, valid = compute_residual_image(current, past, current_pose, past_pose, cfg, 3, return_valid=True)
        np.testing.assert_array_equal(valid, expected_valid)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
        cached, cached_valid = compute_residual_image(current, past, current_pose, past_pose, cfg, 3,
            return_valid=True, current_range=project_range_for_residual(current, cfg))
        np.testing.assert_array_equal(actual, cached)
        np.testing.assert_array_equal(valid, cached_valid)

    def test_groups_manifest_and_sampling(self):
        self.assertEqual(protocol.offset_group(3), [1, 4, 7, 10, 13, 16, 19, 22])
        self.assertEqual(len(protocol.ALL_OFFSETS), 16)
        spec = protocol.settings(config())
        frames = protocol.train_frames(spec, ['00','01','02','03','04','05','06','07','09','10'])
        self.assertEqual(sum(map(len, frames.values())), 8379)
        data = Path(spec['train_manifest']).read_bytes()
        blob = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        self.assertEqual(blob, 'aad6e3d306a850b3c4382fcc3ae6a5d5cb10be27')
        draws = [protocol.sampled_stride(42, 1, '00', str(i)) for i in range(10000)]
        for k, expected in enumerate((.5, .25, .25), 1):
            self.assertAlmostEqual(draws.count(k)/len(draws), expected, delta=.02)
        self.assertEqual(draws[:100], [protocol.sampled_stride(42, 1, '00', str(i)) for i in range(100)])
        self.assertNotEqual(draws[:100], [protocol.sampled_stride(42, 2, '00', str(i)) for i in range(100)])


class ResidualIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='mfmos-tests-')
        cls.root = Path(cls.temporary.name)/'dataset'/'sequences'
        cls.cfg, cls.path = make_fixture(cls.root)
        preparation.main(['--cfg_path', str(cls.path), '--splits', 'train', 'val', 'test'])
        cls.sequences = make_sequences(str(cls.root))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def dataset(self, cfg=None, split='train'):
        cfg = cfg or self.cfg
        ids = {str(s).zfill(2) for s in cfg['mos_data_params'][split+'_sequences']}
        return MFMOSResidualDataset([s for s in self.sequences if s['seq_id'] in ids], cfg, split)

    def test_shared_input_masks_targets_and_test_without_labels(self):
        attention = self.dataset()
        stack_cfg = copy.deepcopy(self.cfg)
        stack_cfg['mos_model_params'].update(name='salsanext_residual_stack', in_channels=8)
        stack = self.dataset(stack_cfg)
        attention.set_epoch(3); stack.set_epoch(3)
        self.assertEqual(len(stack), 4)
        for i in range(4):
            a, b = attention[i], stack[i]
            for j in range(4):
                torch.testing.assert_close(a[j], b[j])
            self.assertEqual(a[0].shape, (8,32,64))
            self.assertTrue((a[0][~a[1]] == 0).all())
        x, valid, offsets, y, meta = attention[0]
        self.assertFalse(valid.any())
        self.assertTrue((y != -1).any())  # Initial residuals must not erase MOS supervision.
        self.assertEqual(int(meta['frame_index']), 0)
        self.assertEqual(self.dataset(split='val')[23][4]['residual_stride'], 3)
        self.assertIsNone(self.dataset(split='test')[23][3])
        loader = trainer.make_loader(self.cfg, 'test', 2, 0, torch.device('cpu'))
        self.assertIsNone(next(iter(loader))[3])

    def test_cache_resume_dry_run_and_corruption(self):
        spec = protocol.settings(self.cfg)
        path = protocol.cache_directory(self.root/'00', spec, 1)/'000000.npz'
        before = path.stat().st_mtime_ns
        preparation.main(['--cfg_path',str(self.path),'--splits','train','--seq-id','00','--max-frames','1'])
        self.assertEqual(before, path.stat().st_mtime_ns)
        # A real zero residual remains valid when both range images match.
        zero_path = self.root/'zero.npz'
        protocol.save_residual(zero_path, np.zeros((2,3),np.float32), np.ones((2,3),bool))
        zero, valid = protocol.load_residual(zero_path, (2,3))
        self.assertTrue(valid.all()); self.assertFalse(zero.any())
        with tempfile.TemporaryDirectory() as folder:
            cfg, path = make_fixture(folder)
            preparation.main(['--cfg_path',str(path),'--dry-run'])
            self.assertFalse(list(Path(folder).glob('*/residual_images*')))
            with self.assertRaisesRegex(FileNotFoundError, 'cache missing'):
                sequences = [s for s in make_sequences(folder) if s['seq_id'] == '00']
                MFMOSResidualDataset(sequences, cfg, 'train')
        cfg = copy.deepcopy(self.cfg)
        cfg['model_params']['FOV_UP'] = 4.
        with self.assertRaisesRegex(ValueError,'Incompatible'):
            self.dataset(cfg)

    def test_external_cache_root_preserves_inputs(self):
        with tempfile.TemporaryDirectory(prefix='mfmos-external-cache-') as directory:
            cfg=copy.deepcopy(self.cfg)
            cfg['mos_data_params']['mfmos_residual']['cache_root']=str(Path(directory)/'cache')
            path=Path(directory)/'config.yaml'
            path.write_text(yaml.safe_dump(cfg))
            preparation.main(['--cfg_path',str(path),'--splits','train','val'])
            original=self.dataset()
            external=self.dataset(cfg)
            original.set_epoch(2);external.set_epoch(2)
            for a,b in zip(original[3][:4],external[3][:4]):
                torch.testing.assert_close(a,b)
            spec=protocol.settings(cfg)
            expected=Path(directory)/'cache'/'00'/'residual_images_mfmos_v1_1'
            self.assertEqual(protocol.cache_directory(self.root/'00',spec,1),expected)
            self.assertTrue((expected/'000023.npz').is_file())

    def test_models_backward_diagnostics_and_context_intervention(self):
        torch.manual_seed(11)
        x = torch.rand(1,8,32,64)
        valid = torch.ones_like(x,dtype=torch.bool)
        offsets = torch.tensor([protocol.offset_group(3)],dtype=torch.float32)
        for variant in ('stack','attention'):
            cfg = config(variant)
            model = build_mos_model(cfg).eval()
            logits = model(x,valid,offsets)
            self.assertEqual(logits.shape,(1,2,32,64))
            logits.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            clone = build_mos_model(cfg).eval()
            clone.load_state_dict(model.state_dict(),strict=True)
            torch.testing.assert_close(clone(x,valid,offsets),logits)
            if variant == 'attention':
                with torch.no_grad():
                    original, diagnostics = model(x,valid,offsets,return_diagnostics=True)
                    changed = x.clone(); changed[:,1:] *= 10
                    self.assertGreater(float((original-model(changed,valid,offsets)).abs().max()),1e-9)
                    masked = model(x,valid,offsets,mask_context=True)
                    torch.testing.assert_close(masked,model(changed,valid,offsets,mask_context=True))
                    self.assertTrue(torch.isfinite(model(x,torch.zeros_like(valid),offsets)).all())
                    mass = diagnostics['context_weight_mass'].sum(1)+diagnostics['null_weight']
                    torch.testing.assert_close(mass,torch.ones_like(mass))
                    self.assertIn('relative_residual_seconds',diagnostics)
                    self.assertNotIn('dt',diagnostics)

    def test_training_evaluation_benchmark_and_checkpoint_reload(self):
        for variant in ('stack','attention'):
            cfg = copy.deepcopy(self.cfg)
            cfg['mos_model_params'].update(name='salsanext_residual_'+variant,in_channels=8 if variant=='stack' else 1)
            model = build_mos_model(cfg)
            optimizer = trainer.make_optimizer(model.parameters(),cfg['mos_train_params'])
            criterion = trainer.make_criterion(cfg,torch.device('cpu'))
            loader = trainer.make_loader(cfg,'train',2,0,torch.device('cpu'))
            trained = trainer.run_phase(model,loader,criterion,torch.device('cpu'),optimizer,
                torch.amp.GradScaler('cuda',enabled=False),max_batches=1)
            self.assertTrue(np.isfinite(trained['loss_total']))
            self.assertEqual(sum(trained[f'residual_stride_{k}_count'] for k in (1,2,3)),2)
            checkpoint = self.root/(variant+'.pt')
            torch.save(dict(config=cfg,model_state_dict=model.state_dict(),epoch=1),checkpoint)
            reloaded, _, _ = benchmark.load_adapter(checkpoint,torch.device('cpu'))
            val = trainer.make_loader(cfg,'val',2,0,torch.device('cpu'))
            self.assertTrue(np.isfinite(evaluator.evaluate(reloaded,val,criterion,torch.device('cpu'),max_batches=1)['loss']))
            with tempfile.TemporaryDirectory(prefix='mfmos-benchmark-') as directory:
                output = Path(directory)/'output'
                benchmark.main(['--checkpoint',str(checkpoint),'--dataset-root',str(self.root),'--sequences','08',
                    '--mode','both','--max-frames','2','--device','cpu','--output-dir',str(output)])
                saved = yaml.safe_load((output/'benchmark_eval_config.yaml').read_text())
            self.assertEqual(saved['mfmos_residual']['eval_stride'],3)
            # Shared dataset/benchmark tensors are identical, not independently reimplemented.
            sample = self.dataset(split='val').samples[23]
            actual = residual_input(sample,cfg,protocol.settings(cfg),3)
            expected = self.dataset(cfg,split='val')[23]
            for a,b in zip(actual[:3],expected[:3]):
                torch.testing.assert_close(a,b)

    def test_config_validation_and_legacy_preservation(self):
        _, legacy = trainer.read_config(ROOT/'src/configs/mos_semanticKitti_temporal_e2e_lmnet_v1_p2_2gpu_online.yaml')
        legacy_model = build_mos_model(legacy).eval()
        x = torch.randn(1,2,5,32,64)
        valid = torch.ones(1,2,32,64,dtype=torch.bool)
        dt = torch.tensor([[-.8,0.]])
        self.assertEqual(legacy_model(x,valid,dt).shape,(1,2,32,64))
        for change in ('augmentation','previous_offsets','pretraining','normalization'):
            cfg=copy.deepcopy(self.cfg)
            if change=='augmentation': cfg['mos_augmentation']={'mode':'lmnet'}
            if change=='previous_offsets': cfg['mos_data_params']['previous_offsets']=[8]
            if change=='pretraining': cfg['mos_train_params']['pretrained_path']='not-supported.pt'
            if change=='normalization': cfg['mos_data_params']['normalization']='paper_normalization'
            with self.assertRaises(ValueError): build_mos_model(cfg)

    def test_full_training_entry_resume_and_worker_preparation(self):
        for variant in ('stack', 'attention'):
            cfg = copy.deepcopy(self.cfg)
            cfg['mos_model_params'].update(name='salsanext_residual_'+variant,
                in_channels=8 if variant == 'stack' else 1)
            path = self.root/f'train-{variant}.yaml'
            path.write_text(yaml.safe_dump(cfg))
            args = SimpleNamespace(cfg_path=str(path),log_root=str(self.root/'runs'/variant),
                pretrained_path=None,dataset_root=None,resume=None,epochs=1,batch_size=2,num_workers=0,
                max_batches=1,dry_run=False,diagnose_validation=False)
            trainer.train(args,torch.device('cpu'))
            checkpoint = next((self.root/'runs'/variant).glob('*/checkpoints/last.pt'))
            saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
            self.assertEqual(saved['epoch'],1)
            self.assertEqual(saved['config']['run_metadata']['reference_commit'],protocol.REFERENCE_COMMIT)
            args.resume = str(checkpoint)
            args.epochs = 2
            args.log_root = str(self.root/'resumed'/variant)
            trainer.train(args,torch.device('cpu'))
            resumed = next((self.root/'resumed'/variant).glob('*/checkpoints/last.pt'))
            self.assertEqual(torch.load(resumed,map_location='cpu',weights_only=False)['epoch'],2)
        with tempfile.TemporaryDirectory(prefix='mfmos-workers-') as folder:
            cfg, path = make_fixture(folder)
            results = preparation.main(['--cfg_path',str(path),'--workers','2','--max-frames','1'])
            self.assertEqual(sum(r['written'] for r in results),24)

    def test_two_rank_training_accumulation_and_unpadded_validation(self):
        rendezvous=str(self.root/'residual-ddp-rendezvous')
        mp.spawn(distributed_residual_worker,args=(rendezvous,self.cfg),nprocs=2,join=True)


if __name__ == '__main__':
    unittest.main()
