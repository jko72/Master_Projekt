"""Author parity, immutable inputs, old-run compatibility and real DDP lifecycle."""
import ast
import copy
import datetime
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tools')]
from helper.mfmos_reference import (REFERENCE, AuthorResidualDataset, MFMOSMotionLoss,
    author_counts, author_weights, forward_reference, prepare_view, reference_batchnorm,
    reference_module, validate_reference)
from helper.mfmos_movable import author_module
from helper.mfmos_reference_training import evaluate_checkpoint, reference_phase, train_reference, wrap_reference
from helper.mos_eval_utils import metrics_from_counts
from helper.mos_optimization import make_optimizer, make_scheduler
from mos_models import build_mos_model
from mos_models.salsanext_residual import SalsaNextResidualStack
import train_temporal_mos_e2e as trainer
from test_mfmos_residual import make_fixture


def config():
    cfg = yaml.safe_load((ROOT/'src/configs/mos_semanticKitti_residual_stack_mfmos_reference.yaml').read_text())
    cfg['model_params'].update(grid_height=32, grid_width=256)
    cfg['mos_train_params'].update(batch_size=1, num_workers=0, epochs=2)
    cfg['mos_log_params']['use_tensorboard'] = False
    return cfg


def fixture(root):
    root = Path(root)
    old, _ = make_fixture(root)
    cfg = config()
    cfg['dataset_path'] = str(root)
    cfg['mos_data_params'].update(train_sequences=['00'], val_sequences=['08'])
    cfg['mfmos_reference'].update(expected_train_frames=24, expected_val_frames=24)
    source_hashes = {name: hashlib.sha256((REFERENCE/name).read_bytes()).hexdigest()
                    for name in ('utils/auto_gen_residual_images_mp.py', 'utils/kitti_utils.py', 'config/data_preparing.yaml')}
    for seq in ('00', '08'):
        base = root/seq
        for off in range(1, 9):
            folder = base/f'residual_images_{off}_MFMOS'; folder.mkdir()
            for frame in range(24):
                a = np.zeros((32, 256), np.float32)
                if frame >= off:
                    a[:] = np.arange(256, dtype=np.float32)[None]/256 + off/10
                np.save(folder/f'{frame:06d}.npy', a)
            marker = dict(author_revision='0c702445a39b978efc107cf7d0a2a33246f857ba',
                sequence=seq, offset=off, frames=24, dtype='float32', normalize=True,
                range_image=dict(height=32, width=256, fov_up=3., fov_down=-25., min_range=2., max_range=50.),
                source_sha256=source_hashes,
                inputs={name+'_sha256': hashlib.sha256((base/(name+'.txt')).read_bytes()).hexdigest()
                        for name in ('poses', 'calib')})
            (folder/'.mfmos-complete.json').write_text(json.dumps(marker))
    # The production parser keeps the exact upstream manifest. This isolated
    # fixture supplies its own tiny manifest via the parser's original __file__
    # lookup, without changing the production source or dataset implementation.
    anchor = root/'tiny_reference/common/dataset/kitti/parser.py'
    anchor.parent.mkdir(parents=True)
    manifest = root/'tiny_reference/config/train_split_dynamic_pointnumber.txt'
    manifest.parent.mkdir()
    manifest.write_text(''.join(f'00 {i:06d} 1\n' for i in range(24)))
    return cfg, anchor


def args(log_root=None):
    return SimpleNamespace(pretrained_path=None, dataset_root=None, log_root=str(log_root) if log_root else None,
        epochs=None, batch_size=None, num_workers=None, dry_run=False, resume=None, max_batches=2)


def ddp_worker(rank, rendezvous, directory):
    torch.set_num_threads(1)
    directory = Path(directory)
    cfg = yaml.safe_load((directory/'config.yaml').read_text())
    anchor = directory/'data/tiny_reference/common/dataset/kitti/parser.py'
    dist.init_process_group('gloo', init_method='file://' + rendezvous, rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=120))
    module = reference_module('parser')
    try:
        with mock.patch.dict(module.__dict__, {'__file__': str(anchor)}):
            train_reference(args(directory/'logs'), directory/'config.yaml', cfg, torch.device('cpu'))
        # train_reference destroys the group before final evaluation.
        (directory/f'rank{rank}.complete').write_text('ok')
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class ResidualReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        tree = ast.parse((ROOT/'third_party/mfmos/reference_mfmos.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MFMOS')
        blocks = author_module('baseblocks')
        ns = dict(torch=torch, nn=nn, F=torch.nn.functional, ResContextBlock=blocks.ResContextBlock,
                  ResBlock=blocks.ResBlock, UpBlock=blocks.UpBlock, MetaKernel=blocks.MetaKernel)
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'author_model', 'exec'), ns)
        cls.author_class = ns['MFMOS']

    def test_pinned_sources_and_import_isolation(self):
        manifest = json.loads((REFERENCE/'sources.json').read_text())
        for name, digest in manifest['sha256'].items():
            self.assertEqual(hashlib.sha256((REFERENCE/name).read_bytes()).hexdigest(), digest)
        before = np.random.get_state()
        had_float = hasattr(np, 'float')
        for name in ('laserscan', 'parser', 'knn', 'np_ioueval', 'utils'):
            reference_module(name)
        after = np.random.get_state()
        self.assertEqual(had_float, hasattr(np, 'float'))
        self.assertTrue(np.array_equal(before[1], after[1]))

    def test_motion_subgraph_forward_backward_and_initialization(self):
        cfg = config()
        ours = build_mos_model(cfg)
        self.assertEqual(sum(p.numel() for p in ours.parameters()), 6604931)
        params = dict(train=dict(n_input_scans=8, batch_size=2),
                      dataset=dict(sensor=dict(img_prop=dict(height=32, width=256))))
        original = reference_batchnorm(self.author_class(3, 3, params))
        source = original.state_dict()
        for key, value in ours.state_dict().items():
            mapped = key.replace('encoder.down_cntx', 'RI_downCntx')
            mapped = mapped.replace('encoder.res_block', 'resBlock').replace('decoder.up_block', 'upBlock')
            mapped = mapped.replace('decoder.logits', 'logits3')
            source[mapped].copy_(value)
        original.load_state_dict(source)

        def motion(x):
            h = original.RI_downCntx(x)
            h, s0 = original.resBlock1(h); h, s1 = original.resBlock2(h)
            h, s2 = original.resBlock3(h); h, s3 = original.resBlock4(h)
            h = original.resBlock5(h)
            h = original.upBlock1(h, s3); h = original.upBlock2(h, s2)
            h = original.upBlock3(h, s1); h = original.upBlock4(h, s0)
            return original.logits3(h)

        for training in (False, True):
            ours.train(training); original.train(training)
            x = torch.randn(2, 8, 32, 256, requires_grad=True)
            y = x.detach().clone().requires_grad_()
            valid = torch.ones_like(x, dtype=torch.bool)
            offsets = torch.arange(1, 9).expand(2, -1).float()
            state = torch.get_rng_state()
            a = ours(x, valid, offsets)
            torch.set_rng_state(state)
            b = motion(y)
            self.assertTrue(torch.equal(a, b))
            da = torch.autograd.grad(a.square().mean(), x)[0]
            db = torch.autograd.grad(b.square().mean(), y)[0]
            self.assertTrue(torch.equal(da, db))
        self.assertTrue(all(int(b) == 0 for n, b in ours.named_buffers() if n.endswith('num_batches_tracked')))

    def test_original_loss_and_gradients(self):
        loss = MFMOSMotionLoss()
        target = torch.randint(0, 3, (2, 4, 7))
        target[0, :2] = 0
        x = torch.randn(2, 3, 4, 7, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        a = loss(x, target)
        p = y.softmax(1)
        b = torch.nn.functional.nll_loss(p.clamp(min=1e-8).log().double(), target,
            weight=author_weights().double()).float() + author_module('lovasz_softmax').Lovasz_softmax(ignore=0)(p, target)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(torch.autograd.grad(a, x)[0], torch.autograd.grad(b, y)[0]))
        self.assertEqual(author_weights().tolist(), [0., 1.020990014076233, 296.4371032714844])
        self.assertEqual(float(loss(x, torch.zeros_like(target)).detach()), 0.)

    def test_old_models_configs_and_state_unchanged(self):
        for name in ('mos_semanticKitti_residual_stack_mfmos_motion.yaml',
                     'mos_semanticKitti_temporal_e2e_mfmos_movable.yaml'):
            _, cfg = trainer.read_config(ROOT/'src/configs'/name)
            model = build_mos_model(cfg)
            self.assertEqual(model.decoder.logits.out_channels, 2)
        torch.manual_seed(71); old = SalsaNextResidualStack(.2, 'mfmos_motion')
        state = torch.get_rng_state()
        torch.manual_seed(71); same = SalsaNextResidualStack(.2, 'mfmos_motion', num_classes=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(old.state_dict().keys(), same.state_dict().keys())
        self.assertTrue(all(torch.equal(v, same.state_dict()[k]) for k, v in old.state_dict().items()))

    def test_configuration_guards(self):
        for group, key, value in [('mos_model_params', 'num_classes', 2), ('mos_train_params', 'amp', True),
             ('mfmos_reference', 'sampler_seed', 1024),
             ('mfmos_reference', 'spatial_augmentation', 'false'),
             ('mfmos_reference', 'spatial_augmentation', None),
             ('mfmos_reference', 'spatial_augmentation', 0)]:
            cfg = config(); cfg[group][key] = value
            with self.assertRaises(ValueError):
                validate_reference(cfg)

    def test_no_spatial_aug_config_changes_only_control_and_run_name(self):
        base = yaml.safe_load((ROOT/'src/configs/mos_semanticKitti_residual_stack_mfmos_reference.yaml').read_text())
        control = yaml.safe_load((ROOT/'src/configs/mos_semanticKitti_residual_stack_mfmos_reference_no_spatial_aug.yaml').read_text())
        validate_reference(control)
        self.assertIs(control['mfmos_reference']['spatial_augmentation'], False)
        self.assertIn('no_spatial_aug', control['mos_log_params']['run_name'])
        control['mfmos_reference']['spatial_augmentation'] = base['mfmos_reference']['spatial_augmentation']
        control['mos_log_params']['run_name'] = base['mos_log_params']['run_name']
        self.assertEqual(control, base)

    def test_no_spatial_aug_keeps_residuals_labels_and_mask_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, anchor = fixture(Path(d)/'data')
            cfg['mfmos_reference']['spatial_augmentation'] = False
            view = Path(d)/'view'
            prepare_view(cfg, view)
            module = reference_module('parser')
            with mock.patch.dict(module.__dict__, {'__file__': str(anchor)}):
                train = AuthorResidualDataset(cfg, view, 'train')
                val = AuthorResidualDataset(cfg, view, 'val')
                self.assertIs(train.raw.transform, False)
                self.assertIs(val.raw.transform, False)
                # Filtering remains active for training even when augmentation
                # is disabled: this control must use the same target selection.
                self.assertEqual(len(train), cfg['mfmos_reference']['expected_train_frames'])
                baseline = train[23]
                for seed in (0, 1, 5):
                    random.seed(seed); np.random.seed(seed)
                    with mock.patch('random.random', side_effect=AssertionError('Scene augmentation called')):
                        sample = train[23]
                    for key in ('x', 'target', 'mask'):
                        self.assertTrue(torch.equal(sample[key], baseline[key]))
                # Compare directly to the unchanged author parser's clean
                # projection, not a second call through our output adapter.
                raw = train.raw[23]
                self.assertTrue(torch.equal(baseline['target'], raw[2][0].long()))
                self.assertTrue(torch.equal(baseline['mask'], raw[1]))
                residuals = torch.stack([torch.from_numpy(np.load(Path(cfg['dataset_path'])/
                    '00'/f'residual_images_{off}_MFMOS/000023.npy')) for off in range(1, 9)])
                self.assertTrue(torch.equal(baseline['x'], residuals * raw[1].float()))

    def test_dataset_original_aug_and_masked_residuals(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, anchor = fixture(Path(d)/'data')
            view = Path(d)/'view'
            verified = prepare_view(cfg, view)
            self.assertEqual(len(verified), 16)
            module = reference_module('parser')
            with mock.patch.dict(module.__dict__, {'__file__': str(anchor)}):
                for split in ('train', 'val'):
                    dataset = AuthorResidualDataset(cfg, view, split)
                    for seed in (0, 1, 5):
                        random.seed(seed); np.random.seed(seed)
                        raw = dataset.raw[23]
                        random.seed(seed); np.random.seed(seed)
                        adapted = dataset[23]
                        self.assertTrue(torch.equal(raw[0][5:], adapted['x']))
                        self.assertTrue(torch.equal(raw[2][0].long(), adapted['target']))
                        self.assertTrue(torch.equal(raw[1], adapted['mask']))
                        expected = torch.stack([torch.from_numpy(np.load(Path(cfg['dataset_path'])/
                            ('00' if split == 'train' else '08')/f'residual_images_{off}_MFMOS/000023.npy'))
                            for off in range(1, 9)]) * raw[1].float()
                        self.assertTrue(torch.equal(expected, adapted['x']))
                        self.assertTrue(set(adapted['target'].unique().tolist()) <= {0, 1, 2})

    def test_provenance_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, _ = fixture(Path(d)/'data')
            marker = Path(cfg['dataset_path'])/'00/residual_images_1_MFMOS/.mfmos-complete.json'
            data = json.loads(marker.read_text()); data['offset'] = 2; marker.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                prepare_view(cfg, Path(d)/'view')

    def test_ignore_metric_matches_author_matrix(self):
        p = torch.tensor([[0, 2, 1, 2, 1, 0]])
        t = torch.tensor([[2, 1, 1, 2, 0, 1]])
        c = author_counts(p, t)
        e = reference_module('np_ioueval').iouEval(3, [0])
        e.addBatch(p.numpy(), t.numpy())
        # Training author's tools.iouEval removes ignore prediction rows too.
        matrix = e.conf_matrix.copy(); matrix[0] = 0; matrix[:, 0] = 0
        moving = matrix[2, 2]/(matrix[2].sum()+matrix[:, 2].sum()-matrix[2, 2])
        self.assertAlmostEqual(metrics_from_counts(c)['moving_iou'], moving)
        self.assertEqual(c['ignored_predictions_on_labeled_pixels'], 2)

    def test_real_trainer_checkpoint_resume_and_official_point_eval(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg, anchor = fixture(root/'data')
            cfg['mfmos_reference']['spatial_augmentation'] = False
            cfg['mos_train_params']['epochs'] = 1
            cfg['mfmos_reference']['pointwise_after_training'] = False
            path = root/'config.yaml'; path.write_text(yaml.safe_dump(cfg))
            module = reference_module('parser')
            with mock.patch.dict(module.__dict__, {'__file__': str(anchor)}):
                trainer.train(SimpleNamespace(**vars(args(root/'logs')), cfg_path=str(path)), torch.device('cpu'))
                run = next((root/'logs').iterdir())
                checkpoint = run/'checkpoints/best_mean_iou.pt'
                saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                self.assertEqual(saved['epoch'], 1)
                self.assertIs(saved['config']['run_metadata']['author_spatial_augmentation'], False)
                self.assertIn('spatial_scene_augmentation_disabled_control', saved['config']['run_metadata']['paper_deviations'])
                cfg['mos_train_params']['epochs'] = 2
                path.write_text(yaml.safe_dump(cfg))
                resume = args(root/'resumed'); resume.cfg_path=str(path); resume.resume=str(run/'checkpoints/last.pt')
                trainer.train(resume, torch.device('cpu'))
                resumed = next((root/'resumed').iterdir())
                saved = torch.load(resumed/'checkpoints/last.pt', map_location='cpu', weights_only=False)
                self.assertEqual(saved['epoch'], 2)
                result = evaluate_checkpoint(checkpoint, root/'evaluation', torch.device('cpu'), view=run/'dataset_view')
                self.assertEqual(result['n_scans'], 24)
                text = (root/'evaluation/official_evaluation.txt').read_text()
                self.assertIn('iou_moving:', text)
                for p in (root/'evaluation/predictions').rglob('*.label'):
                    self.assertEqual(np.fromfile(p, np.uint32).size, 250)

    def test_two_rank_training_rankzero_validation_no_hang(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            cfg, _ = fixture(directory/'data')
            cfg['mfmos_reference']['pointwise_after_training'] = False
            (directory/'config.yaml').write_text(yaml.safe_dump(cfg))
            mp.spawn(ddp_worker, args=(str(directory/'rendezvous'), str(directory)), nprocs=2, join=True)
            self.assertTrue((directory/'rank0.complete').exists())
            self.assertTrue((directory/'rank1.complete').exists())
            run = next((directory/'logs').iterdir())
            saved = torch.load(run/'checkpoints/last.pt', map_location='cpu', weights_only=False)
            self.assertEqual(len(saved['rng_states']), 2)
            self.assertEqual(saved['epoch'], 2)


if __name__ == '__main__':
    unittest.main()
