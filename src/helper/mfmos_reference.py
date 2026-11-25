"""Opt-in MF-MOS motion reference: original data math, author NPYs and 3 MOS classes.

The vendored files remain byte-identical to reference run 10578. The loader
isolates their imports, supplies the removed NumPy ``float`` alias locally,
and omits optional visualization/normal-estimation dependencies. Normal maps
and rotations are disabled, as in the author's supervised residual path.
"""
from __future__ import annotations

import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import sys
import types

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

from helper.mfmos_movable import MFMOSMovableLoss, author_module

PROJECT = Path(__file__).resolve().parents[2]
REFERENCE = PROJECT / 'third_party/mfmos/reference'
REVISION = '0c702445a39b978efc107cf7d0a2a33246f857ba'


def is_reference(cfg):
    return (cfg or {}).get('mfmos_reference', {}).get('enabled', False) is True


def validate_reference(cfg):
    """Keep the new three-class protocol disjoint from all historical runs."""
    ref = cfg['mfmos_reference']
    allowed = {'enabled', 'residual_folder_template', 'sampler_seed',
               'spatial_augmentation', 'validation_drop_last', 'expected_train_frames',
               'expected_val_frames', 'pointwise_after_training'}
    if set(ref) - allowed:
        raise ValueError('Unknown MF-MOS reference setting')
    if not is_reference(cfg):
        raise ValueError('MF-MOS reference must be explicitly enabled')
    model, data, train = (cfg[k] for k in ('mos_model_params', 'mos_data_params', 'mos_train_params'))
    expected = dict(name='salsanext_residual_stack', in_channels=8, num_classes=3,
                    dropout=.2, backbone_variant='mfmos_motion')
    if any(model.get(k) != v for k, v in expected.items()):
        raise ValueError('Reference requires 8-channel mfmos_motion stack, dropout=.2, 3 MOS classes')
    if cfg.get('mos_auxiliary', {}).get('enabled', False) or model.get('semantic_fusion', 'none') != 'none':
        raise ValueError('Motion-only reference excludes auxiliary heads and semantic fusion')
    if data.get('input_mode') != 'residual' or data.get('ignore_index') != 0 or data.get('normalization') != 'none':
        raise ValueError('Reference uses relative residuals and author target IDs 0/1/2')
    if data.get('previous_offsets') or data.get('temporal_offset_sampling', {}).get('enabled', False):
        raise ValueError('Reference uses only fixed residual offsets 1..8')
    if train.get('amp', False) or train.get('gradient_accumulation', 1) != 1 or train.get('clip_grad_norm', 0) != 0:
        raise ValueError('Reference uses FP32, no accumulation or gradient clipping')
    if train.get('pretrained_path') or train.get('optimizer') != 'sgd' or train.get('scheduler') != 'lmnet':
        raise ValueError('Reference starts from scratch with SGD and LMNet warmup')
    if train.get('checkpoint_metric') != 'mean_iou':
        raise ValueError('Author reference selects projected mean IoU')
    if ref.get('sampler_seed') != 0 or ref.get('validation_drop_last') is not True:
        raise ValueError('Reference requires original shuffle and validation drop_last')
    if type(ref.get('spatial_augmentation')) is not bool:
        raise ValueError('Reference spatial_augmentation must explicitly be true or false')
    template = ref['residual_folder_template']
    if template != 'residual_images_{offset}_MFMOS':
        raise ValueError('Use validated author residual_images_<offset>_MFMOS directories')
    from helper.mos_backbone import validate_grid
    mp = cfg['model_params']
    validate_grid(int(mp['grid_height']), int(mp['grid_width']), 'mfmos_motion')
    for split in ('train', 'val'):
        if not data[split + '_sequences']:
            raise ValueError('Reference requires nonempty train/validation splits')
    if set(map(int, data['train_sequences'])) & set(map(int, data['val_sequences'])):
        raise ValueError('Training and validation sequences overlap')


class _NumpyCompat:
    float = float

    def __getattr__(self, name):
        return getattr(np, name)


@lru_cache(None)
def reference_module(name):
    """Import pinned author classes without globally patching NumPy or common.*."""
    paths = {'laserscan': 'common/laserscan.py', 'utils': 'common/dataset/kitti/utils.py',
             'parser': 'common/dataset/kitti/parser.py', 'knn': 'modules/KNN.py',
             'np_ioueval': 'utils/auxiliary/np_ioueval.py'}
    path = REFERENCE / paths[name]
    namespace = types.ModuleType('_mfmos_reference_' + name)
    namespace.__file__ = str(path)
    namespace.__dict__.update(np=np, torch=torch, random=random)
    sys.modules[namespace.__name__] = namespace
    tree = ast.parse(path.read_text())
    if name == 'laserscan':
        # Only these classes are needed; o3d and scipy.R are used solely in
        # normal-map / rotation paths that the reference dataset never enables.
        tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        namespace.np = _NumpyCompat()
    elif name == 'utils':
        # Avoid the upstream module's import-time np.random.seed(0).
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in {'load_poses', 'load_calib'}]
    elif name == 'parser':
        tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom)
                     and (n.module or '').startswith('common.'))]
        laser, utilities = reference_module('laserscan'), reference_module('utils')
        namespace.__dict__.update(LaserScan=laser.LaserScan, SemLaserScan=laser.SemLaserScan,
                                 load_poses=utilities.load_poses, load_calib=utilities.load_calib)
    exec(compile(tree, str(path), 'exec'), namespace.__dict__)
    return namespace


def data_config():
    return yaml.safe_load((PROJECT / 'third_party/mfmos/semantic-kitti-mos.raw.yaml').read_text())


def author_weights():
    data = data_config()
    content = torch.zeros(3, dtype=torch.float32)
    for label, frequency in data['content'].items():
        content[data['moving_learning_map'][label]] += frequency
    weights = 1 / (content + .001)
    weights[0] = 0
    return weights


class MFMOSMotionLoss(MFMOSMovableLoss):
    """Same original 3-class NLL/Lovasz expression, with MOS class weights."""
    def __init__(self):
        super().__init__()
        self.weight.copy_(author_weights())


def author_counts(prediction, target):
    """Match author ignore-row/column removal, and expose discarded predictions."""
    valid = target != 0
    accepted = valid & (prediction != 0)
    from helper.mos_eval_utils import compute_counts_from_pred_target
    counts = compute_counts_from_pred_target(prediction - 1, (target - 1).masked_fill(~accepted, -1))
    counts['ignored_predictions_on_labeled_pixels'] = int((valid & ~accepted).sum())
    return counts


class ReferenceBatchNorm(torch.nn.BatchNorm2d):
    """Original custom SyncBN's actual DDP fallback (local, fixed momentum)."""
    def forward(self, x):
        return torch.nn.functional.batch_norm(x, self.running_mean, self.running_var,
            self.weight, self.bias, self.training, self.momentum, self.eps)


def reference_batchnorm(model):
    for name, child in list(model.named_children()):
        if isinstance(child, torch.nn.BatchNorm2d):
            replacement = ReferenceBatchNorm(child.num_features, child.eps, child.momentum)
            replacement.load_state_dict(child.state_dict())
            replacement.train(child.training)
            setattr(model, name, replacement)
        else:
            reference_batchnorm(child)
    return model


def forward_reference(model, batch, device):
    x = batch['x'].to(device, non_blocking=True)
    mask = batch['mask'].to(device, non_blocking=True).bool()
    offsets = torch.arange(1, 9, device=device).float().expand(x.shape[0], -1)
    return model(x, mask[:, None].expand_as(x), offsets)


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_view(cfg, destination):
    """Alias author filenames inside a new run, without touching dataset files."""
    destination = Path(destination)
    source = Path(cfg['dataset_path']).resolve()
    mp = cfg['model_params']
    expected_range = dict(height=mp['grid_height'], width=mp['grid_width'],
                          fov_up=mp['FOV_UP'], fov_down=mp['FOV_DOWN'], min_range=2., max_range=50.)
    verified = []
    sequences = sorted(set(map(int, cfg['mos_data_params']['train_sequences'] + cfg['mos_data_params']['val_sequences'])))
    for seq in sequences:
        base = source / f'{seq:02d}'
        scans = sorted((base / 'velodyne').glob('*.bin'))
        if not scans or [p.name for p in scans] != [f'{i:06d}.bin' for i in range(len(scans))]:
            raise ValueError(f'Noncontiguous/missing original scans: {base}')
        if sorted(p.stem for p in (base / 'labels').glob('*.label')) != [p.stem for p in scans]:
            raise ValueError(f'Scan/label mismatch: {base}')
        aliases = {name: base / name for name in ('velodyne', 'labels', 'poses.txt', 'calib.txt')}
        for offset in range(1, 9):
            folder = base / cfg['mfmos_reference']['residual_folder_template'].format(offset=offset)
            marker = json.loads((folder / '.mfmos-complete.json').read_text())
            if (marker['author_revision'] != REVISION or marker['sequence'] != f'{seq:02d}'
                    or marker['offset'] != offset or marker['frames'] != len(scans)
                    or marker['dtype'] != 'float32' or marker['normalize'] is not True
                    or marker['range_image'] != expected_range):
                raise ValueError(f'Incompatible author residuals: {folder}')
            for name, digest in marker['source_sha256'].items():
                if _hash(REFERENCE / name) != digest:
                    raise ValueError(f'Author residual source mismatch: {folder}: {name}')
            for name in ('poses', 'calib'):
                if marker['inputs'][name + '_sha256'] != _hash(base / (name + '.txt')):
                    raise ValueError(f'Changed residual input: {base}: {name}')
            if sorted(p.stem for p in folder.glob('*.npy')) != [p.stem for p in scans]:
                raise ValueError(f'Incomplete residual filenames: {folder}')
            # Check numerical content before allocating a long run. The original
            # generation validated every file; this rechecks three probes/pair.
            for index in sorted({0, min(offset, len(scans)-1), len(scans)-1}):
                array = np.load(folder / f'{index:06d}.npy', allow_pickle=False)
                if array.dtype != np.float32 or array.shape != (mp['grid_height'], mp['grid_width']):
                    raise ValueError(f'Bad residual array: {folder}/{index:06d}')
                if not np.isfinite(array).all() or (array < 0).any() or (index < offset and array.any()):
                    raise ValueError(f'Bad residual values: {folder}/{index:06d}')
            aliases[f'residual_images_{offset}'] = folder
            verified.append(dict(sequence=f'{seq:02d}', offset=offset, frames=len(scans),
                                 completion_sha256=_hash(folder / '.mfmos-complete.json')))
        target = destination / 'sequences' / f'{seq:02d}'
        target.mkdir(parents=True, exist_ok=True)
        for name, path in aliases.items():
            alias = target / name
            if alias.is_symlink() and alias.resolve() == path.resolve():
                continue
            if alias.exists() or alias.is_symlink():
                raise FileExistsError(f'Refusing to replace dataset alias: {alias}')
            alias.symlink_to(path.resolve(), target_is_directory=path.is_dir())
    return verified


class AuthorResidualDataset(Dataset):
    """Original author parser, with a small input/output adapter for our stack."""
    def __init__(self, cfg, view, split, pointwise=False):
        self.cfg, self.split, self.pointwise = cfg, split, pointwise
        data, mp = data_config(), cfg['model_params']
        sensor = dict(img_prop=dict(height=mp['grid_height'], width=mp['grid_width']),
                      img_means=[12.12, 10.88, .23, -1.04, .21],
                      img_stds=[12.32, 11.47, 6.91, .86, .16], fov_up=mp['FOV_UP'],
                      fov_down=mp['FOV_DOWN'], n_input_scans=8, residual=True,
                      transform=False, use_normal=False)
        sequences = list(map(int, cfg['mos_data_params'][split + '_sequences']))
        self.raw = reference_module('parser').SemanticKitti(
            root=str(view), sequences=sequences, labels=data['labels'], residual_aug=False,
            color_map=data['color_map'], learning_map=data['moving_learning_map'],
            movable_learning_map=data['movable_learning_map'], learning_map_inv=data['moving_learning_map_inv'],
            movable_learning_map_inv=data['movable_learning_map_inv'], sensor=sensor,
            valid_residual_delta_t=1, max_points=150000, gt=True,
            # The upstream parser augments scan/labels without transforming the
            # cached residuals. Disable its scene augmentation in our adapter
            # for the aligned-input control; keep the pinned parser untouched.
            transform=split == 'train' and cfg['mfmos_reference']['spatial_augmentation'],
            drop_few_static_frames=split == 'train')
        expected = cfg['mfmos_reference']['expected_' + split + '_frames']
        if len(self.raw) != expected:
            raise ValueError(f'Expected {expected} {split} frames, got {len(self.raw)}')

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, index):
        item = self.raw[index]
        result = dict(x=item[0][5:].contiguous(), mask=item[1], target=item[2][0].long(),
                      sequence=item[4], filename=item[5])
        if self.pointwise:
            result.update(point_target=item[3].long(), px=item[6], py=item[7],
                          projected_range=item[8], point_range=item[9], npoints=item[14])
        return result
