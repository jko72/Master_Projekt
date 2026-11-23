"""One current-anchored MF-MOS residual set, shared by both residual-only models."""
from pathlib import Path

import numpy as np
import torch

from helper import mfmos_residual as protocol
from helper.mos_online import is_test, point_labels
from helper.mos_projection import lmnet_projection, project_targets
from mos_dataset import MOSFrameDataset


def residual_input(sample, cfg, spec, stride):
    """Label-independent cache input; used identically by training and benchmark inference."""
    mp = cfg['model_params']
    shape = (int(mp['grid_height']), int(mp['grid_width']))
    offsets = protocol.offset_group(stride)
    values, masks = [], []
    for offset in offsets:
        directory = protocol.check_cache(cfg, sample['seq_dir'], spec, offset)
        value, valid = protocol.load_residual(directory / (sample['frame_stem']+'.npz'), shape)
        values.append(value)
        masks.append(valid)
    points = np.fromfile(sample['scan_path'], dtype=np.float32).reshape(-1, 4)
    projection = lmnet_projection(points, *shape, mp.get('FOV_UP', 3), mp.get('FOV_DOWN', -25))
    x = np.stack(values)
    valid = np.stack(masks) & projection.occupied[None]
    x[~valid] = 0
    return (torch.from_numpy(x), torch.from_numpy(valid), torch.tensor(offsets, dtype=torch.float32),
            projection)


class MFMOSResidualDataset(MOSFrameDataset):
    def __init__(self, sequences, cfg, split='train'):
        protocol.validate_config(cfg)
        self.spec = protocol.settings(cfg)
        self.epoch = 0
        self.seed = int(cfg['mos_train_params'].get('seed', 42))
        self.offset_sampling = {'enabled': False}
        super().__init__(sequences, cfg, split=split, input_mode='residual',
                         residual_offsets=protocol.ALL_OFFSETS)
        if split == 'train':
            allowed = protocol.train_frames(self.spec, cfg['mos_data_params']['train_sequences'])
            available = {(s['seq_id'], s['frame_stem']) for s in self.samples}
            required = {(seq, stem) for seq, frames in allowed.items() for stem in frames}
            missing = required - available
            if missing:
                raise FileNotFoundError(f'MF-MOS training target scans missing: {sorted(missing)[:5]}')
            self.samples = [s for s in self.samples if s['frame_stem'] in allowed[s['seq_id']]]
        # Validate all potentially selected files before committing to a training run.
        offsets = protocol.ALL_OFFSETS if split == 'train' and not self.spec['evaluation_only'] else protocol.offset_group(self.spec['eval_stride'])
        for sample in self.samples:
            for offset in offsets:
                directory = protocol.check_cache(cfg, sample['seq_dir'], self.spec, offset)
                path = directory / (sample['frame_stem']+'.npz')
                if not path.is_file():
                    raise FileNotFoundError(f'MF-MOS residual missing: {path}; run tools/generate_mfmos_residuals.py first')
            if not is_test(sample) and not (Path(sample['seq_dir'])/'labels'/(sample['frame_stem']+'.label')).is_file():
                raise FileNotFoundError(f'MOS point labels missing for {sample["scan_path"]}')
        self.summary.update(used_frames=len(self.samples), residual_offsets=list(offsets),
                            train_manifest_sha256=self.spec['train_manifest_sha256'])
        print(f'[MF-MOS] split={split} target_frames={len(self.samples)} offsets={list(offsets)}', flush=True)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        sample = self.samples[index]
        stride = (protocol.sampled_stride(self.seed, self.epoch, sample['seq_id'], sample['frame_stem'])
                  if self.split == 'train' and not self.spec['evaluation_only'] else self.spec['eval_stride'])
        x, valid, offsets, projection = residual_input(sample, self.cfg, self.spec, stride)
        y = None
        if not is_test(sample):
            y = torch.from_numpy(project_targets(point_labels(sample), projection))
        meta = dict(sample, residual_stride=stride, residual_offsets=offsets.long(),
                    residual_valid_ratio=valid.float().mean(dim=(-2, -1)),
                    current_valid_ratio=float(projection.occupied.mean()),
                    train_manifest_sha256=self.spec['train_manifest_sha256'],
                    normalization='relative_range', projection_mode='lmnet')
        return x, valid, offsets, y, meta
