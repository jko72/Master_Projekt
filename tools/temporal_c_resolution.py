"""Model and data adapters for the real C resolution comparison."""

import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import yaml

from evaluate_mos_benchmark import (
    apply_temporal_ablation, index_sequences, load_poses, sequence_root,
    temporal_input, transform_points,
)
from helper.history_testbed import file_sha256
from helper.mos_benchmark_eval import read_point_gt, read_scan
from helper.mos_projection import lmnet_projection
from models.range_view_local_temporal_attention import local_candidates
from temporal_mos_short_core import batches_for_groups, build_variant
from temporal_mos_short_pilot import coverage


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('C_4x32', 'C_8x64')
MODES = ('full', 'mask_history', 'alternate_history')
CLASSES = ('static', 'moving')
SEED = 42
ATOL = 1e-6


class ThirdPoolEncoder(nn.Module):
    """Keep the original Legacy modules and end at res_block3's pooled output."""

    def __init__(self, encoder):
        super().__init__()
        for name in ('down_cntx', 'down_cntx2', 'down_cntx3', 'res_block1', 'res_block2', 'res_block3'):
            setattr(self, name, getattr(encoder, name))

    def forward(self, x):
        x = self.down_cntx3(self.down_cntx2(self.down_cntx(x)))
        x, _ = self.res_block1(x)
        x, _ = self.res_block2(x)
        x, _ = self.res_block3(x)
        return x, ()


def variant_options(variant):
    return (dict(grid=[4, 32], radius=1, encoder_output='legacy_bottleneck', comparison_width=256)
            if variant == VARIANTS[0] else
            dict(grid=[8, 64], radius=2, encoder_output='legacy_res_block3_pooled', comparison_width=256))


def model_config(cfg, variant):
    cfg = copy.deepcopy(cfg)
    cfg['mos_model_params']['radius'] = variant_options(variant)['radius']
    return cfg


def make_model(cfg, variant, initial_state=None, seed=SEED):
    options = variant_options(variant)
    if cfg['mos_model_params']['radius'] != options['radius']:
        raise ValueError(f'Wrong radius for {variant}')
    model = build_variant(cfg, 'C', seed, initial_state)
    if variant == VARIANTS[1]:
        model.encoder = ThirdPoolEncoder(model.encoder)
        if model.encoder.res_block3.conv1.out_channels != options['comparison_width']:
            raise ValueError('The earlier encoder must have the original 256 channels')
    return model


def load_archive(path):
    protocol = json.loads((path / 'protocol.json').read_text())
    for source, expected in protocol['source_sha256'].items():
        if file_sha256(ROOT / source) != expected:
            raise ValueError(f'Archived pilot source differs at {source}')
    cfg = yaml.safe_load((path / 'config.yaml').read_text())['real']
    plan = json.loads((path / 'batch_plan.json').read_text())['real']
    train_clips = tuple(map(tuple, protocol['real_train_clips']))
    val_clips = tuple(map(tuple, protocol['real_val_clips']))
    if (len(plan), protocol['real_updates'], protocol['real_batch'], protocol['seeds'][0],
            cfg['mos_data_params']['previous_offsets'], protocol['real_grid'],
            cfg['mos_augmentation']['mode'], cfg['mos_auxiliary']['enabled'],
            cfg['mos_model_params']['semantic_fusion'], cfg['mos_model_params']['radius']) != (
            300, 300, 4, SEED, [8], [64, 512], 'none', False, 'none', 1):
        raise ValueError('Archive differs from the original C run')
    if plan != batches_for_groups(sum(end - start for _, start, end in train_clips), 4, 300, SEED):
        raise ValueError('Regenerated batch plan differs from the archive')
    with (path / 'real_pilot.csv').open() as handle:
        rows = [r for r in csv.DictReader(handle) if
                (r['variant'], r['seed'], r['step']) == ('C', '42', '300')]
    record = {(int(r['frame']), r['mode']): r for r in rows}
    expected_cases = {(frame, mode) for _, lo, hi in val_clips for frame in range(lo, hi) for mode in MODES}
    if set(record) != expected_cases or len(rows) != len(expected_cases):
        raise ValueError('Archived validation conditions are incomplete')
    return cfg, plan, train_clips, val_clips, record


def frame_ids(clips, smoke=False):
    return [frame for _, start, end in clips for frame in range(start, min(end, start + 2) if smoke else end)]


class ValidationInputs:
    def __init__(self, root, cfg, archived):
        root = sequence_root(root)
        self.sequence = root / '08'
        self.scans = index_sequences(root, ['08'])['08']
        self.poses = load_poses(self.sequence, len(self.scans))
        self.cfg = cfg
        self.archived = archived
        self.offset = cfg['mos_data_params']['previous_offsets'][0]
        mp = cfg['model_params']
        self.projection = (mp['grid_height'], mp['grid_width'], mp['FOV_UP'], mp['FOV_DOWN'])

    def inputs(self, frame):
        donor = int(self.archived[frame, 'alternate_history']['donor_frame'])
        actual, missing = temporal_input(self.scans, frame, self.poses, self.cfg, 'strict', True)
        donor_case, donor_missing = temporal_input(self.scans, donor + self.offset, self.poses, self.cfg, 'strict', True)
        if missing or donor_missing:
            raise ValueError(f'Missing original History for {frame}')
        x, valid, dt = actual
        donor_x, donor_valid, _ = donor_case
        alternate = (torch.cat((donor_x[:, :1], x[:, -1:]), dim=1),
                     torch.cat((donor_valid[:, :1], valid[:, -1:]), dim=1), dt)
        cases = dict(zip(MODES, (actual, apply_temporal_ablation(actual, 'mask_history'), alternate)))
        for mode, inputs in cases.items():
            if not np.allclose(coverage(inputs), [float(self.archived[frame, mode][k]) for k in
                                                  ('history_occupancy', 'history_current_overlap')], atol=1e-8, rtol=0):
                raise ValueError(f'History geometry differs at {frame:06d}/{mode}')
        return cases

    def point_basis(self, frame, actual):
        scan = self.scans[frame]
        label = self.sequence / 'labels' / f'{scan.stem}.label'
        points = read_scan(scan)
        target = read_point_gt(label, len(points))
        instances = (np.fromfile(label, dtype='<u4') >> 16).astype(np.uint16)
        current = lmnet_projection(points, *self.projection)
        scored_ids = np.flatnonzero(current.usable & (target >= 0))
        past = frame - self.offset
        past_points = transform_points(read_scan(self.scans[past]), np.linalg.solve(self.poses[frame], self.poses[past]))
        history = lmnet_projection(past_points, *self.projection)
        history_instances = (np.fromfile(self.sequence/'labels'/f'{past:06d}.label', dtype='<u4') >> 16).astype(np.uint16)
        occupied = current.occupied
        if not (np.array_equal(occupied, actual[1][0, -1].numpy())
                and np.array_equal(history.occupied, actual[1][0, 0].numpy())):
            raise ValueError(f'Reprojection masks differ at {frame}')
        row = self.archived[frame, 'full']
        if (len(scored_ids) != int(row['n_gt_valid'])
                or int((target[scored_ids] == 1).sum()) != int(row['tp_moving']) + int(row['fn_moving'])
                or abs(float(row['unprojection_usable_fraction']) - current.usable.mean()) > 1e-8):
            raise ValueError(f'Original point basis differs at {frame}')
        winner = current.indices[occupied]
        visibility = np.full(occupied.shape, -1, np.int8)
        visibility[occupied] = target[winner]
        ranges = np.zeros(occupied.shape, np.float32)
        ranges[occupied] = current.ranges[winner]
        current_id = np.zeros(occupied.shape, np.uint16)
        current_id[occupied] = instances[winner]
        history_id = np.zeros(occupied.shape, np.uint16)
        history_id[history.occupied] = history_instances[history.indices[history.occupied]]
        arrays = dict(point_index=scored_ids.astype(np.int32), n_original_points=np.asarray(len(points), np.int32),
                      rows=current.rows[scored_ids].astype(np.int16), cols=current.cols[scored_ids].astype(np.int16),
                      target=target[scored_ids].astype(np.int8), instance=instances[scored_ids],
                      current_winner_index=current.indices, current_winner_target=visibility,
                      current_winner_instance=current_id, current_range=ranges, history_winner_instance=history_id)
        sources = dict(scan=str(scan), scan_sha256=file_sha256(scan), labels=str(label),
                       labels_sha256=file_sha256(label))
        return arrays, sources

    def metadata(self, frame):
        return dict(sequence='08', current_frame=frame, clip=self.archived[frame, 'full']['clip'],
                    history_frames=[frame-self.offset, None, int(self.archived[frame, 'alternate_history']['donor_frame'])],
                    donor_current_frame=int(self.archived[frame, 'alternate_history']['donor_frame'])+self.offset,
                    modes=MODES, class_order=CLASSES)


@torch.inference_mode()
def logits(model, inputs, grid):
    observed = {}

    def capture(name):
        def hook(_module, _args, value):
            observed[name] = value
        return hook

    def capture_validity(_module, args):
        observed['history_feature_valid'] = args[3]
        observed['current_feature_valid'] = args[2]

    handles = [
        model.temporal.change.register_forward_hook(capture('delta')),
        model.spatial_head.register_forward_hook(capture('native')),
        model.temporal.register_forward_pre_hook(capture_validity),
    ]
    try:
        full = model(*inputs)
    finally:
        for handle in handles:
            handle.remove()
    b = inputs[0].shape[0]
    native = observed['native']
    if (observed['delta'].shape != (b, 256, *grid) or native.shape != (b, 2, *grid)
            or full.shape != (b, 2, 64, 512)):
        raise ValueError('Observed model shapes differ from variant configuration')
    valid = F.adaptive_max_pool2d(inputs[1].flatten(0, 1).unsqueeze(1).float(), grid).bool()
    valid = valid.reshape(b, 2, 1, *grid)
    if not (torch.equal(valid[:, :1], observed['history_feature_valid'])
            and torch.equal(valid[:, -1], observed['current_feature_valid'])):
        raise ValueError('Temporal validity differs from pooled input occupancy')
    if any(v.dtype != torch.float32 or not bool(torch.isfinite(v).all()) for v in (native, full)):
        raise ValueError('The logit export requires finite FP32 outputs')
    if not torch.equal(F.interpolate(native, (64, 512), mode='bilinear', align_corners=False), full):
        raise ValueError('Exported native logits do not reproduce the model interpolation')
    return native.cpu().numpy(), full.cpu().numpy()


def check_neighborhood(variant):
    option = variant_options(variant)
    h, w = option['grid']
    radius = option['radius']
    actual = local_candidates(torch.arange(1, h*w + 1).reshape(1, 1, 1, h, w).float(), radius)
    actual = actual[0, :, :, 0].reshape(h, w, -1).numpy()
    offsets = [(dy, dx) for dy in range(-radius, radius+1) for dx in range(-radius, radius+1)]
    expected = np.asarray([[[1+(y+dy)*w+(x+dx)%w if 0 <= y+dy < h else 0
                             for dy, dx in offsets] for x in range(w)] for y in range(h)])
    if not np.array_equal(actual, expected):
        raise ValueError('Unexpected effective Attention neighborhood')
    return dict(**option, offsets_yx=offsets, spatial_candidates=len(offsets), extra_no_match_token=1,
                max_center_distance_input_yx=[radius * (64//h), radius * (512//w)],
                azimuth_padding='circular', elevation_invalid='zero validity / masked',
                occupancy='adaptive max-pool, invalid history candidates masked')


def write_npz(path, **arrays):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)
