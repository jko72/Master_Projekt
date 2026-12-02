#!/usr/bin/env python3
"""Trace fixed-Current History interventions at a checkpoint, before point KNN."""

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch
import yaml

from evaluate_mos_benchmark import (
    apply_temporal_ablation, index_sequences, load_adapter, load_poses,
    online_lmnet_pixel_target, read_scan, sequence_root, temporal_input, transform_points,
)
from helper.history_testbed import file_sha256
from helper.mos_label_helper import map_semantickitti_to_mos
from helper.mos_projection import lmnet_projection
from train_temporal_mos_e2e import make_loader


def norm(tensor):
    return float(tensor.double().norm())


def fraction(num, den):
    return num / den if den else None


def quantiles(values, prefix):
    if not values.size:
        return {}
    return {f'{prefix}_{name}': float(value) for name, value in
            zip(('median', 'p95', 'max'), np.quantile(values, (.5, .95, 1)))}


def coverage(inputs):
    past, current = inputs[1][0].cpu().numpy()
    both = past & current
    return dict(current_valid_pixels=int(current.sum()), history_valid_pixels=int(past.sum()),
                overlapping_pixels=int(both.sum()), overlap_over_current=float(both.sum() / current.sum()),
                occupancy_iou=float(both.sum() / (past | current).sum()))


class ForwardTrace:
    def __init__(self, model):
        self.model = model
        self.handles = [
            model.temporal.change.register_forward_hook(self.save_delta),
            model.temporal.register_forward_hook(self.save_fusion),
            model.decoder.register_forward_pre_hook(self.save_decoder_input),
        ]

    def save_delta(self, _module, _args, output):
        self.values['delta'] = output

    def save_fusion(self, _module, args, output):
        current, history, valid, history_valid, dt, _ = args
        self.values.update(current=current, history=history, valid=valid, history_valid=history_valid, dt=dt)
        if isinstance(output, tuple):
            self.values.update(fused=output[0], no_match=output[1]['null_weight'])
        else:
            self.values['fused'] = output

    def save_decoder_input(self, _module, args):
        self.values.update(decoder_input=args[0], skips=args[1])

    def run(self, inputs, bypass=False, diagnostics=True):
        self.values = {}
        diagnostics = diagnostics and not bypass
        output = self.model(*inputs, return_diagnostics=diagnostics, disable_temporal_fusion=bypass)
        self.values['logits'] = output[0] if diagnostics else output
        return self.values

    def close(self):
        for handle in self.handles:
            handle.remove()


def stage_metrics(reference, changed, gamma):
    valid = reference['valid'].expand_as(reference['current'])
    current_norm = norm(reference['current'][valid])
    decoder_diff = changed['decoder_input'] - reference['decoder_input']
    if any(not torch.equal(a, b) for a, b in zip(reference['skips'], changed['skips'])):
        raise ValueError('Decoder skips changed while Current was fixed')
    metrics = dict(
        current_bottleneck_l2=current_norm,
        decoder_input_difference_current_l2=fraction(norm(decoder_diff[valid]), current_norm),
        decoder_skips_equal=True,
        logits_bitwise_equal=torch.equal(reference['logits'], changed['logits']),
    )
    if 'delta' not in changed:
        return metrics
    for key in ('current', 'valid', 'dt'):
        if not torch.equal(reference[key], changed[key]):
            raise ValueError(f'Fixed Current intervention unexpectedly changed {key}')
    delta_diff = reference['delta'].double() - changed['delta'].double()
    scaled_diff = gamma.double() * delta_diff
    delta_l2 = norm(delta_diff[valid])
    scaled_l2 = norm(scaled_diff[valid])
    fused_diff = norm((reference['fused'].double() - changed['fused'].double())[valid])
    ref_delta_l2 = norm(reference['delta'][valid])
    valid_cells = reference['valid'].squeeze(1)
    no_match = changed.get('no_match', reference['no_match'])[valid_cells].cpu().numpy()
    metrics.update(
        delta_difference_l2=delta_l2,
        delta_difference_current_l2=fraction(delta_l2, current_norm),
        delta_difference_reference_delta_l2=fraction(delta_l2, ref_delta_l2),
        scaled_delta_difference_l2=scaled_l2,
        scaled_delta_difference_current_l2=fraction(scaled_l2, current_norm),
        scaled_over_unscaled=fraction(scaled_l2, delta_l2),
        observed_pre_gate_difference_current_l2=fraction(fused_diff, current_norm),
        update_current_l2=fraction(norm((changed['fused'] - changed['current'])[valid]), current_norm),
        encoder_history_difference_relative_l2=fraction(
            norm(changed['history'] - reference['history']), norm(reference['history'])),
        history_bottleneck_valid_fraction=float(changed['history_valid'].float().mean()),
        no_match_mean=float(no_match.mean()),
        **quantiles(no_match, 'no_match'),
    )
    return metrics


def geometry(scans, poses, sequence, frame, history_frame, cfg, target, projected_range):
    options = cfg['model_params']
    projection_args = (options['grid_height'], options['grid_width'],
                       options['FOV_UP'], options['FOV_DOWN'])
    current, past = (read_scan(scans[i]) for i in (frame, history_frame))
    labels = [np.fromfile(sequence / 'labels' / f'{scans[i].stem}.label', np.uint32)
              for i in (frame, history_frame)]
    transform = np.linalg.solve(poses[frame], poses[history_frame])
    aligned = transform_points(past, transform)
    cur_proj, past_proj, unaligned_proj = [lmnet_projection(points, *projection_args)
                                          for points in (current, aligned, past)]
    both = cur_proj.occupied & past_proj.occupied
    past_range = np.zeros_like(projected_range)
    past_range[past_proj.occupied] = past_proj.ranges[past_proj.indices[past_proj.occupied]]
    range_diff = np.abs(projected_range - past_range)
    t = target.numpy()
    rows = []
    for name, label in (('static', 0), ('moving', 1)):
        mask = t == label
        values = range_diff[both & mask]
        rows.append(dict(row_type='range_overlap', group=name, n_pixels=int(mask.sum()),
                         overlapping_pixels=values.size, **quantiles(values, 'range_abs_diff_m')))

    raw_current, raw_past = labels
    cur_label = np.zeros_like(t, dtype=np.uint32)
    past_label = np.zeros_like(t, dtype=np.uint32)
    cur_label[cur_proj.occupied] = raw_current[cur_proj.indices[cur_proj.occupied]]
    past_label[past_proj.occupied] = raw_past[past_proj.indices[past_proj.occupied]]
    moving_ids, counts = np.unique(cur_label[(t == 1) & ((cur_label >> 16) != 0)],
                                   return_counts=True)
    past_instances = raw_past >> 16
    visible_ids = set(past_instances.tolist())
    candidates = [(int(n), int(raw)) for raw, n in zip(moving_ids, counts) if
                  int(raw) >> 16 in visible_ids]
    if candidates:
        _, raw = max(candidates)
        instance = raw >> 16
        current_object = cur_label == raw
        past_same = (past_label >> 16) == instance
        num_shared = int((current_object & past_same).sum())
        center_current = np.median(current[(raw_current >> 16) == instance, :3], axis=0)
        center_past = np.median(aligned[past_instances == instance, :3], axis=0)
        rows.append(dict(row_type='geometry_trace', group='moving_instance', instance_id=instance,
                         semantic_id=raw & 0xFFFF, n_pixels=int(current_object.sum()),
                         history_valid_pixels=int(past_same.sum()), overlapping_pixels=num_shared,
                         instance_center_displacement_m=float(np.linalg.norm(center_current - center_past)),
                         **quantiles(range_diff[both & current_object], 'range_abs_diff_m')))

    road = both & ((cur_label & 0xFFFF) == 40) & ((past_label & 0xFFFF) == 40)
    # Pick a 16x64 tile by available road support, independent of range differences.
    h, w = road.shape
    counts = road.reshape(h // 16, 16, w // 64, 64).sum((1, 3))
    py, px = np.unravel_index(counts.argmax(), counts.shape)
    tile = (slice(py * 16, (py + 1) * 16), slice(px * 64, (px + 1) * 64))
    rows.append(dict(row_type='geometry_trace', group='road', row_start=int(py * 16),
                     col_start=int(px * 64), overlapping_pixels=int(road[tile].sum()),
                     **quantiles(range_diff[tile][road[tile]], 'range_abs_diff_m')))
    return dict(ego_translation_m=float(np.linalg.norm(transform[:3, 3])),
                ego_rotation_degrees=float(np.rad2deg(np.arccos(
                    np.clip((np.trace(transform[:3, :3]) - 1) / 2, -1, 1)))),
                unaligned_overlap_over_current=float(
                    (cur_proj.occupied & unaligned_proj.occupied).sum() / cur_proj.occupied.sum())), rows


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    reference_metadata = yaml.safe_load(args.benchmark_config.read_text())
    digest = file_sha256(args.checkpoint)
    if digest != reference_metadata['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from the archived benchmark')
    device = torch.device(args.device)
    model, cfg, payload = load_adapter(args.checkpoint, device)
    if cfg != reference_metadata['checkpoint_model_config'] or payload['epoch'] != reference_metadata['checkpoint_epoch']:
        raise ValueError('Checkpoint config or epoch differs from the archived benchmark')
    if cfg['mos_data_params']['previous_offsets'] != [8] or hasattr(model, 'temporal_skip2'):
        raise ValueError('This trace expects the offset-8 bottleneck-only checkpoint')
    root = sequence_root(args.dataset_root)
    scans = index_sequences(root, ['08'])['08']
    sequence = root / '08'
    poses = load_poses(sequence, len(scans))
    loader_cfg = copy.deepcopy(cfg)
    loader_cfg['dataset_path'] = str(root)
    loader_cfg['mos_augmentation'] = {'mode': 'none'}
    loader = make_loader(loader_cfg, 'val', batch_size=1, workers=0, device=device).dataset
    frame_to_index = {sample['frame_index']: i for i, sample in enumerate(loader.samples)}
    history_init = reference_metadata['history_init']
    rows, totals = [], {}
    trace = ForwardTrace(model)
    try:
        for frame in args.frames:
            if not 8 <= frame < len(scans):
                raise ValueError(f'Frame {frame} must have real offset-8 History')
            common = dict(sequence='08', frame=scans[frame].stem, checkpoint_sha256=digest)
            actual, missing, projected_range = temporal_input(
                scans, frame, poses, cfg, history_init, True, return_projected_range=True)
            x, valid, dt, target, _, meta = loader[frame_to_index[frame]]
            point_ids = np.fromfile(sequence / 'labels' / f'{scans[frame].stem}.label', np.uint32)
            benchmark_target = online_lmnet_pixel_target(
                read_scan(scans[frame]), map_semantickitti_to_mos(point_ids & 0xFFFF), cfg)
            target_equal = np.array_equal(target.numpy(), benchmark_target)
            if missing or not (torch.equal(x, actual[0][0]) and torch.equal(valid, actual[1][0])
                               and torch.equal(dt, actual[2][0]) and target_equal):
                raise ValueError(f'Validation and benchmark inputs differ on frame {frame}')
            past_frame = frame - 8
            if (meta['frame_stem'] != scans[frame].stem or meta['previous_offsets'] != [8]
                    or Path(meta['history_paths'][0]).stem != scans[past_frame].stem):
                raise ValueError(f'Unexpected Current/History metadata for frame {frame}')
            geo, geo_rows = geometry(scans, poses, sequence, frame, past_frame, cfg, target, projected_range)
            rows.append(dict(common, row_type='input', history_frame=scans[past_frame].stem,
                             offset=8, dt_seconds=float(dt[0]), current_dt_seconds=float(dt[-1]),
                             channels=','.join(meta['channel_names']), normalization=meta['normalization'],
                             loader_benchmark_equal=True, target_equal=target_equal,
                             **coverage(actual), **geo))
            rows.extend(dict(common, history_frame=scans[past_frame].stem, **row) for row in geo_rows)
            donor_frame = 8 + ((frame - 8 + args.donor_shift) % (len(scans) - 8))
            if donor_frame == frame:
                raise ValueError('Donor shift must select a different real History')
            donor, _ = temporal_input(scans, donor_frame, poses, cfg, history_init, True)
            alternative = (torch.cat((donor[0][:, :1], actual[0][:, -1:]), dim=1),
                           torch.cat((donor[1][:, :1], actual[1][:, -1:]), dim=1), actual[2])
            actual = tuple(value.to(device) for value in actual)
            reference = trace.run(actual)
            margins = (reference['logits'][:, 1].double() - reference['logits'][:, 0].double())[0]
            inputs = dict(normal_repeat=actual, mask_history=apply_temporal_ablation(actual, 'mask_history'),
                          alternate_real_history=tuple(value.to(device) for value in alternative),
                          bypass_temporal=actual)
            valid_now = actual[1][0, -1].cpu().numpy()
            label = target.numpy()
            for mode, inputs_for_mode in inputs.items():
                changed = trace.run(inputs_for_mode, bypass=mode == 'bypass_temporal',
                                    diagnostics=mode != 'normal_repeat')
                out = changed['logits']
                change = ((out[:, 1].double() - out[:, 0].double())[0] - margins).cpu().numpy()
                flips = (out.argmax(1) != reference['logits'].argmax(1))[0].cpu().numpy()
                history_frame = None if mode == 'mask_history' else (
                    donor_frame - 8 if mode == 'alternate_real_history' else past_frame)
                metadata = dict(common, mode=mode, offset=8, dt_seconds=float(dt[0]),
                                history_frame=scans[history_frame].stem if history_frame is not None else '',
                                donor_current_frame=scans[donor_frame].stem if mode == 'alternate_real_history' else '')
                rows.append(dict(metadata, row_type='stage', **coverage(inputs_for_mode),
                                 **stage_metrics(reference, changed, model.temporal.gamma)))
                for group, mask in (('all_current_valid', valid_now),
                                    ('moving', valid_now & (label == 1)),
                                    ('static', valid_now & (label == 0))):
                    values, n_flips = change[mask], int(flips[mask].sum())
                    rows.append(dict(metadata, row_type='logits', group=group, n_pixels=values.size,
                                     class_flips=n_flips, **quantiles(values, 'signed_margin_change'),
                                     **quantiles(np.abs(values), 'abs_margin_change')))
                    totals.setdefault((mode, group), []).append((values, n_flips))
            print(f'Frame {frame}: {int(valid_now.sum())} valid Current pixels', flush=True)
    finally:
        trace.close()
    for (mode, group), parts in totals.items():
        values = np.concatenate([part[0] for part in parts])
        rows.append(dict(row_type='logits_pooled', sequence='08', checkpoint_sha256=digest, mode=mode,
                         group=group, n_pixels=values.size, class_flips=sum(part[1] for part in parts),
                         **quantiles(values, 'signed_margin_change'), **quantiles(np.abs(values), 'abs_margin_change')))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with args.output.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--benchmark-config', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--frames', type=int, nargs='+', default=[8, 1000, 2000, 3000, 4070])
    parser.add_argument('--donor-shift', type=int, default=200)
    run(parser.parse_args())
