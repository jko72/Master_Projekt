#!/usr/bin/env python3
"""Reproduce the point basis and input geometry of the archived C failure clips."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F
import yaml

from evaluate_mos_benchmark import (
    apply_temporal_ablation, index_sequences, load_poses, read_scan, sequence_root,
    temporal_input, transform_points,
)
from helper.history_testbed import file_sha256, write_json
from helper.mos_benchmark_eval import add_counts, point_metrics, read_point_gt
from helper.mos_point_projection import ProjectionConfig, original_points_to_pixels
from helper.mos_projection import lmnet_projection
from models.range_view_local_temporal_attention import local_candidates
from temporal_mos_short_core import write_rows
from temporal_mos_short_pilot import coverage


ROOT = Path(__file__).resolve().parents[1]
CLIPS = ('08/000212', '08/002004', '08/001637')
MODES = ('full', 'mask_history', 'alternate_history')
COUNTS = ('tp_moving', 'fp_moving', 'fn_moving', 'tn_static', 'n_gt_valid',
          'moving_corrected_by_true_history', 'moving_new_errors_with_true_history',
          'static_corrected_by_true_history', 'static_new_errors_with_true_history')


def fraction(num, den):
    return float(num / den) if den else None


def median(values):
    values = [value for value in values if value is not None]
    return float(np.median(values)) if values else None


def winner_image(projection, values, missing):
    image = np.full(projection.indices.shape, missing, dtype=values.dtype)
    image[projection.occupied] = values[projection.indices[projection.occupied]]
    return image


def groups_for_frame(scored_moving, instances, winner_instances, winner_mos, rows, cols, frame):
    for instance in np.unique(instances[scored_moving]):
        mask = scored_moving & (instances == instance)
        if instance:
            yield str(instance), 'instance_id', mask, (winner_instances == instance) & (winner_mos == 1)
            continue
        # Anonymous GT is tracked only within the frame. Use visible projected
        # moving components; retain any occluded remainder as an unknown group.
        components, count = ndimage.label((winner_instances == 0) & (winner_mos == 1),
                                          structure=np.ones((3, 3)))
        assignments = components[rows[mask], cols[mask]]
        for component in range(count + 1):
            assigned = np.flatnonzero(mask)[assignments == component]
            if not len(assigned):
                continue
            points = np.zeros_like(mask)
            points[assigned] = True
            footprint = (components == component) if component else np.zeros_like(components, dtype=bool)
            yield f'{frame:06d}/cc{component}', 'frame_component' if component else 'anonymous_occluded', points, footprint


def pooled_mask(mask, shape):
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    return F.adaptive_max_pool2d(tensor, shape).bool()


def local_candidate_counts(pooled, radius, feature_shape):
    candidates = local_candidates(pooled[:, None].float(), radius)[0, ..., 0].sum(-1)
    return candidates.reshape(feature_shape).numpy()


def project_scan(points, spec):
    return lmnet_projection(points, spec.height, spec.width, spec.fov_up, spec.fov_down)


def aligned_projection(scans, poses, spec, past, current):
    points = transform_points(read_scan(scans[past]), np.linalg.solve(poses[current], poses[past]))
    return project_scan(points, spec)


def mark_boundaries(ax, mask, color, width=1.1):
    if mask.any():
        ax.contour(mask, levels=[.5], colors=[color], linewidths=width)


def plot_frame(output, clip, frame, ranges, winner_mos, main_footprint,
               object_id, occupancy, cells_fraction, counts):
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), layout='constrained')
    h, w = ranges.shape
    fig.suptitle(f'Sequenz 08 · Clip {clip[-6:]} · Frame {frame:06d}\n'
                 f'Eingabegeometrie | archivierte Zähler mit echter History · TP {counts["tp_moving"]:,}, FP {counts["fp_moving"]:,}',
                 fontsize=14, fontweight='semibold')
    distance = axes[0].imshow(np.ma.masked_where(ranges == 0, ranges),
                              cmap='viridis', vmin=0, vmax=70, interpolation='nearest')
    fig.colorbar(distance, ax=axes[0], shrink=.8, label='Distanz (m)')
    axes[0].set_title(f'Current-Rangebild · bewegte GT in Magenta · Objekt {object_id} in Cyan', loc='left')
    share = axes[1].imshow(cells_fraction, vmin=0, vmax=1, cmap='cividis', interpolation='nearest',
                           extent=(-.5, w - .5, h - .5, -.5))
    fig.colorbar(share, ax=axes[1], shrink=.8, label='Anteil Moving-GT')
    axes[1].set_title('Bewegte GT unter gelabelten Pixeln je Feature-Zelle (4 × 32)', loc='left')
    for ax, (title, occupied) in zip(axes[2:], occupancy):
        image = ax.imshow(occupied.astype(float), vmin=0, vmax=1, cmap='Blues', interpolation='nearest')
        fig.colorbar(image, ax=ax, shrink=.8, ticks=[0, 1], label='History-Belegung')
        ax.set_title(title, loc='left')
    for ax in axes:
        mark_boundaries(ax, winner_mos == 1, '#e052b1', .65)
        mark_boundaries(ax, main_footprint, '#00e9ff')
        ax.set(xlim=(-.5, w - .5), ylim=(h - .5, -.5), ylabel='Zeile')
        ax.label_outer()
    axes[-1].set_xlabel('Range-View-Spalte')
    fig.savefig(output / f'clip_{clip[-6:]}_eingabegeometrie.png', dpi=145)
    plt.close(fig)


def inspect_frame(sequence, scan_paths, poses, cfg, spec, feature_shape, frame, archived):
    clip = archived['full']['clip']
    labels_dir = sequence / 'labels'
    points = read_scan(scan_paths[frame])
    label_path = labels_dir / f'{frame:06d}.label'
    raw = np.fromfile(label_path, dtype='<u4')
    target = read_point_gt(label_path, len(points))
    instances = raw >> 16
    rows, cols, usable = original_points_to_pixels(points, spec)
    scored = usable & (target >= 0)
    moving = scored & (target == 1)
    current = project_scan(points, spec)
    winner_mos = winner_image(current, target, -1)
    winner_instances = winner_image(current, instances, 0)
    current_range = winner_image(current, current.ranges, 0)
    offset = cfg['mos_data_params']['previous_offsets'][0]
    donor = int(archived['alternate_history']['donor_frame'])
    inputs, missing = temporal_input(scan_paths, frame, poses, cfg, 'strict', True)
    donor_inputs, donor_missing = temporal_input(scan_paths, donor + offset, poses, cfg, 'strict', True)
    if missing or donor_missing or not np.array_equal(inputs[1][0, -1].numpy(), current.occupied):
        raise ValueError(f'Projection differs from original inputs at {frame}')
    x, valid, dt = inputs
    donor_x, donor_valid, _ = donor_inputs
    alternate = (torch.cat((donor_x[:, :1], x[:, -1:]), dim=1),
                 torch.cat((donor_valid[:, :1], valid[:, -1:]), dim=1), dt)
    case_inputs = {'full': inputs, 'mask_history': apply_temporal_ablation(inputs, 'mask_history'),
                   'alternate_history': alternate}
    projections = {'full': aligned_projection(scan_paths, poses, spec, frame - offset, frame),
                   'alternate_history': aligned_projection(scan_paths, poses, spec, donor, donor + offset)}
    hist_inst = np.fromfile(labels_dir / f'{frame - offset:06d}.label', dtype='<u4') >> 16
    hist_instances = winner_image(projections['full'], hist_inst, 0)
    radius = cfg['mos_model_params']['radius']
    all_frames, instances_rows, footprints, supports = [], [], {}, {}
    for mode, case in case_inputs.items():
        original = archived[mode]
        archive_values = {key: int(original[key]) for key in COUNTS}
        past, overlap = coverage(case)
        hist = case[1][0, 0].numpy()
        if (archive_values['n_gt_valid'] != int(scored.sum()) or
                archive_values['tp_moving'] + archive_values['fn_moving'] != int(moving.sum()) or
                archive_values['tn_static'] + archive_values['fp_moving'] != int((scored & ~moving).sum())):
            raise ValueError(f'Point basis differs at {frame}, {mode}')
        if not np.allclose((past, overlap, usable.mean()),
                           [float(original[k]) for k in ('history_occupancy', 'history_current_overlap',
                                                        'unprojection_usable_fraction')], rtol=0, atol=1e-8):
            raise ValueError(f'Archived coverage differs at {frame}, {mode}')
        if mode in projections and not np.array_equal(projections[mode].occupied, hist):
            raise ValueError(f'Historical projection differs at {frame}, {mode}')
        pooled = pooled_mask(hist, feature_shape)
        candidate_count = local_candidate_counts(pooled, radius, feature_shape)
        range_diff = (np.abs(current_range - winner_image(projections[mode], projections[mode].ranges, 0))
                      if mode in projections else None)
        supports[mode] = (hist, pooled, candidate_count, range_diff)
        all_frames.append(dict(clip=clip, frame=f'{frame:06d}', mode=mode,
                               donor_history_frame=f'{donor:06d}' if mode == 'alternate_history' else '',
                               history_frame=f'{frame - offset:06d}' if mode == 'full' else '',
                               valid_scored_points=int(scored.sum()), gt_moving_points=int(moving.sum()),
                               current_moving_pixels=int((winner_mos == 1).sum()),
                               current_moving_points_at_static_winner=int(np.sum(winner_mos[rows[moving], cols[moving]] == 0)),
                               history_occupancy=past, history_current_overlap=overlap,
                               history_feature_cells=int(pooled.sum()), unprojection_usable_fraction=float(usable.mean()),
                               **archive_values, **point_metrics(archive_values)))
    fh, fw = feature_shape
    labeled_cells = (winner_mos >= 0).reshape(fh, spec.height // fh, fw, spec.width // fw).sum((1, 3))
    moving_cells = (winner_mos == 1).reshape(fh, spec.height // fh, fw, spec.width // fw).sum((1, 3))
    cells_fraction = np.divide(moving_cells, labeled_cells, out=np.zeros(feature_shape), where=labeled_cells > 0)

    for group, source, obj_points, footprint in groups_for_frame(moving, instances, winner_instances,
                                                                  winner_mos, rows, cols, frame):
        cells_pool = pooled_mask(footprint, feature_shape)
        cells = cells_pool[0, 0].numpy()
        cells_hr = cells.repeat(spec.height // fh, axis=0).repeat(spec.width // fw, axis=1)
        static_in_cells = int((cells_hr & (winner_mos == 0)).sum())
        labeled_in_cells = int((cells_hr & (winner_mos >= 0)).sum())
        ring = ndimage.binary_dilation(np.pad(footprint, ((0, 0), (2, 2)), mode='wrap'),
                                      structure=np.ones((5, 5)))[:, 2:-2] & (winner_mos == 0)
        point_total = int(obj_points.sum())
        frame_tp = int(archived['full']['tp_moving'])
        row = dict(clip=clip, frame=f'{frame:06d}', instance=group, id_source=source,
                   semantic_ids=';'.join(map(str, np.unique(raw[obj_points] & 65535))),
                   point_count=point_total, range_m_median=median(current.ranges[obj_points]),
                   projected_bins_including_collisions=len(np.unique(rows[obj_points] * spec.width + cols[obj_points])),
                   winning_object_pixels=int(footprint.sum()), touched_feature_cells=int(cells.sum()),
                   static_share_in_cells=fraction(static_in_cells, labeled_in_cells),
                   points_at_static_winner=int(np.sum(winner_mos[rows[obj_points], cols[obj_points]] == 0)),
                   static_ring_pixels=int(ring.sum()),
                   archive_full_tp_lower_bound=max(0, frame_tp - (int(moving.sum()) - point_total)),
                   archive_full_tp_upper_bound=min(point_total, frame_tp))
        if source == 'instance_id':
            historical_instance = hist_instances == int(group)
            instance_candidates = local_candidate_counts(pooled_mask(historical_instance, feature_shape), radius, feature_shape)
            instance_cells = int((cells & (instance_candidates > 0)).sum())
            row.update(true_history_same_instance_pixels=int((footprint & historical_instance).sum()),
                       true_history_same_instance_points_raw=int((hist_inst == int(group)).sum()),
                       true_history_same_instance_winning_pixels=int(historical_instance.sum()),
                       true_history_local_same_instance_cells=instance_cells,
                       true_history_local_same_instance_cell_fraction=fraction(instance_cells, cells.sum()))
        for mode, (hist, _, candidates, range_diff) in supports.items():
            row.update({f'{mode}_valid_same_ray': int((footprint & hist).sum()),
                        f'{mode}_same_ray_fraction': fraction((footprint & hist).sum(), footprint.sum()),
                        f'{mode}_candidate_cells': int((cells & (candidates > 0)).sum()),
                        f'{mode}_candidate_cell_fraction': fraction((cells & (candidates > 0)).sum(), cells.sum()),
                        f'{mode}_candidates_per_cell_median': median(candidates[cells]),
                        f'{mode}_object_range_difference_m_median': median(range_diff[footprint & hist])
                        if range_diff is not None else None,
                        f'{mode}_ring_range_difference_m_median': median(range_diff[ring & hist])
                        if range_diff is not None else None})
        instances_rows.append(row)
        footprints[group] = footprint
    if sum(row['point_count'] for row in instances_rows) != int(moving.sum()):
        raise ValueError(f'Instance grouping lost moving points at {frame}')
    main = max(instances_rows, key=lambda row: row['winning_object_pixels'])
    visual = (clip, frame, current_range, winner_mos, footprints[main['instance']], main['instance'],
              [('Ego-kompensierte echte History', supports['full'][0]),
               (f'Fremde History · Donor-Frame {donor:06d}', supports['alternate_history'][0])],
              cells_fraction, all_frames[0])
    return all_frames, instances_rows, visual


def aggregate(frame_rows, instances):
    clip_rows, instance_rows = [], []
    for clip in CLIPS:
        for mode in MODES:
            frames = [r for r in frame_rows if r['clip'] == clip and r['mode'] == mode]
            totals = {}
            for frame in frames:
                add_counts(totals, {key: frame[key] for key in COUNTS})
            moving_points = totals['tp_moving'] + totals['fn_moving']
            precision_ceiling = (fraction(moving_points, moving_points + totals['fp_moving'])
                                 if totals['tp_moving'] == 0 else None)
            clip_rows.append(dict(clip=clip, mode=mode, n_frames=len(frames),
                                  gt_moving_rate=moving_points / totals['n_gt_valid'],
                                  precision_ceiling_at_lower_threshold_if_zero_tp=precision_ceiling,
                                  frames_with_moving_tp=sum(r['tp_moving'] > 0 for r in frames),
                                  history_current_overlap_median=median([r['history_current_overlap'] for r in frames]),
                                  **totals, **point_metrics(totals)))
        grouped = {}
        for row in instances:
            if row['clip'] == clip:
                grouped.setdefault((row['instance'], row['id_source']), []).append(row)
        for (group, source), members in grouped.items():
            stats = dict(clip=clip, instance=group, id_source=source, n_frames=len(members),
                         first_frame=members[0]['frame'], last_frame=members[-1]['frame'],
                         semantic_ids=';'.join(sorted({sid for row in members for sid in row['semantic_ids'].split(';')})),
                         point_frame_observations=sum(r['point_count'] for r in members),
                         full_tp_lower_bound=sum(r['archive_full_tp_lower_bound'] for r in members),
                         full_tp_upper_bound=sum(r['archive_full_tp_upper_bound'] for r in members))
            for key in ('range_m_median', 'winning_object_pixels', 'touched_feature_cells', 'static_share_in_cells',
                        'points_at_static_winner', 'true_history_same_instance_pixels',
                        'true_history_same_instance_points_raw', 'true_history_local_same_instance_cell_fraction', 'full_same_ray_fraction',
                        'full_candidate_cell_fraction', 'full_candidates_per_cell_median',
                        'alternate_history_same_ray_fraction', 'alternate_history_candidate_cell_fraction'):
                stats[f'frame_median_{key}'] = median([r.get(key) for r in members])
            instance_rows.append(stats)
    return clip_rows, instance_rows


def run(args):
    torch.set_num_threads(2)
    protocol = json.loads((args.run / 'protocol.json').read_text())
    for path, digest in protocol['source_sha256'].items():
        if file_sha256(ROOT / path) != digest:
            raise ValueError(f'Original pilot implementation differs at {path}')
    config_path = args.run / 'config.yaml'
    cfg = yaml.safe_load(config_path.read_text())['real']
    options = cfg['model_params']
    spec = ProjectionConfig(options['grid_height'], options['grid_width'],
                            options['FOV_UP'], options['FOV_DOWN'], projection_mode='lmnet')
    if (spec.height, spec.width, cfg['mos_model_params']['backbone_variant'],
            cfg['mos_data_params']['previous_offsets']) != (64, 512, 'legacy', [8]):
        raise ValueError('Expected the original Legacy C pilot geometry')
    # Four stride-2 legacy pooling stages, same raster for delta and the spatial head.
    feature_shape = (spec.height // 16, spec.width // 16)
    data = sequence_root(args.dataset_root)
    sequence = data / '08'
    scans = index_sequences(data, ['08'])['08']
    poses = load_poses(sequence, len(scans))
    archive_path = args.run / 'real_pilot.csv'
    with archive_path.open() as handle:
        archive = [r for r in csv.DictReader(handle) if
                   r['variant'] == 'C' and r['seed'] == '42' and r['step'] == '300' and r['clip'] in CLIPS]
    expected = {(clip, frame, mode) for clip in CLIPS for frame in range(int(clip[-6:]), int(clip[-6:]) + 12)
                for mode in MODES}
    if len(archive) != len(expected) or {(r['clip'], int(r['frame']), r['mode']) for r in archive} != expected:
        raise ValueError('Expected the original three conditions on all 36 C frames')
    args.output.mkdir(parents=True, exist_ok=False)
    frame_rows, instances = [], []
    selected_frames = {}
    for clip in CLIPS:
        full = {int(r['frame']): int(r['tp_moving']) + int(r['fn_moving']) for r in archive
                if r['clip'] == clip and r['mode'] == 'full'}
        midpoint = np.median(list(full.values()))
        representative = min(full, key=lambda frame: (abs(full[frame] - midpoint), frame))
        selected_frames[clip] = representative
        for frame in sorted(full):
            cases = {r['mode']: r for r in archive if r['clip'] == clip and int(r['frame']) == frame}
            found_frames, found_instances, visual = inspect_frame(sequence, scans, poses, cfg, spec, feature_shape, frame, cases)
            frame_rows.extend(found_frames)
            instances.extend(found_instances)
            if frame == representative:
                plot_frame(args.output, *visual)
        print(f'{clip}: 12 frames verified, representative {representative:06d}', flush=True)
    clips, summaries = aggregate(frame_rows, instances)
    for name, rows in (('clip_metriken.csv', clips), ('frame_messungen.csv', frame_rows),
                       ('instanz_pro_frame.csv', instances), ('instanz_aggregate.csv', summaries)):
        write_rows(args.output / name, rows)
    write_json(args.output / 'quellen.json', dict(
        pilot_job=json.loads((args.run / 'status.json').read_text())['job_id'],
        pilot_base_commit=protocol['commit'], verified_pilot_source_sha256=protocol['source_sha256'],
        pilot_csv_sha256=file_sha256(archive_path), pilot_config_sha256=file_sha256(config_path),
        checkpoint_sha256=None, selected_frames=selected_frames, feature_grid=feature_shape,
        point_basis_checks=len(frame_rows), prediction_source='archived point counters'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
