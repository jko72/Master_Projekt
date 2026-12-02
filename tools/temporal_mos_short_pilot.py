"""Fixed real-clip pilot for a candidate that passes the paired synthetic test."""

import copy

import numpy as np
import torch

from evaluate_mos_benchmark import (
    apply_temporal_ablation, index_sequences, load_poses, online_lmnet_pixel_target,
    sequence_root, temporal_input,
)
from helper.mos_benchmark_eval import add_counts, point_counts, point_metrics, read_point_gt, read_scan
from helper.mos_point_projection import ProjectionConfig, original_points_to_pixels
from temporal_mos_short_core import batches_for_groups, build_variant, train_updates, training, write_rows


# Inclusive start, exclusive end. The centers have movers in the archived
# real History-testbed manifest. Sequence 08 is isolated from training.
TRAIN_CLIPS = (('00', 1412, 1428), ('00', 1875, 1891), ('05', 532, 548), ('05', 2619, 2635))
VAL_CLIPS = (('08', 212, 224), ('08', 1637, 1649), ('08', 2004, 2016), ('08', 3237, 3249))
PILOT_BATCH = 4
PILOT_GRID = (64, 512)


def load_real(cfg, root, train_clips, val_clips, device):
    root = sequence_root(root)
    sequences = {seq for seq, _, _ in train_clips + val_clips}
    scans = index_sequences(root, sequences)
    poses = {seq: load_poses(root / seq, len(scans[seq])) for seq in sequences}
    options = cfg['model_params']
    projection = ProjectionConfig(options['grid_height'], options['grid_width'],
                                  options['FOV_UP'], options['FOV_DOWN'], projection_mode='lmnet')
    train_tensors = []
    evaluation = []
    for split, clips in (('train', train_clips), ('validation', val_clips)):
        for seq, start, end in clips:
            for frame in range(start, end):
                scan = scans[seq][frame]
                points = read_scan(scan)
                target = read_point_gt(root / seq / 'labels' / f'{scan.stem}.label', len(points))
                inputs, missing = temporal_input(scans[seq], frame, poses[seq], cfg, 'strict', True)
                if missing:
                    raise ValueError(f'No true History for {seq}/{scan.stem}')
                if split == 'train':
                    y = online_lmnet_pixel_target(points, target, cfg)
                    train_tensors.append((*[x[0] for x in inputs], torch.from_numpy(y)))
                else:
                    rows, cols, usable = original_points_to_pixels(points, projection)
                    scored = usable & (target >= 0)
                    evaluation.append(dict(clip=f'{seq}/{start:06d}', seq=seq, frame=frame,
                                           inputs=inputs, rows=rows[scored], cols=cols[scored],
                                           target=target[scored], usable_fraction=float(usable.mean())))
    train = tuple(torch.stack(values).to(device) for values in zip(*train_tensors))
    if not bool((train[-1] == 1).any()) or not any(np.any(frame['target'] == 1) for frame in evaluation):
        raise ValueError('The fixed real-clip splits must contain moving labels')
    return train, evaluation


def coverage(inputs):
    past, current = inputs[1][0]
    return (float(past.float().mean()), float((past & current).sum() / current.sum().clamp_min(1)))


@torch.no_grad()
def evaluate_real(model, frames, device, variant, seed, step):
    model.eval()
    rows = []
    for i, sample in enumerate(frames):
        inputs = sample['inputs']
        donors = [frame for frame in frames if frame['clip'] != sample['clip']]
        donor = donors[i % len(donors)]
        donor_x, donor_valid, _ = donor['inputs']
        x, valid, dt = inputs
        alternative = (torch.cat((donor_x[:, :1], x[:, -1:]), dim=1),
                       torch.cat((donor_valid[:, :1], valid[:, -1:]), dim=1), dt)
        conditions = {'full': inputs, 'mask_history': apply_temporal_ablation(inputs, 'mask_history'),
                      'alternate_history': alternative}
        target = sample['target']
        full = None
        for mode, case in conditions.items():
            logits = model(*(value.to(device) for value in case))
            prediction = logits[0].argmax(0).cpu().numpy()[sample['rows'], sample['cols']]
            if full is None:
                full = prediction
            counts = point_counts(prediction, target)
            past, overlap = coverage(case)
            row = dict(variant=variant, seed=seed, step=step, clip=sample['clip'], sequence=sample['seq'],
                       frame=sample['frame'], mode=mode, donor_frame=donor['frame'] - 8 if mode == 'alternate_history' else '',
                       history_occupancy=past, history_current_overlap=overlap,
                       unprojection_usable_fraction=sample['usable_fraction'], **counts, **point_metrics(counts))
            for label, name in ((0, 'static'), (1, 'moving')):
                group = target == label
                row[f'{name}_corrected_by_true_history'] = int(np.sum(group & (prediction != target) & (full == target)))
                row[f'{name}_new_errors_with_true_history'] = int(np.sum(group & (prediction == target) & (full != target)))
            rows.append(row)
    return rows


def summarize_pilot(rows, seed=99):
    summaries = []
    for variant in sorted({r['variant'] for r in rows}):
        blocks = {}
        selected = [r for r in rows if r['variant'] == variant]
        for row in selected:
            total = blocks.setdefault(row['mode'], {}).setdefault(row['clip'], {})
            keys = ('tp_moving', 'fp_moving', 'fn_moving', 'tn_static', 'n_gt_valid',
                    'moving_corrected_by_true_history', 'moving_new_errors_with_true_history',
                    'static_corrected_by_true_history', 'static_new_errors_with_true_history')
            add_counts(total, {key: row[key] for key in keys})

        def pool(mode, clips):
            total = {}
            for clip in clips:
                add_counts(total, blocks[mode][clip])
            return dict(total, **point_metrics(total))

        clips = sorted(blocks['full'])
        totals = {mode: pool(mode, clips) for mode in blocks}
        rng = np.random.default_rng(seed)
        bootstrap = []
        for sample in rng.choice(clips, size=(1000, len(clips)), replace=True):
            bootstrap.append(pool('full', sample)['point_moving_iou']
                             - pool('mask_history', sample)['point_moving_iou'])
        summaries.append(dict(variant=variant, clips=len(clips), frames=len(selected) // len(totals),
                              totals=totals, bootstrap_seed=seed,
                              full_minus_mask_iou=totals['full']['point_moving_iou'] - totals['mask_history']['point_moving_iou'],
                              full_minus_mask_conditional_95=np.quantile(bootstrap, [.025, .975]).tolist()))
    return summaries


def run_real_pilot(cfg, dataset_root, device, candidate, seed, updates, output, train_trace,
                   train_clips=TRAIN_CLIPS, val_clips=VAL_CLIPS):
    cfg = copy.deepcopy(cfg)
    cfg['model_params'].update(grid_height=PILOT_GRID[0], grid_width=PILOT_GRID[1])
    tensors, frames = load_real(cfg, dataset_root, train_clips, val_clips, device)
    plan = batches_for_groups(len(tensors[0]), PILOT_BATCH, updates, seed)
    initial_state = build_variant(cfg, 'A', seed).state_dict()
    rows = []
    for variant in dict.fromkeys(('A', candidate)):
        print(f'[real] {variant} seed={seed}, {updates} updates', flush=True)
        model = build_variant(cfg, variant, seed, initial_state).to(device)
        training.seed_all(seed + 10000, True)

        def measure(step, trace, info):
            train_trace.append(dict(task='real', variant=variant, seed=seed, step=step, **info))
            if step == updates:
                rows.extend(evaluate_real(model, frames, device, variant, seed, step))
            write_rows(output / 'train_trace.csv', train_trace)

        train_updates(model, cfg, device, plan, lambda ids: tuple(t[ids] for t in tensors), measure)
        write_rows(output / 'real_pilot.csv', rows)
    return summarize_pilot(rows), plan
