#!/usr/bin/env python3
"""Explore MF-MOS residuals and temporal MOS predictions on selected scans."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.ndimage import maximum_filter

from compare_temporal_delta_decoders import native_signature
from evaluate_mos_benchmark import (apply_temporal_ablation, index_sequences, load_adapter,
                                    load_poses, sequence_root, temporal_input)
from helper.history_testbed import file_sha256
from helper.mos_benchmark_eval import point_counts, read_scan
from helper.mos_input import normalization, normalize_feature_tensor, select_temporal_features
from helper.mos_label_helper import map_semantickitti_to_mos
from helper.mos_projection import lmnet_projection, project_features, project_targets
from helper.residual_helper import (compute_residual_image, project_range_for_residual,
                                    projection_ranges, transform_points)
from train_temporal_mos_e2e import seed_all


ROOT = Path(__file__).resolve().parents[1]
RANGE_SETTINGS = dict(min_range=2., max_range=50., normalize=True, invalid_value=0.)
CONDITIONS = ('full', 'mask_history')
CONFUSION = dict(tn=1, tp=2, fp=3, fn=4)
HYPOTHESES = ('H1', 'H2', 'H3', 'H4')
USER_REFERENCE = {
    1644: dict(gt_moving=6678, full_tp=6657, masked_tp=168, full_fp=2182),
    1963: dict(gt_moving=1411, full_tp=1021, masked_tp=133, full_fp=2255),
    2005: dict(gt_moving=2079, full_tp=2049, masked_tp=1948, full_fp=1372),
    2530: dict(gt_moving=0, full_fp=1601, masked_fp=0, c_full_fp=28),
    3246: dict(gt_moving=4832, full_tp=16, masked_tp=1504, full_fp=5),
}


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')


def ratio(numerator, denominator):
    return numerator/denominator if denominator else None


def load_models(cfg, device):
    archive_path = ROOT/cfg['reference_run']/'inventar.json'
    archive = json.loads(archive_path.read_text())['evaluated'] if archive_path.is_file() else {}
    models, manifest, native = {}, {}, None
    for arm, spec in cfg['models'].items():
        archived = archive.get(arm, {})
        location = spec.get('checkpoint') or archived.get('path')
        path = ROOT/location if location else None
        if path is None or not path.is_file():
            manifest[arm] = dict(available=False, optional=spec.get('optional', False), requested=spec,
                                 checkpoint=str(path) if path else None, reason='Checkpoint fehlt')
            print(f'[missing checkpoint] {arm}: {location}', flush=True)
            continue
        model, saved, payload = load_adapter(path, device)
        name, epoch = saved['mos_model_params']['name'], payload['epoch']
        digest = file_sha256(path)
        signature = native_signature(saved)
        if (name != spec['name'] or epoch != spec['epoch']
                or signature[:2] != (64, 2048) or signature[6] != [cfg['history_offset']]
                or saved['mos_data_params']['projection_mode'] != 'lmnet'
                or (arm != 'Alt' and getattr(model, 'central_stride', None) != 8)):
            raise ValueError(f'Unexpected checkpoint architecture, epoch or input protocol: {path}')
        if archived and path.resolve() == Path(archived['path']).resolve() and digest != archived['sha256']:
            raise ValueError(f'Checkpoint differs from archived evaluation: {path}')
        if native is None:
            native = signature
        if native != signature:
            raise ValueError(f'Expected the same native preprocessing for all models: {name}')
        models[arm] = (model.eval(), saved)
        manifest[arm] = dict(available=True, model=name, checkpoint=str(path.resolve()), epoch=epoch, sha256=digest,
                             strict_reload=True, eval_mode=not model.training, native_input=signature,
                             configuration=archived.get('config_path') if location == archived.get('path') else None,
                             model_parameters=saved['mos_model_params'], model_input_parameters=saved['model_params'],
                             data_parameters=saved['mos_data_params'])
        print(f'[strict-load] {arm} {name} epoch={epoch} sha256={digest}', flush=True)
    if not models:
        raise ValueError('No identified model is available for inference')
    return models, manifest


def scan_pair(scans, poses, frame, offset, labels, model_cfg):
    history_id = frame-offset
    current, history = (read_scan(scans[index]) for index in (frame, history_id))
    raw_labels = np.fromfile(labels/f'{frame:06d}.label', dtype='<u4')
    if len(raw_labels) != len(current):
        raise ValueError(f'Label/scan count mismatch: {frame}')
    semantic = (raw_labels & 0xFFFF).astype(np.uint16)
    target = map_semantickitti_to_mos(semantic)
    aligned = transform_points(history, np.linalg.solve(poses[frame], poses[history_id]))
    mp = model_cfg['model_params']
    grid = (int(mp['grid_height']), int(mp['grid_width']))
    theta = np.deg2rad([mp['FOV_DOWN'], mp['FOV_UP']])
    model_proj = []
    features, masks = [], []
    mode = model_cfg['mos_data_params']['input_mode']
    for scan in (aligned, current):
        feature, mask, proj = project_features(scan, *grid, theta, include_intensity=True)
        features.append(normalize_feature_tensor(select_temporal_features(feature, mode), mask[0],
                                                 normalization(model_cfg, mode)))
        masks.append(mask[0].bool())
        model_proj.append(proj)
    inputs, missing, now = temporal_input(scans, frame, poses, model_cfg, 'strict', True, return_projected_range=True)
    if (missing or int(scans[frame].stem) != frame or int(scans[history_id].stem) != history_id
            or not torch.equal(inputs[0][0], torch.stack(features))
            or not torch.equal(inputs[1][0], torch.stack(masks))
            or not np.array_equal(now, projection_ranges(model_proj[1]))):
        raise ValueError(f'Pair disagrees with production preprocessing: {frame}/{history_id}')
    past, present = model_proj
    visible = project_targets(target, present).astype(np.int8)
    points = np.flatnonzero(present.usable & (target >= 0))
    data = dict(current_range_m=now, history_range_m=projection_ranges(past),
                current_valid=present.occupied, history_valid=past.occupied,
                current_winner=present.indices, history_winner=past.indices, gt=visible,
                semantic=project_targets(semantic.astype(np.int32), present).astype(np.int16),
                instance=project_targets((raw_labels >> 16).astype(np.int32), present),
                point_ids=points.astype(np.int32), point_rows=present.rows[points].astype(np.int16),
                point_cols=present.cols[points].astype(np.int16), point_gt=target[points].astype(np.int8))
    return inputs, data, (current, history, poses[frame], poses[history_id])


def geometry(data, pair, model_cfg, offset):
    current, history, current_pose, past_pose = pair
    cfg = dict(model_cfg, residual_params=RANGE_SETTINGS)
    aligned = transform_points(history, np.linalg.inv(current_pose) @ past_pose)
    now, past = (project_range_for_residual(scan, cfg) for scan in (current, aligned))
    residual, valid = compute_residual_image(current, history, current_pose, past_pose, cfg, offset,
                                             return_valid=True, current_range=now)
    rv, hv = now > 0, past > 0
    difference = np.full(now.shape, np.nan, np.float32)
    difference[valid] = np.abs(now[valid]-past[valid])
    if not np.array_equal(valid, rv & hv) or not np.array_equal(residual[valid], difference[valid]/now[valid]):
        raise ValueError('MF-MOS residual and reconstructed validity do not match')
    if (residual[~valid] != 0).any():
        raise ValueError('Invalid residual pixels must contain the configured fill value')
    shape = now.shape
    mp = model_cfg['model_params']
    winners = [lmnet_projection(scan, *shape, mp['FOV_UP'], mp['FOV_DOWN'], min_range=2., max_range=50.,
                                check_intensity=False) for scan in (current, aligned)]
    if any(not np.array_equal(projection_ranges(proj), image) for proj, image in zip(winners, (now, past))):
        raise ValueError('Residual comparison pixels do not match the retained projection winners')
    same_current = winners[0].indices == data['current_winner']
    same_history = winners[1].indices == data['history_winner']
    # Keep raw occupancy separate from the range-filtered geometry used by MF-MOS.
    raw_pair = data['current_valid'] & data['history_valid']
    raw_difference = np.full(shape, np.nan, np.float32)
    raw_difference[raw_pair] = np.abs(data['current_range_m'][raw_pair]-data['history_range_m'][raw_pair])
    data.update(mfmos_residual=residual, residual_current_m=now, residual_history_m=past,
                residual_absolute_difference_m=difference, absolute_difference_m=raw_difference,
                residual_current_valid=rv, residual_history_valid=hv, residual_valid=valid,
                residual_validity=(rv.astype(np.uint8)+2*hv.astype(np.uint8)),
                model_validity=(data['current_valid'].astype(np.uint8)+2*data['history_valid'].astype(np.uint8)),
                residual_current_winner=winners[0].indices, residual_history_winner=winners[1].indices,
                residual_same_current_winner=same_current, residual_same_history_winner=same_history,
                residual_support=valid & same_current & data['current_valid'],
                point_relative_pose=np.linalg.solve(current_pose, past_pose),
                residual_relative_pose=np.linalg.inv(current_pose) @ past_pose)


def predict(model, inputs, device):
    logits = model(*(tensor.to(device) for tensor in inputs))
    if logits.shape != (1, 2, 64, 2048) or not torch.isfinite(logits).all():
        raise ValueError(f'Unexpected or non-finite MOS logits: {tuple(logits.shape)}')
    return logits[0].float().cpu().numpy(), logits.softmax(dim=1)[0, 1].float().cpu().numpy()


def confusion(gt, prediction, occupied):
    result = np.zeros(gt.shape, np.uint8)
    result[occupied & (gt < 0)] = 5
    for key, code in CONFUSION.items():
        label = int(key in ('tp', 'fn'))
        moving = key in ('tp', 'fp')
        result[occupied & (gt == label) & (prediction == moving)] = code
    return result


def transitions(gt, full, masked):
    result = np.zeros(gt.shape, np.uint8)
    result[(gt == 1) & full & ~masked] = 1  # FN -> TP
    result[(gt == 1) & ~full & masked] = 2  # TP -> FN
    result[(gt == 0) & ~full & masked] = 3  # FP -> TN
    result[(gt == 0) & full & ~masked] = 4  # TN -> FP
    return result


@torch.inference_mode()
def analyze_pair(scans, poses, frame, labels, cfg, models, device, compare_before):
    offset = cfg['history_offset']
    model_cfg = next(iter(models.values()))[1]
    inputs, data, pair = scan_pair(scans, poses, frame, offset, labels, model_cfg)
    before = {arm: predict(model, inputs, device)[0] for arm, (model, _) in models.items()} if compare_before else {}
    geometry(data, pair, model_cfg, offset)
    masked = apply_temporal_ablation(inputs, 'mask_history')
    if (torch.any(masked[0][:, :-1] != 0) or masked[1][:, :-1].any()
            or any(not torch.equal(a[:, -1], b[:, -1]) for a, b in zip(inputs, masked))
            or not torch.equal(inputs[2], masked[2])):
        raise ValueError('Unexpected History intervention')
    data.update(frame=np.int32(frame), history_frame=np.int32(frame-offset))
    validation = {}
    for arm, (model, _) in models.items():
        for condition, source in zip(CONDITIONS, (inputs, masked)):
            logits, probability = predict(model, source, device)
            prefix = f'{arm}_{condition}'
            prediction = logits.argmax(axis=0).astype(bool)
            margin = logits[1]-logits[0]
            np.testing.assert_array_equal(prediction, margin > 0)
            data.update({prefix+'_logits': logits, prefix+'_probability': probability,
                         prefix+'_prediction': prediction, prefix+'_margin': margin,
                         prefix+'_errors': confusion(data['gt'], prediction, data['current_valid'])})
        full, mask = f'{arm}_full', f'{arm}_mask_history'
        data[arm+'_delta_probability'] = data[full+'_probability']-data[mask+'_probability']
        data[arm+'_delta_margin'] = data[full+'_margin']-data[mask+'_margin']
        data[arm+'_transitions'] = transitions(data['gt'], data[full+'_prediction'], data[mask+'_prediction'])
        if arm in before:
            logits = data[full+'_logits']
            validation[arm] = dict(max_absolute_logit_difference=float(np.abs(logits-before[arm]).max()),
                                   changed_pixel_predictions=int((logits.argmax(0)!=before[arm].argmax(0)).sum()))
            if validation[arm]['changed_pixel_predictions'] or not np.array_equal(logits, before[arm]):
                np.testing.assert_allclose(logits, before[arm], rtol=2e-6, atol=2e-6)
    return data, validation


def describe_residual(frames, spec):
    low_q, high_q = float(spec['low']), float(spec['high'])
    if not 0 <= low_q < high_q <= 100:
        raise ValueError('Require 0 <= low residual percentile < high percentile <= 100')
    valid = np.concatenate([d['mfmos_residual'][d['residual_valid']] for d in frames.values()])
    if not len(valid):
        raise ValueError('The selected clips contain no jointly valid residuals')
    quantiles = (10, 25, 50, 75, 90, 95, 99)
    stats = dict(count=int(valid.size), minimum=float(valid.min()), maximum=float(valid.max()), mean=float(valid.mean()),
                 median=float(np.median(valid)), zero_fraction=float((valid == 0).mean()),
                 total_pixels=sum(d['residual_valid'].size for d in frames.values()),
                 positive_count=int((valid > 0).sum()))
    stats.update({f'p{q}': float(v) for q, v in zip(quantiles, np.percentile(valid, quantiles))})
    stats['invalid_fraction'] = 1-stats['count']/stats['total_pixels']
    stats['clipped'] = False
    low, high = map(float, np.percentile(valid, (low_q, high_q)))
    stats.update(low_percentile=low_q, high_percentile=high_q, raw_low_threshold=low, raw_high_threshold=high)
    positive = valid[valid > 0]
    degenerate = (low == 0 or low == high) and len(positive) > 0
    if degenerate:
        low, high = map(float, np.percentile(positive, (low_q, high_q)))
    if low >= high:
        # A constant distribution cannot support a distinct high stratum.
        high = None
    stats.update(low_threshold=low, high_threshold=high, quantiles_from='positive' if degenerate else 'all_valid',
                 distinct_zero_class=bool(degenerate), degenerate_original_quantiles=bool(degenerate or high is None))
    return stats


def strata(data, stats):
    value = data['mfmos_residual']
    supported = data['residual_support']
    low = supported & (value <= stats['low_threshold'])
    high = supported & (value >= stats['high_threshold']) if stats['high_threshold'] is not None else np.zeros_like(low)
    return low, high


def hypotheses(gt, full, masked, low, high):
    moving, static = gt == 1, gt == 0
    candidates = (moving & low, static & high, moving & high, static & low)
    matches = (candidates[0] & full & ~masked, candidates[1] & ~full,
               candidates[2] & ~full, candidates[3] & full & ~masked)
    return candidates, matches


def plane_metrics(gt, full, masked, delta):
    now, absent = point_counts(full.ravel(), gt.ravel()), point_counts(masked.ravel(), gt.ravel())
    tp, fp, fn = (now[k] for k in ('tp_moving', 'fp_moving', 'fn_moving'))
    return dict(**now, gt_moving=tp+fn, moving_iou=ratio(tp, tp+fp+fn),
                moving_precision=ratio(tp, tp+fp), moving_recall=ratio(tp, tp+fn),
                masked_tp=absent['tp_moving'], masked_fp=absent['fp_moving'],
                masked_fn=absent['fn_moving'], masked_tn=absent['tn_static'],
                fn_to_tp=int((delta == 1).sum()), tp_to_fn=int((delta == 2).sum()),
                fp_to_tn=int((delta == 3).sum()), tn_to_fp=int((delta == 4).sum()),
                improved=int(np.isin(delta, (1, 3)).sum()), worsened=int(np.isin(delta, (2, 4)).sum()))


def frame_statistics(data, arms, thresholds):
    frame, history = (int(data[k]) for k in ('frame', 'history_frame'))
    valid, support, occ, h_occ = (data[k] for k in ('residual_valid', 'residual_support', 'current_valid', 'history_valid'))
    low, high = strata(data, thresholds)
    y, x, ids = (data[k] for k in ('point_rows', 'point_cols', 'point_ids'))
    at = (y, x)
    own = support[at] & (data['current_winner'][at] == ids)
    value = data['mfmos_residual']
    moving = data['gt'] == 1
    ring = maximum_filter(moving, size=5, mode=('constant', 'wrap')) & ~moving
    distances = data['current_range_m']
    horizontal = (occ & np.roll(occ, 1, axis=1)
                  & (np.abs(distances-np.roll(distances, 1, axis=1)) >= 2.))
    depth_edge = horizontal | np.roll(horizontal, -1, axis=1)
    vertical = occ[1:] & occ[:-1] & (np.abs(distances[1:]-distances[:-1]) >= 2.)
    depth_edge[1:] |= vertical
    depth_edge[:-1] |= vertical
    data.update(moving_outer_ring=ring, depth_edge=depth_edge, residual_low=low, residual_high=high)
    meta = dict(frame=frame, history_frame=history, valid_current_points=len(ids),
                valid_current_pixels=int(occ.sum()), valid_history_pixels=int(h_occ.sum()),
                common_valid_residual_pixels=int(valid.sum()), comparable_current_winner_pixels=int(support.sum()),
                pixel_fraction_current_without_history=ratio(int((occ & ~h_occ).sum()), int(occ.sum())),
                pixel_fraction_current_without_residual_history=ratio(
                    int((occ & ~data['residual_history_valid']).sum()), int(occ.sum())),
                residual_current_winner_changed=int((valid & ~data['residual_same_current_winner']).sum()),
                residual_history_winner_changed=int((valid & ~data['residual_same_history_winner']).sum()))
    metrics, detail, hyp_rows = [], [], []
    for arm in arms:
        full, masked = (data[f'{arm}_{condition}_prediction'] for condition in CONDITIONS)
        _, m = hypotheses(data['gt'], full, masked, low, high)
        canvas = np.where(occ, np.where(data['gt'] < 0, 7, np.where(support, 6, 5)), 0).astype(np.uint8)
        for i, mask in enumerate(m, 1):
            canvas[mask] = i
        data[arm+'_hypotheses'] = canvas
        pixel_plane = (data['gt'], full, masked, support, low, high, value, data[arm+'_transitions'])
        # Original point labels may differ from the visible winner in a collision.
        point_plane = (data['point_gt'], full[at], masked[at], own, low[at] & own, high[at] & own,
                       value[at], transitions(data['point_gt'], full[at], masked[at]))
        for level, plane in (('visible_pixel', pixel_plane), ('original_point', point_plane)):
            gt, normal, mask, valid_res, lo, hi, strengths, delta = plane
            row = dict(meta, model=arm, basis=level, **plane_metrics(gt, normal, mask, delta))
            groups, matched = hypotheses(gt, normal, mask, lo, hi)
            for name, group, keep in zip(HYPOTHESES, groups, matched):
                entry = dict(frame=frame, history_frame=history, model=arm, basis=level, hypothesis=name,
                             count=int(keep.sum()), denominator=int(group.sum()),
                             denominator_definition='gültiger Residualvergleich im passenden GT- und Residualstratum',
                             share=ratio(int(keep.sum()), int(group.sum())))
                if name == 'H2':
                    entry.update(history_fp_to_tn=int((keep & mask).sum()), static_in_both=int((keep & ~mask).sum()),
                                 static_high_residual_but_full_moving=int((group & normal).sum()))
                hyp_rows.append(entry)
                row[name.lower()+'_count'] = entry['count']
                row[name.lower()+'_share'] = entry['share']
            row.update(
                moving_low_missed_with_history=int((groups[0] & ~normal).sum()),
                moving_high_detected_with_history=int((groups[2] & normal).sum()),
                static_high_induced_fp=int((groups[1] & normal & ~mask).sum()))
            fp = (gt == 0) & normal
            induced = fp & ~mask
            row.update(fp_residual_low=int((fp & lo).sum()), fp_residual_high=int((fp & hi).sum()),
                       fp_residual_middle=int((fp & valid_res & ~lo & ~hi).sum()),
                       fp_residual_unavailable=int((fp & ~valid_res).sum()),
                       induced_fp_residual_high=int((induced & hi).sum()),
                       induced_fp_residual_unavailable=int((induced & ~valid_res).sum()))
            actual_history = h_occ if level == 'visible_pixel' else h_occ[at]
            row['fp_without_raw_history_pixel'] = int((fp & ~actual_history).sum())
            region_ring = ring if level == 'visible_pixel' else ring[at]
            region_edge = depth_edge if level == 'visible_pixel' else depth_edge[at]
            row['fp_in_moving_outer_ring'] = int((fp & region_ring).sum())
            row['fp_on_depth_edges'] = int((fp & region_edge).sum())
            row['static_in_moving_outer_ring'] = int(((gt == 0) & region_ring).sum())
            row['static_on_depth_edges'] = int(((gt == 0) & region_edge).sum())
            error = confusion(gt, normal, np.ones(gt.shape, bool))
            for group, code in CONFUSION.items():
                region = (error == code) & valid_res
                vals = strengths[region]
                row[group+'_valid_residual_count'] = int(len(vals))
                row[group+'_residual_mean'] = float(vals.mean()) if len(vals) else None
                row[group+'_residual_median'] = float(np.median(vals)) if len(vals) else None
                detail.append(dict(frame=frame, history_frame=history, model=arm, basis=level, group=group.upper(),
                                   valid_residual_count=len(vals), total_group_count=int((error == code).sum()),
                                   mean=row[group+'_residual_mean'], median=row[group+'_residual_median']))
            metrics.append(row)
    return metrics, detail, hyp_rows


def validate_reproduction(metrics, archive, centers, manifest):
    keys = ('tp_moving', 'fp_moving', 'fn_moving', 'tn_static')
    epochs = {arm: info['epoch'] for arm, info in manifest.items() if info['available']}
    lookup = {(r['arm'], int(r['frame']), r['mode']): r for r in archive
              if r['arm'] in epochs and int(r['checkpoint_epoch']) == epochs[r['arm']] and r['mode'] in CONDITIONS}
    checks = []
    for row in metrics:
        if row['basis'] != 'original_point':
            continue
        for mode, fields in zip(CONDITIONS, (keys, ('masked_tp', 'masked_fp', 'masked_fn', 'masked_tn'))):
            reference = lookup.get((row['model'], row['frame'], mode))
            if reference is None:
                continue
            for a, b in zip(fields, keys):
                checks.append(dict(frame=row['frame'], model=row['model'], mode=mode, metric=b,
                                   expected=int(reference[b]), actual=row[a], reference='archived_csv',
                                   difference=row[a]-int(reference[b])))
    actual = {(r['frame'], r['model']): r for r in metrics if r['basis'] == 'original_point'}
    fields = dict(gt_moving=('A', 'gt_moving'), full_tp=('A', 'tp_moving'), full_fp=('A', 'fp_moving'),
                  masked_tp=('A', 'masked_tp'), masked_fp=('A', 'masked_fp'), c_full_fp=('C', 'fp_moving'))
    for frame in centers:
        for key, expected in USER_REFERENCE.get(frame, {}).items():
            arm, field = fields[key]
            if (frame, arm) in actual:
                n = actual[frame, arm][field]
                checks.append(dict(frame=frame, model=arm, mode='mask_history' if key.startswith('masked') else 'full',
                                   metric=field, expected=expected, actual=n, reference='user',
                                   difference=n-expected))
    return checks


RESIDUAL_PROTOCOL = """# Definition des MF-MOS-Residuals

Verwendet wird der NumPy-Pfad des bestehenden Cache-Generators,
\`helper.residual_helper.compute_residual_image\` und \`project_range_for_residual\`.
Das dimensionslose Signal lautet $R=|r_t-r_{t-8\u2192t}|/\max(r_t,10^{-6})$.
Die Eingänge sind metrische Ranges. Das Residual ist nichtnegativ und wird
numerisch nicht geclippt. Der Maximalwert der Farbskala stellt nur die Anzeige ein.

Die History wird vor Projektion und Range-Filterung in LiDAR-Koordinaten des
Current transformiert. Die Residualfunktion benutzt die Inverse der Current-Pose
mal History-Pose. Die Modellpipeline löst das äquivalente lineare Gleichungssystem.
Beide nutzen LMNet mit 64×2048 und einem vertikalen Sichtfeld von −25° bis +3°.
In einem mehrfach belegten Pixel gewinnt jeweils der nächste zulässige Punkt.

MF-MOS filtert strikt auf 2 < Range < 50 m **vor** der Pixelbelegung und lässt die
Intensität unberücksichtigt. Das Modell nutzt die volle positive Range und prüft
die Intensität auf Endlichkeit. Seine normalisierten XYZRI-Features und Masken
wurden für beide Eingabescans gegen den Benchmark-Einstieg geprüft.
Ungefilterte und gefilterte Rangebilder, Gewinner-IDs und gültige Pixel bleiben
separat erhalten. Die absolute metrische Differenz wird nur für beidseitig
belegte Pixel berechnet. Es gibt je eine ungefilterte und eine MF-MOS-gefilterte
Variante dieser Diagnose.

Die Gültigkeitscodes markieren 0 beidseitig leer, 1 nur Current, 2 nur History
und 3 beidseitig belegt. MF-MOS speichert ungültige Werte als null und führt
eine separate boolesche Maske. Nullwerte werden nur bei gültigem Residual
als geringe Veränderung gezählt. H1 bis H4 erfordern denselben Current-Gewinner
im Modell und im Residual. Auf Originalpunkten wird das Residual nur dem
tatsächlichen Current-Gewinner zugeschrieben. Andere Originalpunkte zählen
bei den MOS-Punktmetriken regulär und bleiben für Residualstatistiken ohne
passenden Rangevergleich.

Für Vorhersagen wird das Argmax der zwei Logits verwendet. Die Moving-
Wahrscheinlichkeit ist die Moving-Spalte nach einmaliger Softmax. Die
History-Maske aus dem Benchmark setzt nur frühere normalisierte Features auf
null und deren Belegung auf False. Current, Zeitoffset und geometrisches
Residual bleiben gleich. Positive Differenzen sind korrekt minus maskiert.
""".replace('\\`', '`')


def temporal_fp_consistency(clips, frames, arms):
    results = []
    for center, ids in clips.items():
        for arm in arms:
            for first, second in zip(ids, ids[1:]):
                a, b = [frames[i][arm+'_full_errors'] == CONFUSION['fp'] for i in (first, second)]
                intersection = int((a & b).sum())
                union = int((a | b).sum())
                results.append(dict(center=center, model=arm, first_frame=first, second_frame=second,
                                    fp_pixels_first=int(a.sum()), fp_pixels_second=int(b.sum()),
                                    shared_fp_pixels=intersection, union_fp_pixels=union,
                                    fixed_grid_fp_iou=ratio(intersection, union)))
    return results


def execute(cfg, output, validate_only):
    sequence, offset = str(cfg['sequence']).zfill(2), int(cfg['history_offset'])
    centers = sorted(set(map(int, cfg['reference_frames'])))
    neighbors = int(cfg['neighbors'])
    if offset < 1 or neighbors < 0 or not centers:
        raise ValueError('Require a positive History offset and at least one reference frame')
    clips = {i: [i] if validate_only else list(range(i-neighbors, i+neighbors+1)) for i in centers}
    ids = sorted({i for group in clips.values() for i in group})
    root = sequence_root(ROOT/cfg['dataset_path'])
    scans = index_sequences(root, [sequence])[sequence]
    directory = root/sequence
    if min(ids) < offset or max(ids) >= len(scans):
        raise ValueError('At least one selected Current/History frame is unavailable')
    poses = load_poses(directory, len(scans))
    device = torch.device(cfg['device'])
    seed_all(42, False)
    models, manifest = load_models(cfg, device)
    output.mkdir(parents=True, exist_ok=False)
    (output/'config.yaml').write_text(yaml.safe_dump(dict(cfg, output_dir=str(output), validate_only=validate_only),
                                                    sort_keys=False, allow_unicode=True))
    (output/'residual_definition.md').write_text(RESIDUAL_PROTOCOL)
    write_json(output/'checkpoint_manifest.json', manifest)
    write_json(output/'scan_manifest.json', dict(sequence=sequence, history_offset=offset, clips=clips,
               poses_sha256=file_sha256(directory/'poses.txt'), calibration_sha256=file_sha256(directory/'calib.txt'),
               pairs=[dict(current=i, history=i-offset, current_path=str(scans[i]), history_path=str(scans[i-offset]))
                      for i in ids]))
    frames, baseline = {}, {}
    for i in ids:
        data, validation = analyze_pair(scans, poses, i, directory/'labels', cfg, models, device, i in centers)
        frames[i] = data
        if validation:
            baseline[i] = validation
        print(f'[frame] {sequence}/{i:06d} history={i-offset:06d}', flush=True)
    thresholds = describe_residual(frames, cfg['residual_quantiles'])
    write_json(output/'residual_thresholds.json', thresholds)
    metrics, detail, hyp_rows = [], [], []
    for data in frames.values():
        a, b, c = frame_statistics(data, models, thresholds)
        metrics.extend(a)
        detail.extend(b)
        hyp_rows.extend(c)
    save_csv(output/'frame_metrics.csv', metrics)
    save_csv(output/'residual_statistics.csv', [dict(scope='pooled_mfmos_pixels', **thresholds),
                                               *(dict(scope='confusion_group', **r) for r in detail)])
    save_csv(output/'hypothesis_counts.csv', hyp_rows)
    archive_path = ROOT/cfg['reference_run']/'frame_metriken.csv'
    archive = read_csv(archive_path) if archive_path.is_file() and sequence == '08' and offset == 8 else []
    checks = validate_reproduction(metrics, archive, centers if sequence == '08' and offset == 8 else [], manifest)
    save_csv(output/'reference_validation.csv', checks)
    deviations = [r for r in checks if r['difference']]
    relevant = [r for r in deviations if abs(r['difference']) > max(5, .001*abs(r['expected']))]
    write_json(output/'validation.json', dict(
        tested_frames=ids, before_after_geometry_logits=baseline, reference_checks=len(checks),
        discrepancies=deviations, discrepancies_over_tolerance=relevant,
        equal_reference_counts=len(checks)-len(deviations), relative_pose_max_difference=max(
            float(np.abs(d['point_relative_pose']-d['residual_relative_pose']).max()) for d in frames.values())))
    from residual_temporal_mos_report import validation_report
    validation_report(output, cfg)
    if relevant:
        raise ValueError(f'{len(relevant)} relevant reference deviations. Inspect reference_validation.csv before rendering.')
    print(f'[validated] {len(checks)-len(deviations)}/{len(checks)} archived and supplied counts exact', flush=True)
    if validate_only:
        return

    save_csv(output/'temporal_fp_consistency.csv', temporal_fp_consistency(clips, frames, models))
    from residual_temporal_mos_visuals import clip_bounds, render_all, select_rois
    primary = 'A' if 'A' in models else next(iter(models))
    roi_rows = []
    for center in centers:
        rois = select_rois(frames[center], cfg['visualization'], primary)
        data = frames[center]
        data['roi_bounds'] = np.asarray([r['bounds'] for r in rois], dtype=np.int16).reshape(-1, 4)
        data['roi_reasons'] = np.asarray([r['reason'] for r in rois], dtype=str)
        data['roi_instances'] = np.asarray([r['instance'] for r in rois], dtype=np.int32)
        bounds = clip_bounds({i: frames[i] for i in clips[center]}, rois, center, primary)
        if bounds is not None:
            data['clip_bounds'] = np.asarray(bounds, dtype=np.int16)
        for i, roi in enumerate(rois, 1):
            y0, y1, x0, width = roi['bounds']
            roi_rows.append(dict(frame=center, roi=i, reason=roi['reason'], instance=roi['instance'],
                                 source_pixels=roi['source_pixels'], row_start=y0, row_end=y1,
                                 column_start=x0, width=width, wraps=x0+width > data['gt'].shape[1]))
    save_csv(output/'rois.csv', roi_rows)
    for frame, data in frames.items():
        target = output/f'frame_{frame:06d}'
        target.mkdir()
        np.savez_compressed(target/'data.npz', **data)
    print(f'[render] {len(frames)} full frames and {len(centers)} clip overviews', flush=True)
    render_all(output, sequence, frames, clips, cfg['visualization'])
    from residual_temporal_mos_report import analysis_report
    analysis_report(output, cfg, frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'src/configs/analysis_residual_temporal_mos_seq08.yaml')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--validate-only', action='store_true', help='Check only the reference centers without rendering.')
    mode.add_argument('--render-from', type=Path, help='Recreate figures from a completed run’s NPZ files.')
    args = parser.parse_args()
    cfg = yaml.safe_load(((args.render_from/'config.yaml') if args.render_from else args.config).read_text())
    if args.device:
        cfg['device'] = args.device
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    suffix = '_validation' if args.validate_only else '_render' if args.render_from else ''
    output = (args.output or ROOT/cfg['output_root']/f"seq{str(cfg['sequence']).zfill(2)}_{stamp}{suffix}").resolve()
    print(f'[output] {output}', flush=True)
    if args.render_from:
        from residual_temporal_mos_visuals import render_all
        scan_manifest = json.loads((args.render_from/'scan_manifest.json').read_text())
        clips = {int(k): v for k, v in scan_manifest['clips'].items()}
        frames = {}
        for i in sorted({i for ids in clips.values() for i in ids}):
            with np.load(args.render_from/f'frame_{i:06d}/data.npz', allow_pickle=False) as data:
                frames[i] = {k: data[k] for k in data.files}
        output.mkdir(parents=True, exist_ok=False)
        render_all(output, scan_manifest['sequence'], frames, clips, cfg['visualization'])
    else:
        torch.set_num_threads(2)
        execute(cfg, output, args.validate_only)


if __name__ == '__main__':
    main()
