#!/usr/bin/env python3
"""Compare archived MOS checkpoints on the frozen Sequence 08 inputs."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
import yaml
from scipy.ndimage import maximum_filter

from temporal_delta_history import (ROOT, MODES, COUNTS, ExactAPSpool, SequenceInputs, coverage, file_sha256,
                                    load_adapter, paired, point_metrics, prefetch, read_csv, read_json,
                                    weighted_counts, write_json, write_rows)
from helper.mos_benchmark_eval import read_point_gt, read_scan
from helper.mos_input import normalization
from helper.mos_projection import lmnet_projection
from mos_models.salsanext_temporal_delta import CURRENT_SKIPS, MODEL_NAME, TEMPORAL_SKIP
from train_temporal_mos_e2e import seed_all


A_RUN = ROOT / ('experiments/temporal_delta_fulltrain/run_50ep_20261206T103042Z/training/'
                'temporal_delta_off8_64x2048_20261206_103048')
ALT_RUN = ROOT / ('HPC_logs_reference/mos/mos_semanticKitti_temporal_e2e_lmnet_v1_p2_2gpu_online/job-5779/'
                  'MOS_temporal_e2e_off8_fullres_lmnet_v1_p2_2gpu_online_100ep_20261029_132421')
REGIONS = ('ring', 'background', 'no_moving_gt', 'moving_pixel_collision')
ANCHOR = (32538, 20113, 28994)


def epoch_row(run, epoch=50):
    row = next(r for r in read_csv(run/'csv/epochs.csv') if int(r['epoch']) == epoch)
    return {k: float(row[k]) for k in ('val_moving_iou', 'train_samples', 'val_samples', 'train_optimizer_updates')}


def archive():
    paths = sorted((ALT_RUN/'checkpoints').glob('*.pt'))
    entries = []
    for path in paths:
        payload = torch.load(path, map_location='cpu', weights_only=False)
        cfg = payload.get('config') or payload['cfg']
        entries.append(dict(path=str(path), epoch=payload['epoch'], sha256=file_sha256(path),
                            model_name=cfg['mos_model_params']['name']))
    cfg = yaml.safe_load((ALT_RUN/'config.yaml').read_text())
    return dict(run=str(ALT_RUN), config_path=str(ALT_RUN/'config.yaml'), model=cfg['mos_model_params'],
                data=cfg['mos_data_params'], input=cfg['model_params'], epoch50_log=epoch_row(ALT_RUN),
                checkpoints=entries)


def metric_rows(path):
    def decode(key, value):
        if key in ('arm', 'model', 'mode', 'against', 'comparison', 'block'):
            return value
        if value in ('True', 'False'):
            return value == 'True'
        return int(value) if value.lstrip('+-').isdigit() else float(value)

    return [{k: decode(k, v) for k, v in row.items() if v != ''} for row in read_csv(path)]


def load_reference(path, fixed, fixed_sha, alt_epoch, alt_checkpoint):
    inv = read_json(path/'inventar.json')
    expected = {'A': (50, A_RUN/'checkpoints/epoch_050.pt'), 'Alt': (alt_epoch, alt_checkpoint)}
    if (read_json(path/'status.json')['state'] != 'COMPLETED'
            or inv['frame_manifest_sha256'] != fixed_sha
            or read_json(path/'frame_donor_manifest.json') != fixed
            or inv['evaluated'].keys() != expected.keys()):
        raise ValueError('The completed Alt/A reference must use exactly this frozen point protocol')
    for arm, (epoch, checkpoint) in expected.items():
        entry = inv['evaluated'][arm]
        if (checkpoint is None or entry['epoch'] != epoch or Path(entry['path']).resolve() != checkpoint.resolve()
                or entry['sha256'] != file_sha256(checkpoint)):
            raise ValueError(f'The archived comparison used a different checkpoint for {arm}')
    frames = metric_rows(path/'frame_metriken.csv')
    frame_ids = {row['current_frame'] for row in fixed['rows']}
    if (len(frames) != len(frame_ids)*len(MODES)*len(expected)
            or {(r['arm'], r['mode'], r['frame']) for r in frames} !=
            {(arm, mode, frame) for arm in expected for mode in MODES for frame in frame_ids}):
        raise ValueError('The Alt/A reference is missing frame measurements')
    totals = metric_rows(path/'gesamtmetriken.csv')
    blocks = metric_rows(path/'block_metriken.csv')
    exclusive = metric_rows(path/'paarfehler_frame.csv')
    return inv['evaluated'], frames, totals, blocks, exclusive


def ring_basis(reader, frame, positive, negative):
    points = read_scan(reader.scans[frame])
    target = read_point_gt(reader.sequence/'labels'/f'{frame:06d}.label', len(points))
    spec = reader.spec
    proj = lmnet_projection(points, spec.height, spec.width, spec.fov_up, spec.fov_down)
    visible = np.full(proj.indices.shape, -1, dtype=np.int8)
    visible[proj.occupied] = target[proj.indices[proj.occupied]]
    moving = visible == 1
    ring = maximum_filter(moving, size=5, mode=('constant', 'wrap')) & ~moving
    if positive.sum() != (proj.usable & (target == 1)).sum() or negative.sum() != (proj.usable & (target == 0)).sum():
        raise ValueError(f'Projection/target basis mismatch at {frame}')
    regions = np.full(moving.shape, 2 if not positive.any() else 1, dtype=np.int8)
    regions[ring] = 0
    regions[moving] = 3
    return regions.ravel(), visible


def regions_for_prediction(prediction, negative, regions):
    valid = np.bincount(regions, weights=negative, minlength=len(REGIONS)).astype(np.int64)
    fp = np.bincount(regions[prediction], weights=negative[prediction], minlength=len(REGIONS)).astype(np.int64)
    return {k: v for name, n, f in zip(REGIONS, valid, fp)
            for k, v in ((f'{name}_static', int(n)), (f'{name}_fp', int(f)),
                         (f'{name}_fp_rate', float(f/n) if n else None))}


def disagreement(pred_a, pred_b, positive, negative, regions):
    masks = (pred_a & ~pred_b, pred_b & ~pred_a, pred_a & pred_b)
    stats = {}
    for name, mask in zip(('first_only', 'second_only', 'both'), masks):
        stats[f'{name}_tp'] = int(positive[mask].sum())
        stats[f'{name}_fp'] = int(negative[mask].sum())
        for area, num in zip(REGIONS, np.bincount(regions[mask], weights=negative[mask], minlength=len(REGIONS))):
            stats[f'{area}_{name}_fp'] = int(num)
    return stats


def aggregate(rows, keys):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in keys)].append(row)
    fields = [k for k, v in rows[0].items()
              if type(v) is int and k not in keys and k not in ('frame', 'donor', 'checkpoint_epoch')]
    result = []
    for tag, parts in buckets.items():
        row = dict(zip(keys, tag), frames=len(parts))
        row.update({k: sum(p.get(k, 0) for p in parts) for k in fields})
        if all(k in row for k in COUNTS):
            row.update(point_metrics(row))
            row['has_moving_gt'] = row['tp_moving'] + row['fn_moving'] > 0
        for area in REGIONS:
            if (n := row.get(area+'_static')) is not None:
                row[area+'_fp_rate'] = row[area+'_fp']/n if n else None
        result.append(row)
    return result


def native_signature(cfg):
    mp = cfg['model_params']
    dp = cfg['mos_data_params']
    return (mp['grid_height'], mp['grid_width'], mp.get('FOV_UP', 3), mp.get('FOV_DOWN', -25),
            dp.get('input_mode'), dp.get('projection_mode'), dp.get('previous_offsets'),
            dp.get('scan_rate_hz', 10), dp.get('alignment_version', 'lmnet_v1'),
            normalization(cfg, dp['input_mode']))


def validate_training_protocol(cfg, reference):
    for key in ('model_params', 'mos_data_params', 'mos_augmentation', 'mos_auxiliary'):
        if cfg[key] != reference[key]:
            raise ValueError(f'Training configuration differs from A: {key}')
    train = cfg['mos_train_params']
    allowed = {'batch_size', 'gradient_accumulation'}
    if {k for k, v in reference['mos_train_params'].items() if train.get(k) != v} - allowed:
        raise ValueError('Optimizer, scheduler or training settings differ from A')
    if train['batch_size']*train['gradient_accumulation'] != 2:
        raise ValueError('Expected effective optimizer batch size 2')


def forward(model, inputs, mode, correct):
    if mode != 'donor_at_skip_only':
        return model(*inputs)
    delta = []
    with capture_delta(model, delta):
        model(*correct)
        logits = model(*correct, skip_history=(inputs[0][:, :-1], inputs[1][:, :-1]))
    if len(delta) != 2 or not torch.equal(*delta):
        raise ValueError('The central delta changed during the skip-only intervention')
    return logits


@contextmanager
def capture_delta(model, values):
    hook = model.temporal.register_forward_hook(lambda _m, _a, value: values.append(value))
    try:
        yield
    finally:
        hook.remove()


def evaluate_condition(output, arm, name, model, mode, reader, source, device):
    records, packed = [], {}
    with tempfile.TemporaryDirectory(prefix='delta_decoder_ap_', dir=output) as temp:
        spool = ExactAPSpool(Path(temp)/'ranking')
        try:
            for i, (row, (cases, pos, neg, _)) in enumerate(prefetch(reader, source), 1):
                frame = row['current_frame']
                actual = mode if mode in MODES else 'alternate_history'
                inputs = tuple(t.to(device) for t in cases[actual])
                correct = tuple(t.to(device) for t in cases['full']) if mode == 'donor_at_skip_only' else None
                logits = forward(model, inputs, mode, correct)
                if logits.shape != (1, 2, reader.spec.height, reader.spec.width):
                    raise ValueError(f'Wrong final output shape for {arm} {mode}')
                logits = logits[0].float().cpu().numpy().reshape(2, -1)
                if not np.isfinite(logits).all():
                    raise FloatingPointError(f'Non-finite {arm} {mode} logit at {frame}')
                prediction = logits[1] > logits[0]
                spool.append('other', logits[1]-logits[0], pos, neg)
                counts = weighted_counts(prediction, pos, neg)
                history, overlap = coverage(cases[actual])
                record = dict(arm=arm, model=name, mode=mode, frame=frame, block=row['block'],
                              donor=row['donor_history_frame'], history_occupancy=history, history_overlap=overlap,
                              **counts, **point_metrics(counts))
                if mode in ('full', 'donor_at_skip_only'):
                    regions, _ = ring_basis(reader, frame, pos, neg)
                    record.update(regions_for_prediction(prediction, neg, regions))
                if mode == 'full':
                    packed[frame] = np.packbits(prediction)
                if mode == 'donor_at_skip_only':
                    record['central_delta_identical'] = True
                records.append(record)
                if i % 200 == 0 or i == len(source):
                    print(f'[sequence 08] {name} {mode} {i}/{len(source)}', flush=True)
            ap = spool.finish()['all']
        finally:
            spool.close()
    return records, packed, ap


def compare_errors(reader, source, correct_predictions):
    comparisons = [('A', 'Alt'), ('B', 'A'), ('C', 'B')]
    pairs = [(a, b) for a, b in comparisons if a in correct_predictions and b in correct_predictions]
    if {'A', 'Alt'} <= correct_predictions.keys():
        primary, reference = 'A', 'Alt'
    elif {'B', 'C'} <= correct_predictions.keys():
        primary, reference = 'C', 'B'
    else:
        primary, reference = next(iter(correct_predictions)), None
    examples, exclusive = {}, []
    for row, (_, pos, neg, _) in prefetch(reader, source):
        frame = row['current_frame']
        regions, visible = ring_basis(reader, frame, pos, neg)
        predictions = {arm: np.unpackbits(packed[frame], count=pos.size).astype(bool)
                       for arm, packed in correct_predictions.items()}
        for a, b in pairs:
            exclusive.append(dict(comparison=f'{a} vs {b}', frame=frame, block=row['block'],
                                  **disagreement(predictions[a], predictions[b], pos, neg, regions)))
        a = predictions[primary]
        if reference:
            old = predictions[reference]
            a_iou, old_iou = (point_metrics(weighted_counts(p, pos, neg))['point_moving_iou'] for p in (a, old))
            ranks = {f'{primary}_more_FP': int(neg[a].sum())-int(neg[old].sum()) if a_iou < old_iou else 0,
                     f'{primary}_extra_TP': int(pos[a & ~old].sum())}
        else:
            ranks = {f'{primary}_ring_FP': int(neg[a & (regions == 0)].sum()), f'{primary}_TP': int(pos[a].sum())}
        for label, score in ranks.items():
            if score > examples.get(label, (0,))[0]:
                examples[label] = (score, frame, visible, pos, neg, predictions)
    return examples, exclusive


def decoder_differences(rows, group=None):
    buckets = defaultdict(dict)
    for row in rows:
        buckets[row[group] if group else None][row['arm'], row['mode']] = row
    output = []
    for key, metrics in buckets.items():
        for arm, ref, mode in (('B', 'A', 'full'), ('C', 'B', 'full'), ('C', 'A', 'full'),
                               ('C', 'C', 'donor_at_skip_only')):
            if (arm, 'full') not in metrics or (ref, mode) not in metrics:
                continue
            a, b = metrics[arm, 'full'], metrics[ref, mode]
            row = dict(comparison=f'{arm} vs {ref}' if arm != ref else 'C korrekt vs C Skip-Donor')
            if group:
                row[group] = key
            for name in ('iou', 'precision', 'recall'):
                field = f'point_moving_{name}'
                row[name+'_pp'] = 100*(a[field]-b[field])
            if a.get('average_precision') is not None and b.get('average_precision') is not None:
                row['ap_pp'] = 100*(a['average_precision']-b['average_precision'])
            for field in ('tp_moving', 'fp_moving', 'fn_moving', *(r+'_fp' for r in REGIONS)):
                row['delta_'+field] = a[field]-b[field]
            row['has_moving_gt'] = a['tp_moving']+a['fn_moving'] > 0
            output.append(row)
    return output


def plot_examples(output, examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    for criterion, (_, frame, visible, positive, negative, maps) in examples.items():
        layers = [('Sichtbare Ground Truth', visible + 1)]
        for model, pred in maps.items():
            layers.extend([(f'{model} · Vorhersage', np.where(positive+negative > 0, pred+1, 0)),
                           (f'{model} · Fehler', np.where((negative > 0) & pred, 1, 0)
                            + 2*((positive > 0) & ~pred))])
        fig, axes = plt.subplots(len(layers), 1, figsize=(18, 1.65*len(layers)), squeeze=False)
        for i, (ax, (title, layer)) in enumerate(zip(axes[:, 0], layers)):
            colors = ['#111827', '#708196', '#f3b83c'] if i == 0 or i % 2 else ['#111827', '#f36b42', '#30bdd1']
            ax.imshow(layer.reshape(visible.shape), cmap=ListedColormap(colors), vmin=0, vmax=2,
                      aspect='auto', interpolation='nearest')
            ax.set_title(title, loc='left')
            ax.set_axis_off()
        fig.suptitle(f'08/{frame:06d} · Gelb bewegt · Orange FP · Blau FN')
        fig.savefig(output/f'{criterion}_{frame:06d}.png', bbox_inches='tight', dpi=150)
        plt.close(fig)


def report(output, inventory, totals, contrasts, anchor, paired_totals, blocks):
    present_alt = any(r['arm'] == 'Alt' for r in totals)
    alt_epoch = inventory['evaluated']['Alt']['epoch'] if present_alt else None
    periods = ', '.join(f"`{e['path'].split('/')[-1]}` (Epoche {e['epoch']})"
                        for e in inventory['alt']['checkpoints'])
    lines = ['# Vergleich Delta-Decoder und Skips', '',
             '## Checkpoints und Auswertungsbasis', '',
             f"Alt ist das archivierte `salsanext_temporal_e2e` aus Job 5779. Verfügbar sind {periods}.",
             (f'Alt wurde mit Gewichten aus Epoche {alt_epoch} bewertet. A verwendet Epoche 50.' if present_alt else
              'Der Alt-Checkpoint für Epoche 50 fehlt. Der punktweise Abstand und die exklusiven Fehler von Alt/A bleiben offen.'),
             'Die Raster-IoU aus Epoche 50 identifiziert Alt mit 53,82 % und A mit 49,19 %. Alt verwendete '
             '19.130 Trainingsbeispiele und 1.196 Updates je Epoche. A verwendete 19.050 und 9.525 Updates. '
             'Beide Eingänge sind LMNet XYZRI, 64×2048, papiernormalisiert und ego-kompensiert mit Offset 8. '
             'Alt vergleicht auf dem vierten Poolingraster 4×128 mit Radius 1. A vergleicht auf 8×256 mit Radius 2.', '',
             f'Monitoranker A · gemessene TP/FP/FN {anchor}, Referenz {ANCHOR}.',
             'Die Punktmetriken verwenden alle gültigen Originalpunkt-IDs, direkte LMNet-Rückprojektion und argmax. '
             'Mehrere Originalpunkte im selben Pixel teilen eine Vorhersage. AP ist gepoolt über die kontinuierliche '
             'Logitdifferenz und gewichtet mit der Zahl der Originalpunkte pro Pixel.', '']
    if present_alt:
        selected = inventory['evaluated']['Alt']
        lines += [f"Ausgewählter Alt-Checkpoint `{Path(selected['path']).name}` mit "
                  f"SHA-256 `{selected['sha256']}`. Die archivierte Raster-IoU von Alt in Epoche "
                  f"{alt_epoch} beträgt {100*selected['log']['val_moving_iou']:.3f} %.", '']
    if reference := inventory.get('reused_reference'):
        source = os.path.relpath(reference, output)
        lines += ['Alt und A stammen aus dem abgeschlossenen Referenzvergleich. B und C wurden auf demselben '
                  f'Frame-/Donor-Manifest ausgewertet. [Referenzbericht]({source}/Vergleich_Delta_Decoder_Skips.md)', '']
    lines += ['| Arm | Modell | Epoche | History | Frames | IoU | Precision | Recall | AP | TP | FP | FN |',
              '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in totals:
        ap = row['average_precision']
        lines.append(f"| {row['arm']} | `{row['model']}` | {row['checkpoint_epoch']} | {row['mode']} | {row['frames']} | "
                     f"{100*row['point_moving_iou']:.3f} % | {100*row['point_moving_precision']:.3f} % | "
                     f"{100*row['point_moving_recall']:.3f} % | "
                     f"{f'{100*ap:.3f} %' if ap is not None else '–'} | "
                     f"{row['tp_moving']} | {row['fp_moving']} | {row['fn_moving']} |")
    lines += ['', '| Arm | Korrekt minus | IoU in pp | ΔTP | ΔFP | ΔRing-FP |',
              '|---|---|---:|---:|---:|---:|']
    for row in contrasts:
        ring = row.get('ring_fp')
        lines.append(f"| {row['arm']} | {row['against']} | {row['iou_pp']:+.3f} | {row['tp']:+d} | "
                     f"{row['fp']:+d} | {f'{ring:+d}' if ring is not None else '–'} |")
    if any(row.get('central_delta_identical') for row in contrasts):
        lines += ['', 'Beim gezielten Donor-Tausch von C war das zentrale Delta auf allen gemeinsamen Frames bitgleich. '
                  'Der Vergleich misst den Beitrag der History im 16×512-Skip bei festem grobem Vergleich.']
    lines += ['', '## Fehlalarme bei korrekter History', '',
              'Der Ring umfasst die äußeren zwei Pixel in Chebyshev-Distanz um sichtbare bewegte Pixel. '
              'Azimut ist zirkulär, die Vertikale endet am Rasterrand. Die sichtbare Ground Truth verwendet '
              'den LMNet-Pixelgewinner mit der kleinsten Range. Gültige statische Kollisionspunkte hinter einem '
              'bewegten Pixel werden separat gezählt. Hintergrund und Ring gehören zu Frames mit bewegter Ground Truth. '
              'Die FP-Raten teilen durch die Zahl gültiger statischer Originalpunkte im jeweiligen Bereich.', '',
              '| Arm | Bereich | FP | Statische Punkte | FP-Rate |',
              '|---|---|---:|---:|---:|']
    for row in totals:
        if row['mode'] != 'full':
            continue
        for area in REGIONS:
            rate = row[area+'_fp_rate']
            lines.append(f"| {row['arm']} | {area} | {row[area+'_fp']} | {row[area+'_static']} | "
                         f"{f'{100*rate:.4f} %' if rate is not None else '–'} |")
    if paired_totals:
        lines += ['', '| Vergleich | FP nur erstes / nur zweites / beide | TP nur erstes / nur zweites / beide |',
                  '|---|---:|---:|']
        for row in paired_totals:
            lines.append(f"| {row['comparison']} | {row['first_only_fp']} / {row['second_only_fp']} / {row['both_fp']} | "
                         f"{row['first_only_tp']} / {row['second_only_tp']} / {row['both_tp']} |")
    if present_alt:
        correct = {r['arm']: r for r in totals if r['mode'] == 'full'}
        a, old = correct['A'], correct['Alt']
        changes = {area: a[area+'_fp']-old[area+'_fp'] for area in REGIONS}
        by_block = {arm: {r['block']: r for r in blocks if r['arm'] == arm and r['mode'] == 'full'}
                    for arm in ('A', 'Alt')}
        ring_changes = [row['ring_fp'] - by_block['Alt'][block]['ring_fp']
                        for block, row in by_block['A'].items() if row['ring_static']]
        lines += ['', f"A minus Alt bei korrekter History ergibt "
                  f"{100*(a['point_moving_iou']-old['point_moving_iou']):+.3f} pp punktweise Moving-IoU. "
                  f"Die Netto-FP-Differenzen betragen im Ring {changes['ring']:+d}, im übrigen Hintergrund "
                  f"{changes['background']:+d}, auf Frames ohne bewegte Ground Truth {changes['no_moving_gt']:+d} "
                  f"und in Pixeln mit statischen Kollisionen hinter bewegter Ground Truth {changes['moving_pixel_collision']:+d}.",
                  f"In {sum(d > 0 for d in ring_changes)} von {len(ring_changes)} Blöcken mit gültigen "
                  f"statischen Ringpunkten hat A mehr Ring-FP, in {sum(d == 0 for d in ring_changes)} gleich viele "
                  f"und in {sum(d < 0 for d in ring_changes)} weniger. Der Vergleich verbindet verschieden "
                  "trainierte Checkpoints und lässt den isolierten Architekturbeitrag offen."]
    if not present_alt:
        lines += ['', 'Die lokale Ringrate von A beschreibt die Konzentration seiner Fehler. Ein Überschuss gegenüber Alt '
                  'und die Ursache möglicher Konturfehler lassen sich ohne dessen Epoche-50-Vorhersagen nicht feststellen.']
    lines += ['', 'Die Blöcke folgen den eingefrorenen 100er-Intervallen. In den gepaarten Beispielbildern wird '
              'der Frame mit größtem FP-Überschuss bei geringerer IoU sowie der Frame mit den meisten zusätzlich '
              'erkannten bewegten Punkten der zuerst genannten Variante gezeigt.',
              '', '[Gesamtmetriken](gesamtmetriken.csv) · [Framemetriken](frame_metriken.csv) · '
              '[Blockmetriken](block_metriken.csv) · [Checkpointinventar](inventar.json)']
    figures = sorted(output.glob('*.png'))
    if figures:
        lines += ['', ' · '.join(f'[{p.stem}]({p.name})' for p in figures)]
    if paired_totals:
        lines += ['', '[Exklusive Fehler je Frame](paarfehler_frame.csv) · '
                  '[Exklusive Fehler je Block](paarfehler_block.csv) · [Exklusive Fehler gesamt](paarfehler_gesamt.csv)']
    have = {row['arm'] for row in totals}
    if not {'B', 'C'} <= have:
        lines.extend(('', 'B und C warten auf ihre regulären Epoche-50-Checkpoints.'))
    else:
        correct = {r['arm']: r for r in totals if r['mode'] == 'full'}
        lines += ['', '## Decodervergleich', '']
        for new, old in (('B', 'A'), ('C', 'B'), ('C', 'A')):
            d, base = correct[new], correct[old]
            changes = [100*(d[k]-base[k]) for k in ('point_moving_iou', 'point_moving_precision', 'point_moving_recall')]
            lines.append(f'{new} gegenüber {old} bei korrekter History · IoU {changes[0]:+.3f} pp, '
                         f'Precision {changes[1]:+.3f} pp, Recall {changes[2]:+.3f} pp, '
                         f'TP {d["tp_moving"]-base["tp_moving"]:+d}, FP {d["fp_moving"]-base["fp_moving"]:+d}, '
                         f'Ring-FP {d["ring_fp"]-base["ring_fp"]:+d}.')
        history = {(r['arm'], r['against']): r['iou_pp'] for r in contrasts}
        lines += ['', f"Der History-Vorteil korrekt gegenüber fremd beträgt {history['B', 'alternate_history']:+.3f} pp für B "
                  f"und {history['C', 'alternate_history']:+.3f} pp für C. Für C beträgt der Effekt des isolierten "
                  f"Skip-Donors bei festem zentralen Delta {history['C', 'donor_at_skip_only']:+.3f} pp zugunsten der "
                  "passenden Skip-History, mit Vorzeichen gemäß der Tabelle.",
                  '', '[Decoderunterschiede gesamt](decoder_vergleiche.csv) · '
                  '[Decoderunterschiede je Frame](decoder_vergleiche_frame.csv) · '
                  '[Decoderunterschiede je Block](decoder_vergleiche_block.csv)']
        champion = max(('A', 'B', 'C'), key=lambda arm: correct[arm]['point_moving_iou'])
        lines += ['', f'{champion} erreicht unter den drei gleichartig trainierten Epoche-50-Varianten die höchste '
                  'punktweise Moving-IoU mit korrekter History. Die Precision-/Recall- und Fehlerdifferenzen zeigen '
                  'die jeweiligen Zielkonflikte. Der Vergleich beruht auf einem Trainingsseed. Bei vergleichbarer '
                  'Leistung der Decoder ist B die einfachere Variante.']
    lines += ['', '## Reguläre Trainingsaufrufe', '',
              'Nacheinander aus dem Repository ausführen. Beide YAMLs starten frisch mit 50 Epochen.', '',
              '```sh',
              'OMP_NUM_THREADS=2 /home/devuser/conda/bin/python -u tools/train_temporal_mos_e2e.py --device cuda --cfg_path '
              'src/configs/mos_semanticKitti_temporal_delta_decoder_current_skips.yaml',
              'OMP_NUM_THREADS=2 /home/devuser/conda/bin/python -u tools/train_temporal_mos_e2e.py --device cuda --cfg_path '
              'src/configs/mos_semanticKitti_temporal_delta_decoder_temporal_skip.yaml',
              '```']
    (output/'Vergleich_Delta_Decoder_Skips.md').write_text('\n'.join(lines)+'\n')


@torch.inference_mode()
def evaluate(output, args):
    alt = archive()
    paths = {'A': A_RUN/'checkpoints/epoch_050.pt'}
    alt_epoch = args.alt_epoch if args.alt_epoch is not None else 50
    present = [Path(row['path']) for row in alt['checkpoints'] if row['epoch'] == alt_epoch]
    if present:
        paths['Alt'] = next((path for path in present if path.name == 'best_moving_iou.pt'), present[0])
    elif args.alt_epoch is not None:
        raise ValueError(f'No Alt checkpoint for epoch {alt_epoch} in job 5779')
    for arm, path in (('B', args.b), ('C', args.c)):
        if path:
            paths[arm] = path
    fixed_path = A_RUN/'history_validation/frame_donor_full.json'
    fixed = read_json(fixed_path)
    fixed_sha = file_sha256(fixed_path)
    monitor = {row['current_frame'] for row in read_json(A_RUN/'history_validation/fixed_monitor.json')['rows']}
    if len(fixed['rows']) != 4063 or len(monitor) != 123 or len({r['current_frame'] for r in fixed['rows']}) != 4063:
        raise ValueError('Unexpected frozen point protocol')
    device = torch.device(args.device)
    models, infos = {}, {}
    records, totals, blocks, archived_pairs = [], [], [], []
    if args.reference:
        if args.monitor_only or not (args.b and args.c):
            raise ValueError('Reusing the full Alt/A comparison requires both B and C for full-sequence evaluation')
        paths.pop('A')
        alt_path = paths.pop('Alt', None)
        infos, records, totals, blocks, archived_pairs = load_reference(
            args.reference, fixed, fixed_sha, alt_epoch, alt_path)
        print(f'[reference] Reusing completed A/Alt measurements from {args.reference.resolve()}', flush=True)
    reference_basis = {r['frame']: (r['n_gt_valid'], r['tp_moving']+r['fn_moving'])
                       for r in records if r['arm'] == 'A' and r['mode'] == 'full'}
    cfg_a = yaml.safe_load((A_RUN/'config.yaml').read_text())
    seed_all(cfg_a['mos_train_params']['seed'], cfg_a['mos_train_params']['deterministic'])
    for arm, checkpoint in paths.items():
        model, cfg, payload = load_adapter(checkpoint, device)
        name = cfg['mos_model_params']['name']
        expected = {'A': MODEL_NAME, 'Alt': 'salsanext_temporal_e2e',
                    'B': CURRENT_SKIPS, 'C': TEMPORAL_SKIP}[arm]
        expected_epoch = alt_epoch if arm == 'Alt' else 50
        run = checkpoint.parent.parent
        effective = run/'config.yaml'
        log_row = epoch_row(run, expected_epoch)
        if (payload['epoch'] != expected_epoch or name != expected or cfg != yaml.safe_load(effective.read_text())
                or not np.isclose(payload['val_moving_iou'], log_row['val_moving_iou'], atol=1e-8, rtol=0)
                or native_signature(cfg) != native_signature(cfg_a)):
            raise ValueError(f'Checkpoint epoch, run or input configuration mismatch for {arm}: {checkpoint}')
        models[arm] = model
        infos[arm] = dict(path=str(checkpoint.resolve()), config_path=str(effective.resolve()),
                          sha256=file_sha256(checkpoint), epoch=expected_epoch, updates=payload.get('optimizer_updates'),
                          native_input=list(native_signature(cfg)), model=cfg['mos_model_params'], log=log_row)
        if arm in ('B', 'C'):
            validate_training_protocol(cfg, cfg_a)
            meta = cfg['run_metadata']
            if (meta['world_size'] != 1 or meta['train_frames'] != 19050 or meta['val_frames'] != 4063
                    or meta['updates_per_epoch'] != 9525):
                raise ValueError(f'{arm} does not match A’s optimizer schedule or split')
            infos[arm]['initialization'] = meta['decoder_initialization']
            infos[arm]['parameters'] = meta['total_parameters']
            infos[arm]['delta'] = meta['delta']
            if read_json(run/'history_validation/fixed_monitor.json')['rows'] != read_json(
                    A_RUN/'history_validation/fixed_monitor.json')['rows']:
                raise ValueError(f'{arm} used a different fixed monitoring subset')
        print(f'[strict-load] {arm} {name} epoch={expected_epoch} {infos[arm]["sha256"]}', flush=True)
    if {'B', 'C'} <= infos.keys() and infos['B']['initialization'] != infos['C']['initialization']:
        raise ValueError('B and C did not start with the same common weights')
    inventory = dict(alt=alt, evaluated=infos, frame_manifest_sha256=fixed_sha)
    if args.reference:
        inventory['reused_reference'] = str(args.reference.resolve())
    write_json(output/'inventar.json', inventory)
    write_json(output/'frame_donor_manifest.json', fixed)
    reader = SequenceInputs(Path(cfg_a['dataset_path']), cfg_a, {}, fixed)
    source = [dict(row, subset='other') for row in fixed['rows']
              if not args.monitor_only or row['current_frame'] in monitor]
    correct_predictions = {}
    # Keep one disk-backed ranking spool at a time, independent of the number of models.
    for arm, model in models.items():
        modes = (*MODES, 'donor_at_skip_only') if arm == 'C' else MODES
        for mode in modes:
            values, packed, ap = evaluate_condition(output, arm, infos[arm]['model']['name'],
                                                     model, mode, reader, source, device)
            for value in values:
                value['checkpoint_epoch'] = infos[arm]['epoch']
                if reference_basis and reference_basis[value['frame']] != (
                        value['n_gt_valid'], value['tp_moving']+value['fn_moving']):
                    raise ValueError(f"Different point basis for {arm} on frame {value['frame']}")
            records.extend(values)
            key = ('arm', 'model', 'checkpoint_epoch', 'mode')
            [total] = aggregate(values, key)
            totals.append(dict(total, average_precision=ap))
            blocks.extend(aggregate(values, (*key, 'block')))
            if packed:
                correct_predictions[arm] = packed
            write_rows(output/'frame_metriken.csv', records)
            write_rows(output/'block_metriken.csv', blocks)
            write_rows(output/'gesamtmetriken.csv', totals)
            print(f'[metrics saved] {arm} {mode}', flush=True)
    print('[paired errors] comparing matched predictions', flush=True)
    examples, exclusive = compare_errors(reader, source, correct_predictions)
    exclusive = [*archived_pairs, *exclusive]
    evaluated_anchor = [r for r in records if r['arm'] == 'A' and r['mode'] == 'full' and r['frame'] in monitor]
    anchor = tuple(sum(r[k] for r in evaluated_anchor) for k in COUNTS[:3])
    if anchor != ANCHOR:
        print(f'[monitor anchor mismatch] measured={anchor} archived={ANCHOR}', flush=True)
    print(f'[monitor anchor] {anchor}', flush=True)
    contrasts = []
    for arm in infos:
        rows = [r for r in totals if r['arm'] == arm]
        stats = paired(rows)
        for other in MODES[1:]:
            key = 'correct_minus_'+other
            contrasts.append(dict(arm=arm, model=infos[arm]['model']['name'], against=other,
                                  iou_pp=stats[key+'_iou_pp'], tp=stats[key+'_tp'], fp=stats[key+'_fp']))
        if arm == 'C':
            standard, intervention = (next(r for r in rows if r['mode'] == mode)
                                      for mode in ('full', 'donor_at_skip_only'))
            contrasts.append(dict(arm=arm, model=infos[arm]['model']['name'], against='donor_at_skip_only',
                                  iou_pp=100*(standard['point_moving_iou']-intervention['point_moving_iou']),
                                  tp=standard['tp_moving']-intervention['tp_moving'],
                                  fp=standard['fp_moving']-intervention['fp_moving'],
                                  ring_fp=standard['ring_fp']-intervention['ring_fp'], central_delta_identical=True))
    write_rows(output/'frame_metriken.csv', records)
    write_rows(output/'block_metriken.csv', blocks)
    write_rows(output/'gesamtmetriken.csv', totals)
    write_rows(output/'history_vergleiche.csv', contrasts)
    paired_totals = aggregate(exclusive, ('comparison',)) if exclusive else []
    if exclusive:
        write_rows(output/'paarfehler_frame.csv', exclusive)
        write_rows(output/'paarfehler_block.csv', aggregate(exclusive, ('comparison', 'block')))
        write_rows(output/'paarfehler_gesamt.csv', paired_totals)
    if {'B', 'C'} <= infos.keys():
        write_rows(output/'decoder_vergleiche.csv', decoder_differences(totals))
        write_rows(output/'decoder_vergleiche_frame.csv', decoder_differences(records, 'frame'))
        write_rows(output/'decoder_vergleiche_block.csv', decoder_differences(blocks, 'block'))
    plot_examples(output, examples)
    report(output, inventory, totals, contrasts, anchor, paired_totals, blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--alt-epoch', type=int, help='Explicitly select another archived epoch from Alt job 5779')
    parser.add_argument('--reference', type=Path, help='Reuse the completed full-sequence Alt/A comparison')
    parser.add_argument('--b', type=Path)
    parser.add_argument('--c', type=Path)
    parser.add_argument('--monitor-only', action='store_true')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.detach:
        output.mkdir(parents=True, exist_ok=False)
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), *(x for x in sys.argv[1:] if x != '--detach')]
        with (output/'run.log').open('x') as log:
            process = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        job = dict(job_id=f'local-{process.pid}', pid=process.pid, command=cmd, output=str(output))
        write_json(output/'job.json', job)
        print(job, flush=True)
    else:
        output.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(2)
        write_json(output/'status.json', dict(state='RUNNING', pid=os.getpid()))
        try:
            evaluate(output, args)
        except BaseException as exc:
            write_json(output/'status.json', dict(state='FAILED', pid=os.getpid(), error=str(exc)))
            raise
        write_json(output/'status.json', dict(state='COMPLETED', pid=os.getpid()))


if __name__ == '__main__':
    main()
