"""Reproduce the two-resolution evaluation entirely from stored FP32 logits."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.special import expit
import torch

from analyze_c_failure_geometry import local_candidate_counts, pooled_mask
from helper.history_testbed import file_sha256, write_json
from helper.mos_benchmark_eval import add_counts, point_counts, point_metrics
from temporal_c_resolution import CLASSES, MODES, VARIANTS
from temporal_mos_short_core import write_rows


COUNT_KEYS = ('tp_moving', 'fp_moving', 'fn_moving', 'tn_static', 'n_gt_valid')
PRIMARY = (('08/002004', 13), ('08/002004', 14))
DIAGNOSTICS = (*PRIMARY, ('08/000212', 7), ('08/001637', 11))


def verify_artifact(root, entry):
    path = root / entry['path']
    if path.stat().st_size != entry['bytes'] or file_sha256(path) != entry['sha256']:
        raise ValueError(f'Artifact checksum or size differs: {path}')
    return path


def median(values):
    return float(np.median(values)) if len(values) else None


def ratio(a, b):
    return a / b if b else None


def average_precision(scores, target):
    """Non-interpolated AP with recall changes at distinct score thresholds."""
    positive = int(target.sum())
    if positive == 0:
        return None
    order = np.argsort(-scores, kind='stable')
    ordered = scores[order]
    endpoints = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(order)-1]
    tp = np.cumsum(target[order], dtype=np.int64)[endpoints]
    return float(np.dot(np.diff(tp, prepend=0), tp / (endpoints + 1)) / positive)


def instance_geometry(basis, instance, grid, radius):
    moving = (basis['target'] == 1) & (basis['instance'] == instance)
    if not moving.any():
        return None
    labels = basis['current_winner_target']
    footprint = (basis['current_winner_instance'] == instance) & (labels == 1)
    ring_pixels = ndimage.binary_dilation(np.pad(footprint, ((0, 0), (2, 2)), mode='wrap'),
                                         structure=np.ones((5, 5)))[:, 2:-2] & (labels == 0)
    ring = ring_pixels[basis['rows'], basis['cols']] & (basis['target'] == 0)
    cells = pooled_mask(footprint, grid)[0, 0].numpy()
    fh, fw = grid
    cells_hr = cells.repeat(64//fh, axis=0).repeat(512//fw, axis=1)
    same = basis['history_winner_instance'] == instance
    candidates = local_candidate_counts(pooled_mask(same, grid), radius, grid)
    both = int((cells & (candidates > 0)).sum())
    return moving, ring, dict(object_points=int(moving.sum()), ring_points=int(ring.sum()),
                              object_pixels=int(footprint.sum()), touched_cells=int(cells.sum()),
                              static_share=ratio(int((cells_hr & (labels == 0)).sum()),
                                                 int((cells_hr & (labels >= 0)).sum())),
                              same_instance_candidate_cells=both, same_instance_candidate_fraction=ratio(both, int(cells.sum())),
                              same_instance_pixels=int((footprint & same).sum()))


def score_instance(scores, prediction, geometry):
    moving, ring, stats = geometry
    object_median = median(scores[moving])
    ring_median = median(scores[ring])
    tp, fp = int(prediction[moving].sum()), int(prediction[ring].sum())
    return dict(**stats, median_object_margin=object_median, median_ring_margin=ring_median,
                margin_gap=object_median-ring_median if ring_median is not None else None,
                instance_tp=tp, instance_recall=ratio(tp, stats['object_points']), ring_fp=fp,
                ring_fpr=ratio(fp, stats['ring_points']))


def verify_logit_frame(arrays, entry, variant, grid):
    expected = (variant, '08', entry['current_frame'], list(MODES), list(CLASSES),
                [-1 if v is None else v for v in entry['history_frames']], entry['donor_current_frame'])
    actual = tuple(arrays[k].tolist() for k in ('variant', 'sequence', 'current_frame', 'modes', 'class_order',
                                               'history_frames', 'donor_current_frame'))
    if actual != expected:
        raise ValueError(f'Logit identity or class order differs at {entry["current_frame"]}')
    native, full = arrays['logits_native'], arrays['logits_range']
    if (native.shape != (3, 2, *grid) or full.shape != (3, 2, 64, 512)
            or any(t.dtype != np.float32 or not np.isfinite(t).all() for t in (native, full))):
        raise ValueError('Exported native and high-resolution logits must be finite Float32')
    if arrays['history_valid'][1].any():
        raise ValueError('Masked case contains valid History pixels')


def archive_differences(frames, root, manifest):
    with verify_artifact(root, manifest['point_archive']).open() as handle:
        archive = {(int(r['frame']), r['mode']): r for r in csv.DictReader(handle)}
    differences = []
    for row in frames:
        if row['variant'] != VARIANTS[0]:
            continue
        old = archive[row['frame'], row['mode']]
        delta = {f'delta_{key}': row[key]-int(old[key]) for key in COUNT_KEYS}
        differences.append(dict(clip=row['clip'], frame=row['frame'], mode=row['mode'],
                                exact=all(v == 0 for v in delta.values()),
                                **{f'archived_{key}': int(old[key]) for key in COUNT_KEYS},
                                **{f'new_{key}': row[key] for key in COUNT_KEYS}, **delta))
    with verify_artifact(root, manifest['trace_archive']).open() as handle:
        old_steps = {int(r['step']): r for r in csv.DictReader(handle) if r['training_loss']}
    with verify_artifact(root, manifest['variants'][VARIANTS[0]]['training_trace']).open() as handle:
        current_steps = {int(r['step']): r for r in csv.DictReader(handle) if r['training_loss']}
    training = [dict(step=step, archived_loss=float(old_steps[step]['training_loss']),
                     new_loss=float(current_steps[step]['training_loss']),
                     absolute_difference=abs(float(old_steps[step]['training_loss'])-float(current_steps[step]['training_loss'])))
                for step in sorted(old_steps.keys() & current_steps.keys())]
    return differences, training


def summarize_instances(rows):
    grouped = {}
    for row in rows:
        key = (row['variant'], row['clip'], row['mode'], row['instance'])
        grouped.setdefault(key, []).append(row)
    summaries = []
    for (variant, clip, mode, instance), members in grouped.items():
        n = {k: sum(row[k] for row in members) for k in
             ('object_points', 'instance_tp', 'ring_points', 'ring_fp', 'touched_cells', 'same_instance_candidate_cells')}
        stats = {f'frame_median_{key}': median([r[key] for r in members if r[key] is not None]) for key in
                 ('median_object_margin', 'median_ring_margin', 'margin_gap', 'static_share')}
        summaries.append(dict(variant=variant, clip=clip, mode=mode, instance=instance, frames=len(members),
                              instance_recall=ratio(n['instance_tp'], n['object_points']),
                              ring_fpr=ratio(n['ring_fp'], n['ring_points']),
                              same_instance_candidate_fraction=ratio(n['same_instance_candidate_cells'], n['touched_cells']),
                              **n, **stats))
    return summaries


def pairs_to_compare(clip_names):
    for clip in clip_names:
        yield clip, 'architecture_true', VARIANTS[1], 'full', VARIANTS[0], 'full'
        for variant in VARIANTS:
            for other in MODES[1:]:
                yield clip, f'full_minus_{other}', variant, 'full', variant, other


def comparisons(clips, instances):
    clip_lookup = {(r['clip'], r['variant'], r['mode']): r for r in clips}
    out_clip = []
    for clip, comparison, variant, mode, other, other_mode in pairs_to_compare(dict.fromkeys(r['clip'] for r in clips)):
        left, right = clip_lookup[clip, variant, mode], clip_lookup[clip, other, other_mode]
        out_clip.append(dict(clip=clip, comparison=comparison, left_variant=variant, left_mode=mode,
                             right_variant=other, right_mode=other_mode,
                             **{f'delta_{key}': left[key]-right[key] for key in
                                ('point_moving_iou', 'point_moving_recall', 'point_moving_precision',
                                 'average_precision', 'tp_moving', 'fp_moving', 'fn_moving')}))
    instance_lookup = {(r['clip'], r['variant'], r['mode'], r['instance'], r['frame']): r for r in instances}
    out_instance = []
    for clip, comparison, variant, mode, other, other_mode in pairs_to_compare(dict.fromkeys(r['clip'] for r in instances)):
        for key, left in instance_lookup.items():
            if key[:3] != (clip, variant, mode):
                continue
            _, _, _, instance, frame = key
            right = instance_lookup[clip, other, other_mode, instance, frame]
            fields = ('median_object_margin', 'median_ring_margin', 'margin_gap', 'instance_recall', 'ring_fp', 'ring_fpr')
            delta = {f'delta_{k}': left[k]-right[k] if left[k] is not None and right[k] is not None else None for k in fields}
            out_instance.append(dict(clip=clip, frame=frame, instance=instance, comparison=comparison, left_variant=variant,
                                     left_mode=mode, right_variant=other, right_mode=other_mode, **delta))
    return out_clip, out_instance


def plot_clip(path, clip, frame, basis, logit_files):
    fig = plt.figure(figsize=(15, 8), layout='constrained')
    grid = fig.add_gridspec(4, 2)
    current = fig.add_subplot(grid[0, :])
    gt = basis['current_winner_target'] == 1
    ranges = basis['current_range']
    image = current.imshow(np.ma.masked_where(ranges == 0, ranges), cmap='gray', vmin=0, vmax=65)
    current.contour(gt, levels=[.5], colors='#00f3ff', linewidths=.9)
    current.set(title='Current-Rangebild · bewegte Ground Truth in Cyan', ylabel='Zeile')
    fig.colorbar(image, ax=current, label='Distanz (m)', shrink=.7)
    labels = ('Echte History', 'Maskierte History', 'Fremde History')
    axes = []
    for column, file in enumerate(logit_files):
        with np.load(file, allow_pickle=False) as arrays:
            values = arrays['logits_range']
            probability = expit(values[:, 1] - values[:, 0])
        for i, label in enumerate(labels):
            ax = fig.add_subplot(grid[i+1, column])
            axes.append(ax)
            heat = ax.imshow(probability[i], vmin=0, vmax=1, cmap='magma', interpolation='nearest')
            ax.contour(gt, levels=[.5], colors='#00f3ff', linewidths=.7)
            ax.set(title=f'{VARIANTS[column]} · {label}', ylabel='Zeile', xlabel='Spalte' if i == 2 else None)
            if i != 2:
                ax.set_xticklabels([])
    fig.suptitle(f'Sequenz 08 · Clip {clip[-6:]} · identischer Current {frame:06d}', fontsize=15, fontweight='semibold')
    fig.colorbar(heat, ax=axes, label='Moving-Wahrscheinlichkeit', shrink=.85)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def fmt(value, percent=False):
    if value is None:
        return '–'
    return f'{100*value:.2f} %' if percent else f'{value:.3g}'


def write_report(output, meta, manifest, clips, instances, diff, losses, instance_comparisons, representatives):
    co, fi = VARIANTS
    metrics = {(r['variant'], r['clip'], r['mode']): r for r in clips}
    inst = {(r['variant'], r['clip'], r['mode'], r['instance']): r for r in instances}
    exact = sum(r['exact'] for r in diff)
    original = [row for row in diff if row['mode'] == 'full']
    archived_totals = {key: sum(r[f'archived_{key}'] for r in original) for key in COUNT_KEYS}
    prior_iou = point_metrics(archived_totals)['point_moving_iou']
    reference_iou = metrics[co, 'all', 'full']['point_moving_iou']
    anchors = []
    for clip in ('08/000212', '08/002004', '08/001637'):
        selected = [r for r in original if r['clip'] == clip]
        anchors.append((clip, sum(r['archived_tp_moving'] for r in selected), sum(r['new_tp_moving'] for r in selected)))
    anchors_ok = all(old == new for _, old, new in anchors)
    early_loss_diff = max((r['absolute_difference'] for r in losses), default=None)
    status = ('Technischer Probelauf mit einem Update. Die Abweichung vom historischen Pilot ist budgetbedingt.'
              if meta['smoke'] else 'Punktzähler stimmen für alle archivierten Frame-Bedingungen überein.'
              if exact == len(diff) else 'Die neue Referenz weicht in einzelnen Punktzählern vom Archiv ab.')
    report = ['# Vergleich C-4×32 und C-8×64', '', status, '',
              '## 1. Reproduktion und gespeicherte Gewichte', '',
              f'Exakte Übereinstimmung in **{exact}/{len(diff)}** Frame-Bedingungen. Moving-IoU über die exportierten Frames '
              f'{fmt(prior_iou, True)} im Archiv und {fmt(reference_iou, True)} im neuen 4×32-Lauf. '
              f'Die maximale absolute Loss-Abweichung an den gemeinsamen Messschritten beträgt {fmt(early_loss_diff)}.',
              '', '| Clip | Archiv-TP mit echter History | Neue 4×32-TP |', '|---|---:|---:|']
    report.extend(f'| {clip} | {old} | {new} |' for clip, old, new in anchors)
    if not anchors_ok and not meta['smoke']:
        report += ['', 'Abweichende historische Anker sind oben ausgewiesen. Verifiziert wurden die wirksame Konfiguration, '
                   'die separate Initialisierung, die Reset-Seeds, alle Batch-IDs und die ursprüngliche Punkt- und Donor-Basis. '
                   'Die Architekturvergleiche unten beziehen sich auf die neuen Läufe. Für abweichende Clips bleibt die historische Übertragbarkeit offen.']
    report += ['', 'Die reale C-Initialisierung war im Original unabhängig vom synthetischen Test und von A. '
               'Der Encoder und die Attention wurden aus Seed 42 und derselben A-Initialisierung aufgebaut. Der MOS-Kopf wurde '
               'in derselben RNG-Reihenfolge erzeugt. Vor dem Training wurde der RNG mit 10042 zurückgesetzt. '
               'Alle gemeinsamen Parameter und Buffer wurden zu Beginn bitgleich geprüft. Die feinere Variante endet nach '
               'der dritten Poolingstufe und lässt Encoderblöcke 4 und 5 weg. Die Vergleichsbreite bleibt 256. '
               'Gemeinsame Parameter behalten ihre Form. Suchradius und Kandidatenzahl ändern sich ohne neue gelernte Parameter. '
               'Das Weglassen späterer Dropout-Schichten ändert den RNG-Verbrauch nach dem ersten Trainings-Forward.', '',
               '| Variante | Checkpoint | SHA-256 | max. Abs. Abweichung nativ / hochskaliert |', '|---|---|---|---:|']
    for variant, entry in manifest['variants'].items():
        ck = entry['checkpoint']
        err = entry['max_abs_difference']
        report.append(f'| {variant} | `{ck["path"]}` | `{ck["sha256"]}` | {err["native"]:.3g} / {err["full"]:.3g} |')
    report += ['', 'Striktes Laden in je einem neuen Prozess. Diagnoseframes 000212 und 002005 in allen drei Modi. '
               'FP32-Vergleich mit atol 10⁻⁶ und rtol 0. Die nativen Logits wurden am räumlichen Kopf abgegriffen, '
               'die hochskalierten Logits direkt aus dem Modell. Alle exportierten Punktzähler wurden im Anschluss ohne Modell-Forward reproduziert.', '',
               '## 2. Suchfenster und Gesamtleistung', '',
               'Die Hooks bestätigen jeweils 256 Delta- und zwei Logit-Kanäle auf 4×32 bzw. 8×64. '
               'Der Code prüft alle räumlichen Kandidatenoffsets. '
               'Radius 1 bzw. 2 entspricht maximal 16 Eingabepixeln in jeder Achse. Die quadratischen Fenster liefern 9 bzw. 25 '
               'räumliche Positionen pro History-Frame und einen zusätzlichen No-Match-Token. Azimut wird zirkulär behandelt. '
               'Elevation außerhalb des Rasters und ungültige History-Zellen werden maskiert. Die feinere Variante vergleicht '
               'frühere Merkmale und tastet das Fenster dichter ab. Beide Unterschiede gehen in das Ergebnis ein.', '',
               '| Variante | Clip | History | TP / FP / FN | Moving-IoU | Precision | Recall | AP |',
               '|---|---|---|---:|---:|---:|---:|---:|']
    for row in (r for r in clips if r['mode'] == 'full' or r['clip'] == 'all'):
        report.append(f'| {row["variant"]} | {row["clip"]} | {row["mode"]} | '
                      f'{row["tp_moving"]} / {row["fp_moving"]} / {row["fn_moving"]} | '
                      + ' | '.join(fmt(row[k], True) for k in ('point_moving_iou', 'point_moving_precision',
                                                              'point_moving_recall', 'average_precision'))+' |')
    total_f, total_c = metrics[fi, 'all', 'full'], metrics[co, 'all', 'full']
    iou_diff = 100*(total_f['point_moving_iou']-total_c['point_moving_iou'])
    fp_diff = total_f['fp_moving']-total_c['fp_moving']
    report += ['', f'**Architekturvergleich mit echter History.** Über alle Clips ändert sich die aus Punktzählern gebildete '
               f'IoU um {iou_diff:+.2f} Prozentpunkte und die Zahl der Fehlalarme um {fp_diff:+,}.', '',
               '**History-Nutzen innerhalb einer Variante.** Die vollständigen Clip-Zähler für die beiden Interventionen '
               'stehen in `clip_metriken.csv` und ihre paarweisen Differenzen in `clip_vergleiche.csv`.']
    for variant in VARIANTS:
        full = metrics[variant, 'all', 'full']
        diff_text = ', '.join(f'{mode} {100*(full["point_moving_iou"]-metrics[variant, "all", mode]["point_moving_iou"]):+.2f}'
                              for mode in MODES[1:])
        report.append(f'- {variant} · IoU-Differenz echt gegenüber {diff_text} Prozentpunkte.')
    report += ['', '## 3. Instanzen und Entscheidung', '',
               'Die Margins sind Moving-Logit minus Static-Logit auf derselben 3D-Punktbasis. Der Ring ist zweipixelbreit '
               'und enthält gültige statische Punkte um die aktuelle projizierte Objektkontur. Die Tabelle zeigt Frame-Mediane '
               'für die Margins und gepoolte Zähler bei derselben ursprünglichen Entscheidungsregel. Die Zuordnung derselben '
               'historischen Instanz zum Fenster dient der Geometrieauswertung und verwendet keine Attention-Gewichte.', '',
               '| Clip / Instanz | Variante | History | Objekt / Ring / Differenz | Recall | Ring-FP / Ringpunkte | Zellen mit gleicher historischer ID |',
               '|---|---|---|---:|---:|---:|---:|']
    for clip, instance in DIAGNOSTICS:
        for variant in VARIANTS:
            for mode in MODES:
                row = inst.get((variant, clip, mode, instance))
                if row is None:
                    continue
                vals = ' / '.join(fmt(row[f'frame_median_{key}']) for key in ('median_object_margin', 'median_ring_margin', 'margin_gap'))
                report.append(f'| {clip} / {instance} | {variant} | {mode} | {vals} | {fmt(row["instance_recall"], True)} | '
                              f'{row["ring_fp"]} / {row["ring_points"]} | {fmt(row["same_instance_candidate_fraction"], True)} |')
    report += ['', 'Die Geometriespalte bezieht sich in jeder Zeile auf die echte History. Gültige Unterstützung und statischer Anteil '
               'stehen frameweise in den Instanztabellen. Die Gegenprüfungen zeigen darin die Fensterabdeckung für ID 7 und den Recall für ID 11.', '']
    primary = []
    for clip, iid in PRIMARY:
        rows = [r for r in instance_comparisons if (r['clip'], r['instance']) == (clip, iid)]
        delta = {name: median([r['delta_margin_gap'] for r in rows if r['comparison'] == name
                              and r['left_variant'] == fi and r['delta_margin_gap'] is not None])
                 for name in ('architecture_true', 'full_minus_mask_history', 'full_minus_alternate_history')}
        primary.append(delta['architecture_true'])
        left = inst.get((fi, clip, 'full', iid))
        right = inst.get((co, clip, 'full', iid))
        if left is not None and right is not None:
            report.append(f'- ID {iid} · feines gegen grobes Raster bei echter History. Median der gepaarten Änderung des '
                          f'Objekt-Ring-Abstands {fmt(delta["architecture_true"])}. Recall {fmt(right["instance_recall"], True)} '
                          f'→ {fmt(left["instance_recall"], True)}, Ring-FP {right["ring_fp"]} → {left["ring_fp"]}. '
                          f'Beim feinen Raster beträgt die Änderung durch echte gegenüber maskierter bzw. fremder History '
                          f'{fmt(delta["full_minus_mask_history"])} bzw. {fmt(delta["full_minus_alternate_history"])}.')
    coarse_car = inst.get((co, '08/001637', 'full', 11))
    fine_car = inst.get((fi, '08/001637', 'full', 11))
    recall_ok = bool(coarse_car and fine_car and fine_car['instance_recall'] >= coarse_car['instance_recall'] - .05)
    improve = all(value is not None and value > 0 for value in primary)
    if meta['smoke']:
        decision = 'Der Probelauf dient der technischen Prüfung.'
    elif improve and iou_diff > 0 and recall_ok:
        decision = 'C-8×64 ist der bevorzugte Kandidat für den nächsten Piloten. Beide primären Objekt-Ring-Abstände steigen, die Gesamt-IoU steigt und der Recall von ID 11 fällt um höchstens fünf Prozentpunkte.'
    else:
        decision = 'C-4×32 bleibt die Referenz für den nächsten Piloten. Der feinere Zweig zeigt in den primären Instanzen, der Gesamt-IoU oder beim Recall von ID 11 keinen durchgehend günstigen Vergleich.'
    report += ['', decision, 'Die Aussage gilt für einen Trainingsseed und vier kurze Clips.', '',
               '## Reproduktion', '',
               f'Basiscommit `{meta["commit"]}`. Seed 42, {meta["updates"]} Updates, Batchgröße 4, Offset 8. '
               f'SGD mit Spitzen-LR 0,01, Momentum 0,9, Weight Decay 10⁻⁴, '
               f'{meta["optimizer"]["warmup_updates"]} Warmup-Updates und Decay-Faktor 0,99 über das Updatebudget. '
               'Pixelweiser CE + Lovász mit Klassengewichten 1,02099 und 296,437, deaktivierter Augmentation '
               'und direkter LMNet-Rückprojektion. Argmax entscheidet bei Gleichstand für statisch. '
               'AP verwendet den Moving-Logit-Abstand mit zusammengefassten Score-Gleichständen. Der Moving-Anteil steht '
               'als AP-Referenz in der Clip-CSV. Das Manifest enthält Checkpoints und alle Logit- und Zuordnungsdateien mit SHA-256.', '',
               'Abbildungen wählen pro Clip denselben Frame nahe dem Median der Moving-Punktzahl, bei Gleichstand die kleinere ID. '
               'Alle Moving-Wahrscheinlichkeiten verwenden dieselbe Skala von 0 bis 1.', '']
    report.extend(f'- Clip {clip}, Frame {frame:06d} · `clip_{clip[-6:]}.png`' for clip, frame in representatives.items())
    report += ['', 'Training und Export in einem neuen Ausgabeordner', '', '```sh', meta['commands']['run'], '```', '',
               'Reine Auswertung aus dem gespeicherten Export', '', '```sh', meta['commands']['evaluate'], '```', '']
    (output / 'Vergleich_C_4x32_8x64.md').write_text('\n'.join(report), encoding='utf-8')


def evaluate(root, output):
    torch.set_num_threads(2)
    root, output = root.resolve(), output.resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    meta = json.loads(verify_artifact(root, manifest['protocol']).read_text())
    verify_artifact(root, manifest['batch_plan'])
    if output != root:
        output.mkdir(parents=True, exist_ok=False)
    frames, clips, instances = [], [], []
    used = {}
    for variant, entry in manifest['variants'].items():
        verify_artifact(root, entry['checkpoint'])
        verify_artifact(root, entry['pre_save_logits'])
        verify_artifact(root, entry['training_trace'])
        grid, radius = entry['attention']['grid'], entry['attention']['radius']
        if [f['current_frame'] for f in entry['logit_files']] != meta['val_frames']:
            raise ValueError('Export frame IDs differ from the recorded split')
        score_parts = {}
        for info in entry['logit_files']:
            clip, frame = info['clip'], info['current_frame']
            path = verify_artifact(root, info)
            basis_path = verify_artifact(root, info['point_basis'])
            with np.load(basis_path, allow_pickle=False) as stored:
                basis = {k: stored[k] for k in stored.files}
            with np.load(path, allow_pickle=False) as arrays:
                verify_logit_frame(arrays, info, variant, grid)
                full = arrays['logits_range']
            used[variant, frame] = (path, basis_path)
            target = basis['target']
            ids = np.unique(basis['instance'][target == 1])
            geometry = {int(i): instance_geometry(basis, i, grid, radius) for i in ids if i}
            for mode, logits in zip(MODES, full):
                scores = (logits[1] - logits[0])[basis['rows'], basis['cols']]
                prediction = logits.argmax(0)[basis['rows'], basis['cols']]
                counts = point_counts(prediction, target)
                if counts != info['forward_point_counts'][mode]:
                    raise ValueError(f'Offline counts differ at {variant}/{frame}/{mode}')
                frames.append(dict(variant=variant, clip=clip, frame=frame, mode=mode, **counts, **point_metrics(counts)))
                score_parts.setdefault((clip, mode), []).append((scores, target, counts))
                for instance, geom in geometry.items():
                    instances.append(dict(variant=variant, clip=clip, frame=frame, mode=mode, instance=instance,
                                          **score_instance(scores, prediction, geom)))
        for mode in MODES:
            score_parts['all', mode] = [part for (clip, condition), parts in score_parts.items()
                                        if clip != 'all' and condition == mode for part in parts]
        for (clip, mode), parts in score_parts.items():
            totals = {}
            for _, _, counts in parts:
                add_counts(totals, counts)
            scores = np.concatenate([p[0] for p in parts])
            labels = np.concatenate([p[1] for p in parts])
            clips.append(dict(variant=variant, clip=clip, mode=mode, frames=len(parts), gt_moving_fraction=float(labels.mean()),
                              average_precision=average_precision(scores, labels), **totals, **point_metrics(totals)))
        print(f'[offline] {variant}: reconstructed all {len(entry["logit_files"])*3} frame-mode point counts', flush=True)
    diff, losses = archive_differences(frames, root, manifest)
    instance_totals = summarize_instances(instances)
    clip_compare, object_compare = comparisons(clips, instances)
    representatives = {}
    for clip in dict.fromkeys(r['clip'] for r in frames):
        moving = {r['frame']: r['tp_moving']+r['fn_moving'] for r in frames if r['clip'] == clip and r['variant'] == VARIANTS[0] and r['mode'] == 'full'}
        midpoint = np.median(list(moving.values()))
        frame = min(moving, key=lambda x: (abs(moving[x] - midpoint), x))
        representatives[clip] = frame
        with np.load(used[VARIANTS[0], frame][1], allow_pickle=False) as basis:
            plot_clip(output / f'clip_{clip[-6:]}.png', clip, frame, basis, [used[v, frame][0] for v in VARIANTS])
    for filename, records in (('clip_metriken.csv', clips), ('frame_metriken.csv', frames), ('instanz_pro_frame.csv', instances),
                               ('instanz_aggregate.csv', instance_totals), ('clip_vergleiche.csv', clip_compare),
                               ('instanz_vergleiche.csv', object_compare), ('reproduktion_frame.csv', diff),
                               ('reproduktion_training_loss.csv', losses)):
        write_rows(output / filename, records)
    write_json(output / 'auswertung.json', dict(verified_frame_conditions=len(frames), representatives=representatives,
                                               exact_reference_conditions=sum(r['exact'] for r in diff),
                                               reference_conditions=len(diff), from_saved_logits=True))
    write_report(output, meta, manifest, clips, instance_totals, diff, losses, object_compare, representatives)
