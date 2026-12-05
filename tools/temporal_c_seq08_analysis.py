"""Paired point-count, block and per-seed summaries for the frozen split."""

import csv
from pathlib import Path

import numpy as np

from helper.history_testbed import write_json
from helper.mos_benchmark_eval import add_counts, point_metrics
from temporal_c_resolution import MODES, VARIANTS
from temporal_c_resolution_analysis import COUNT_KEYS, DIAGNOSTICS
from temporal_c_seq08_data import SEEDS, SUBSETS, load_json
from temporal_mos_short_core import write_rows


PAIRINGS = (
    ('architecture', VARIANTS[1], 'full', VARIANTS[0], 'full'),
    *((label, variant, 'full', variant, mode)
      for variant in VARIANTS
      for label, mode in (('matching_history', 'alternate_history'), ('masking', 'mask_history'))),
)


def read_frames(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ('seed', 'frame', *COUNT_KEYS):
            row[key] = int(row[key])
        for key in ('history_occupancy', 'history_current_overlap'):
            row[key] = float(row[key])
    return rows


def pool(rows):
    counts = dict.fromkeys(COUNT_KEYS, 0)
    for row in rows:
        add_counts(counts, {key: row[key] for key in COUNT_KEYS})
    return dict(counts, **point_metrics(counts))


def build_tables(frames, ap):
    groups, blocks = {}, {}
    for row in frames:
        arm = (row['seed'], row['variant'], row['mode'])
        for split in (row['subset'], 'all'):
            groups.setdefault((*arm, split), []).append(row)
            blocks.setdefault((*arm, split, row['block']), []).append(row)
    totals, block_metrics = [], []
    for (seed, variant, mode, subset), rows in groups.items():
        counts = pool(rows)
        totals.append(dict(seed=seed, variant=variant, subset=subset, mode=mode, frames=len(rows), **counts,
                           gt_moving_points=counts['tp_moving']+counts['fn_moving'],
                           average_precision=ap[str(seed)][variant][mode][subset],
                           median_history_occupancy=float(np.median([r['history_occupancy'] for r in rows])),
                           median_history_current_overlap=float(np.median([r['history_current_overlap'] for r in rows]))))
    for (seed, variant, mode, subset, block), rows in blocks.items():
        counts = pool(rows)
        moving = counts['tp_moving'] + counts['fn_moving']
        block_metrics.append(dict(seed=seed, variant=variant, subset=subset, mode=mode, block=block,
                                  frames=len(rows), first_scored_frame=min(r['frame'] for r in rows),
                                  last_scored_frame=max(r['frame'] for r in rows),
                                  gt_moving_points=moving, no_moving_gt=moving == 0, **counts))
    totals.sort(key=lambda r: (r['seed'], VARIANTS.index(r['variant']), SUBSETS.index(r['subset']), MODES.index(r['mode'])))
    block_metrics.sort(key=lambda r: (r['seed'], r['block'], SUBSETS.index(r['subset']), r['variant'], MODES.index(r['mode'])))
    return totals, block_metrics


def matching_pairs(metrics, is_block=False):
    mapped = {}
    by_base = dict()
    for row in metrics:
        base = (row['seed'], row['subset'], row['block'] if is_block else None)
        mapped[(*base, row['variant'], row['mode'])] = row
        by_base.setdefault(base, None)
    results = []
    for seed, subset, block in by_base:
        if subset not in {'other', 'all'}:
            continue
        for name, v1, m1, v0, m0 in PAIRINGS:
            left = mapped[seed, subset, block, v1, m1]
            right = mapped[seed, subset, block, v0, m0]
            if (left['frames'], left['gt_moving_points'], left['n_gt_valid']) != (
                    right['frames'], right['gt_moving_points'], right['n_gt_valid']):
                raise ValueError('Paired comparison has different point denominators')
            delta = left['point_moving_iou'] - right['point_moving_iou']
            row = dict(seed=seed, subset=subset, comparison=name, left_variant=v1, left_mode=m1,
                       right_variant=v0, right_mode=m0, frames=left['frames'], gt_moving_points=left['gt_moving_points'],
                       delta_iou_pp=100*delta, delta_tp=left['tp_moving']-right['tp_moving'],
                       delta_fp=left['fp_moving']-right['fp_moving'],
                       delta_fn=left['fn_moving']-right['fn_moving'],
                       left_iou=left['point_moving_iou'], right_iou=right['point_moving_iou'])
            if is_block:
                row.update(block=block, no_moving_gt=left['no_moving_gt'],
                           direction='positive' if delta > 0 else 'negative' if delta < 0 else 'zero')
            results.append(row)
    return results


def block_signs(pairs, block_metrics):
    groups = {}
    for row in pairs:
        if row['comparison'] == 'masking':
            continue
        key = tuple(row[k] for k in ('seed', 'subset', 'comparison', 'left_variant', 'left_mode', 'right_variant', 'right_mode'))
        groups.setdefault(key, []).append(row)
    out = []
    for (seed, subset, comparison, v1, m1, v0, m0), rows in groups.items():
        moving = [row for row in rows if not row['no_moving_gt']]
        positive = sorted((r for r in moving if r['direction'] == 'positive'), key=lambda r: -r['delta_iou_pp'])
        top = {r['block'] for r in positive[:3]}
        retained = [r for r in block_metrics if r['seed'] == seed and r['subset'] == subset and r['block'] not in top]
        if retained:
            a = pool([r for r in retained if (r['variant'], r['mode']) == (v1, m1)])
            b = pool([r for r in retained if (r['variant'], r['mode']) == (v0, m0)])
            sensitivity = 100*(a['point_moving_iou']-b['point_moving_iou'])
        else:
            sensitivity = None
        out.append(dict(seed=seed, subset=subset, comparison=comparison, left_variant=v1, n_blocks=len(rows),
                        n_without_moving_gt=len(rows)-len(moving),
                        positive=sum(r['direction'] == 'positive' for r in rows),
                        zero=sum(r['direction'] == 'zero' for r in rows),
                        negative=sum(r['direction'] == 'negative' for r in rows),
                        moving_blocks=len(moving), moving_positive=len(positive),
                        moving_zero=sum(r['direction'] == 'zero' for r in moving),
                        moving_negative=sum(r['direction'] == 'negative' for r in moving),
                        removed_positive_blocks=','.join(sorted(top)),
                        delta_iou_without_top_three_positive_blocks_pp=sensitivity))
    return out


def fmt(value, percent=False):
    if value is None:
        return '–'
    return f'{100*value:.2f} %' if percent else f'{value:+.2f}'


def pair_lines(rows):
    heading = ('| Seed | Menge | Vergleich | Variante | Δ IoU in Prozentpunkten | Δ TP | Δ FP |',
               '|---:|---|---|---|---:|---:|---:|')
    names = {'architecture': '8×64 minus 4×32, korrekte History',
             'matching_history': 'korrekt minus fremd', 'masking': 'korrekt minus maskiert'}
    return [*heading, *[
        f'| {r["seed"]} | {r["subset"]} | {names[r["comparison"]]} | '
        f'{r["left_variant"] if r["comparison"] != "architecture" else "beide"} | '
        f'{fmt(r["delta_iou_pp"])} | {r["delta_tp"]:+,} | {r["delta_fp"]:+,} |' for r in rows]]


def evaluate_summaries(root, output, seed_directories, final):
    frame_manifest = load_json(root/'frame_donor_manifest.json')
    protocol = load_json(root/'protocol.json')
    frames, ap, inst = [], {}, []
    for directory in seed_directories:
        info = load_json(directory/'evaluation.json')
        seed = info['seed']
        rows = read_frames(directory/'frame_metriken.csv')
        expected = {(variant, mode, f) for variant in VARIANTS for mode in MODES for f in info['evaluated_frames']}
        if len(rows) != len(expected) or {(r['variant'], r['mode'], r['frame']) for r in rows} != expected:
            raise ValueError(f'Seed {seed} frame coverage incomplete')
        if not protocol['smoke'] and info['evaluated_frames'] != [r['current_frame'] for r in frame_manifest['rows']]:
            raise ValueError(f'Seed {seed} differs from the frozen frames')
        frames.extend(rows)
        ap[str(seed)] = info['pooled_ap']
        with (directory/'instanz_metriken.csv').open() as handle:
            inst.extend(csv.DictReader(handle))
    totals, blocks = build_tables(frames, ap)
    paired, paired_blocks = matching_pairs(totals), matching_pairs(blocks, is_block=True)
    signs = block_signs(paired_blocks, blocks)
    for name, rows in (('haupttabelle.csv', totals), ('blockmetriken.csv', blocks), ('gepaarte_vergleiche.csv', paired),
                       ('blockvergleiche.csv', paired_blocks), ('block_zeichen.csv', signs)):
        write_rows(output/name, rows)
    if final:
        write_rows(output/'frame_metriken.csv', frames)
        write_rows(output/'instanz_metriken.csv', inst)
    primary = [r for r in paired if r['subset'] == 'other' and
               (r['comparison'] == 'architecture' or (r['comparison'], r['left_variant']) == ('matching_history', VARIANTS[1]))]
    grouped = {kind: [r for r in primary if r['comparison'] == kind] for kind in ('architecture', 'matching_history')}
    lines = ['# Validierung C-4×32 und C-8×64 auf Sequenz 08' if final else '# Zwischenauswertung Seed 42', '']
    if protocol['smoke']:
        lines += ['Technischer Probelauf mit reduziertem Budget und reduzierter Framezahl.', '']
    for kind, title in (('architecture', 'Architekturgewinn mit echter History'),
                        ('matching_history', 'Nutzen passender History in C-8×64')):
        rows = grouped[kind]
        if not rows:
            continue
        text = ', '.join(f'Seed {r["seed"]} {fmt(r["delta_iou_pp"])} Prozentpunkte' for r in rows)
        directions = {np.sign(r['delta_iou_pp']) for r in rows}
        finding = (' Die Seeds zeigen unterschiedliche Richtungen.' if len(directions) > 1 else
                   (' In beiden Seeds positiv.' if final and directions == {1} else ''))
        lines += [f'**{title} auf den zusätzlichen Frames.** {text}.{finding}', '']
    if final and not protocol['smoke']:
        supported = len(primary) == 4 and all(r['delta_iou_pp'] > 0 for r in primary)
        lines += [f'**Entscheidung.** {"Die Ergebnisse stützen C-8×64 als Kandidaten für den nächsten Residual-Zusatznutzenversuch." if supported else "Die beiden Hauptvorteile sind über die Seeds noch nicht gemeinsam bestätigt."} '
                  'Die Evidenz stammt aus zwei Trainingsseeds und derselben Validierungssequenz.', '']
    lines += ['## Haupttabelle', '',
              'IoU und AP sind über Punkte gepoolt. Identische Float32-Margins werden bei der AP gemeinsam ausgewertet. '
              'Pro Pixel werden die exakten Moving- und Static-Punktzahlen als Gewichte verwendet.', '',
              '| Seed | Variante | Menge | History | Frames | TP / FP / FN | IoU | Precision | Recall | AP |',
              '|---:|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in totals:
        lines.append(f'| {r["seed"]} | {r["variant"]} | {r["subset"]} | {r["mode"]} | {r["frames"]} | '
                     f'{r["tp_moving"]:,} / {r["fp_moving"]:,} / {r["fn_moving"]:,} | '
                     + ' | '.join(fmt(r[k], True) for k in ('point_moving_iou', 'point_moving_precision',
                                                           'point_moving_recall', 'average_precision'))+' |')
    lines += ['', '## Gepaarte Unterschiede', '', *pair_lines(paired), '', '## Zeitblöcke', '',
              'Die Blöcke von 100 ursprünglichen Frame-IDs wurden vor Inferenz eingefroren. Im primären Split bleiben '
              'die übrigen Frames innerhalb der ursprünglichen Blockgrenzen. Blöcke ohne bewegte Ground Truth sind in '
              'den CSVs gekennzeichnet. Die folgende Tabelle zählt die Richtung in Blöcken mit bewegter Ground Truth. '
              'Die letzte Spalte berechnet die gepoolte Differenz erneut, nachdem in beiden Armen dieselben bis zu drei '
              'Blöcke mit der größten positiven Block-IoU-Differenz entfernt wurden.', '',
              '| Seed | Menge | Vergleich | Variante | + / 0 / − | Blöcke ohne Moving-GT | Pooled Δ nach Weglassen, pp |',
              '|---:|---|---|---|---:|---:|---:|']
    for s in signs:
        lines.append(f'| {s["seed"]} | {s["subset"]} | {s["comparison"]} | {s["left_variant"]} | '
                     f'{s["moving_positive"]} / {s["moving_zero"]} / {s["moving_negative"]} | '
                     f'{s["n_without_moving_gt"]} | {fmt(s["delta_iou_without_top_three_positive_blocks_pp"])} |')
    for s in signs:
        if s['subset'] != 'other' or (s['comparison'] == 'matching_history' and s['left_variant'] != VARIANTS[1]):
            continue
        match = next(r for r in primary if r['seed'] == s['seed'] and r['comparison'] == s['comparison'])
        reduced = s['delta_iou_without_top_three_positive_blocks_pp']
        if match['delta_iou_pp'] > 0 and reduced is not None and reduced <= 0:
            lines += ['', f'Der positive Gesamteffekt bei Seed {s["seed"]} für {s["comparison"]} verschwindet ohne die '
                      f'Blöcke ab {s["removed_positive_blocks"]}. Der Gewinn konzentriert sich in diesem Sinn auf wenige Blöcke.']
    lines += ['', '## Ursprüngliche Diagnoseinstanzen', '',
              '| Clip / Instanz | Seed | C-4×32 Recall | C-8×64 Recall |', '|---|---:|---:|---:|']
    for clip, instance in DIAGNOSTICS:
        for seed in sorted({r['seed'] for r in totals}):
            vals = []
            for variant in VARIANTS:
                rows = [r for r in inst if r['clip'] == clip and int(r['instance']) == instance and
                        int(r['seed']) == seed and r['variant'] == variant and r['mode'] == 'full']
                n = sum(int(r['points']) for r in rows)
                tp = sum(int(r['tp']) for r in rows)
                vals.append(f'{fmt(tp/n, True)} ({tp:,}/{n:,})' if n else '–')
            lines.append(f'| {clip} / {instance} | {seed} | {vals[0]} | {vals[1]} |')
    additional = [r for r in frame_manifest['rows'] if r['subset'] == 'other']
    limits = min(r['donor_current_gap_frames'] for r in additional), max(r['donor_current_gap_frames'] for r in additional)
    lines += ['', '## Protokoll und Wiederholung', '',
              f'Auswertbare Frames {len(frame_manifest["rows"])}. Übersprungen {len(frame_manifest["skipped_frames"])}. '
              'IDs und Gründe stehen im Manifest. Die 48 alten Donoren bleiben erhalten. Für weitere Frames wird die '
              'sortierte Liste auswertbarer Currents zyklisch um die halbe Listenlänge verschoben. Dadurch liegen die '
              f'Donor-Currents {limits[0]}–{limits[1]} Frames entfernt. Der frühere Donor-Scan wird auf seinen eigenen '
              'Current ego-kompensiert und ersetzt die History des Ziel-Current bei unverändertem nominalen Offset 8. '
              'Alle Frames mit echter bzw. fremder History haben belegte History. Belegung und Current-Überdeckung stehen '
              'pro Frame in der CSV und als Median in der Haupttabelle.', '',
              'Die Diagnoseframes wurden vor der erweiterten Seed-42-Auswertung gegen den gespeicherten neuen Vergleich '
              'geprüft. Alle drei Bedingungen verwenden direkte LMNet-Punktrückprojektion und Argmax mit statischer '
              'Klasse bei Gleichstand. Die restlichen Frames liegen in derselben Sequenz, teils unmittelbar neben den '
              'Diagnoseclips.', '']
    for directory in seed_directories:
        evidence = load_json(directory/'evaluation.json')
        if evidence['seed'] == 42:
            maximum = evidence['n_diagnostic_frames'] * len(VARIANTS) * len(MODES)
            lines.append(f'- Seed 42 · exakt reproduzierte Frame-Bedingungen {evidence["diagnostic_count_checks"]}/{maximum}.')
        else:
            lines.append('- Seed 43 · 300 Updates, archivierte Batchfolge, Modellseed 43 und Trainings-RNG-Reset 10043. '
                         'Strict Reload und Logit-Abweichungen stehen in `seed_43/evaluation.json`. Spätere Encoderblöcke '
                         'entfallen bei 8×64, wodurch sich auch der Dropout-RNG-Verbrauch unterscheidet.')
    lines += ['', 'Startbefehle der Arbeitsschritte aus dem Protokoll', '']
    for command in protocol['commands'].values():
        lines += ['```sh', command, '```', '']
    name = 'Validierung_C_4x32_8x64_Sequenz08.md' if final else 'Zwischenauswertung_Seed42.md'
    (output/name).write_text('\n'.join(lines)+'\n', encoding='utf-8')
    write_json(output/'analyse_status.json', dict(seeds=sorted(ap), final=final,
                                                  primary_comparisons=primary, no_training=True))
