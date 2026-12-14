"""Export, visualize and interpret the three Sequence 08 tests."""

import argparse
from contextlib import closing
import csv
import gzip
import json
from pathlib import Path
import sqlite3
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_residual_temporal_mos import save_csv
from residual_temporal_seq08_counts import (CAUSES, CLASSES, DISTANCES, GROUPS, OVERLAPS,
                                           RADII, STRATA, TARGETS, TRANSITIONS)


MODEL_COLORS = {'A': '#006b99', 'C': '#a45418'}
GROUP_LABELS = ('Gering', 'Mittel', 'Hoch', 'Fehlend')
CAUSE_LABELS = ('Current gefiltert', 'Anderer Current-Gewinner', 'History ungefiltert leer',
                'History gefiltert', 'Sonstiges')
DISTANCE_LABELS = ('1', '2', '3–4', '5–8', '9–16', 'Nur gültig', 'Kein gültiger')
TARGET_LABELS = ('Alle ohne zuordenbares Residual', 'Ursache 3 · Ungefilterte History im Pixel leer')


def fraction(num, den):
    return 100 * num / den if den else 'NA'


def as_number(value):
    return np.nan if value == 'NA' else value


def transition_metrics(counts):
    row = {key: int(count) for key, count in zip(TRANSITIONS, counts)}
    nn, np_, pn, pp, ff, ft, tf, tt = map(int, counts)
    m, s = ff + ft + tf + tt, nn + np_ + pn + pp
    row.update(n_moving=m, n_static=s, delta_recall_pp=fraction(ft-tf, m), delta_fpr_pp=fraction(np_-pn, s),
               moving_gain_pct=fraction(ft, m), moving_loss_pct=fraction(tf, m),
               new_fp_pct=fraction(np_, s), corrected_fp_pct=fraction(pn, s))
    for mode, tp, fp, fn, tn in (('mask_history', tf+tt, pn+pp, ff+ft, nn+np_),
                                  ('full', ft+tt, np_+pp, ff+tf, nn+pn)):
        row.update({mode+'_'+key: value for key, value in
                    dict(tp=tp, fp=fp, fn=fn, tn=tn, recall_pct=fraction(tp, m), fpr_pct=fraction(fp, s),
                         precision_pct=fraction(tp, tp+fp), moving_iou_pct=fraction(tp, tp+fp+fn)).items()})
    for i, key in enumerate(TRANSITIONS):
        row[key+'_pct'] = fraction(row[key], s if i < 4 else m)
    return row


def coverage_rows(coverage, overlaps):
    for family, names, matrix in (('gruppe', STRATA, coverage), ('ueberlappendes_merkmal', OVERLAPS, overlaps)):
        for i, (name, counts) in enumerate(zip(names, matrix)):
            if family == 'gruppe' and i >= 6:
                scope = 'ursache'
            else:
                scope = family
            missing_only = scope == 'ursache' or scope == 'ueberlappendes_merkmal' and i not in (4, 5)
            for label, count, total, missing in zip(CLASSES, counts, coverage[0], coverage[5]):
                yield dict(scope=scope, stratum=name, gt=label, count=int(count), n_gt_visible=int(total),
                           n_gt_missing=int(missing), pct_of_gt=fraction(int(count), int(total)),
                           pct_of_missing=fraction(int(count), int(missing)) if missing_only else 'NA')


def cumulative_rows(cumulative, coverage):
    for target, matrix, denominators in zip(TARGETS, cumulative, coverage[[5, 8]]):
        for radius, (n_valid, n_strong) in zip(RADII, matrix):
            for label, valid, strong, den in zip(CLASSES, n_valid, n_strong, denominators):
                yield dict(target=target, radius_px=radius, gt=label, n_target=int(den), n_valid_neighbor=int(valid),
                           n_high_neighbor=int(strong), pct_valid_neighbor=fraction(int(valid), int(den)),
                           pct_high_neighbor=fraction(int(strong), int(den)))


def export_frames(output, records):
    transition_columns = tuple(transition_metrics((0,) * 8))
    header = ['frame', 'history_frame', 'table', 'stratum', 'target', 'model', 'gt', 'condition', 'count',
              'n_gt_visible', 'n_gt_missing', 'pct_of_gt', 'pct_of_missing',
              'n_target', 'n_valid_neighbor', 'n_high_neighbor', 'pct_valid_neighbor', 'pct_high_neighbor',
              *transition_columns, 'tp_moving', 'fp_moving', 'fn_moving', 'tn_static', 'n_gt_valid']
    with gzip.open(output/'frame_counts.csv.gz', 'wt', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=header, extrasaction='ignore', restval='NA')
        writer.writeheader()
        for frame, raw in records.items():
            base = dict(frame=frame, history_frame=frame-8)
            coverage = np.asarray(raw['coverage'])
            for row in coverage_rows(coverage, raw['overlaps']):
                writer.writerow(dict(base, table='coverage_'+row['scope'], **row))
            for name in ('empty', 'ignored'):
                writer.writerow(dict(base, table='pixel_support', stratum=name, count=raw[name]))
            for arm, values in raw['paired'].items():
                for stratum, counts in zip(STRATA, values):
                    writer.writerow(dict(base, table='transitions', stratum=stratum, model=arm,
                                         **transition_metrics(counts)))
                for condition, tally in raw['points'][arm].items():
                    writer.writerow(dict(base, table='point_benchmark', model=arm, condition=condition, **tally))
            for k, target in enumerate(TARGETS):
                for j, distance in enumerate(DISTANCES):
                    static, moving = raw['disjoint'][k][j]
                    writer.writerow(dict(base, table='neighbor_counts', stratum=distance,
                                         target=target, n_static=static, n_moving=moving))
                    for arm, values in raw['neighbors'].items():
                        writer.writerow(dict(base, table='neighbor_transitions', model=arm, stratum=distance,
                                             target=target, **transition_metrics(values[k][j])))
            for row in cumulative_rows(raw['cumulative'], coverage):
                writer.writerow(dict(base, table='neighbor_cumulative', stratum=row['radius_px'], **row))


def pooled_data(records):
    rows = list(records.values())
    return {key: sum(np.asarray(row[key]) for row in rows) for key in ('coverage', 'overlaps', 'cumulative',
                                                                      'disjoint')} | {
        key: {arm: sum(np.asarray(row[key][arm]) for row in rows) for arm in rows[0][key]}
        for key in ('paired', 'neighbors')}


def save_figures(output, pooled, paired, neighbors):
    root = output/'figures'
    root.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.3), layout='constrained')
    coverage = pooled['coverage']
    for ax, values, names, colors, den, title in (
        (axes[0], coverage[2:6], GROUP_LABELS, ('#8fbad2', '#4b83a3', '#183e58', '#d2bdab'),
         coverage[0], 'Residualabdeckung je Ground Truth'),
        (axes[1], coverage[6:], CAUSE_LABELS, ('#bc9769', '#815925', '#54458c', '#947fb8', '#777777'),
         coverage[5], 'Ursachen innerhalb der fehlenden Vergleiche')):
        left = np.zeros(2)
        for counts, name, color in zip(values, names, colors):
            widths = 100 * counts / np.where(den, den, 1)
            bars = ax.barh([0, 1], widths, left=left, color=color, label=name)
            for bar, width, start in zip(bars, widths, left):
                if width >= 8:
                    ax.text(start+width/2, bar.get_y()+bar.get_height()/2, f'{width:.1f} %',
                            ha='center', va='center', fontsize=9,
                            color='white' if color in ('#183e58', '#54458c', '#4b83a3') else 'black')
            left += widths
        ax.set(yticks=[0, 1], yticklabels=[f'{label} (N={n:,})' for label, n in zip(CLASSES, den)],
               xlim=(0, 100), xlabel='Anteil [%]', title=title)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=9)
    fig.savefig(root/'test1_residualabdeckung.png', dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6), layout='constrained', sharex=True)
    x = np.arange(len(GROUPS))
    for arm, table in paired.items():
        rows = [table[key] for key in GROUPS]
        for k, (metric, delta) in enumerate((('recall', 'delta_recall_pp'), ('fpr', 'delta_fpr_pp'))):
            for mode, linestyle in (('full', '-'), ('mask_history', '--')):
                axes[0, k].plot(x, [as_number(row[f'{mode}_{metric}_pct']) for row in rows], linestyle,
                                color=MODEL_COLORS[arm], marker='o', label=f'{arm} · {mode}')
            axes[1, k].plot(x, [as_number(row[delta]) for row in rows], '-o', color=MODEL_COLORS[arm], label=arm)
    for k, name in enumerate(('Recall Moving', 'FPR Static')):
        axes[0, k].set(ylabel='Rate [%]', title=name)
        axes[1, k].set(ylabel='Korrekt minus maskiert [pp]', xticks=x, xticklabels=GROUP_LABELS)
        axes[1, k].axhline(0, color='#6b6b6b', linewidth=0.8)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.savefig(root/'test2_history_wechsel.png', dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8), layout='constrained')
    x = np.arange(len(DISTANCES))
    for i, (target, title) in enumerate(zip(TARGETS, TARGET_LABELS)):
        for j, (metric, class_id, label) in enumerate((('delta_recall_pp', 1, 'ΔRecall Moving'),
                                                      ('delta_fpr_pp', 0, 'ΔFPR Static'))):
            ax = axes[i, j]
            for arm, table in neighbors.items():
                ax.plot(x, [as_number(table[target][key][metric]) for key in DISTANCES], '-o',
                        color=MODEL_COLORS[arm], label=arm)
            ax.axhline(0, color='#6b6b6b', linewidth=0.8)
            ticks = [f'{label}\nN={n:,}' for label, n in
                     zip(DISTANCE_LABELS, pooled['disjoint'][i, :, class_id])]
            ax.set(xticks=x, xticklabels=ticks, ylabel=f'{label} [pp]', title=title)
            ax.tick_params(axis='x', labelsize=8)
            ax.set_xlabel('Distanz in Pixeln · die letzten zwei Gruppen haben kein starkes Residual bis 16 px')
    axes[0, 0].legend(frameon=False)
    fig.savefig(root/'test3_nachbarschaft.png', dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), layout='constrained', sharey=True)
    rows = list(cumulative_rows(pooled['cumulative'], coverage))
    for ax, target, title in zip(axes, TARGETS, TARGET_LABELS):
        for label, color in zip(CLASSES, ('#55595e', '#237b78')):
            select = [row for row in rows if row['target'] == target and row['gt'] == label]
            ax.plot(RADII, [as_number(row['pct_high_neighbor']) for row in select], 'o-', color=color,
                    label=f'{label} (N={select[0]["n_target"]:,})')
        ax.set(title=title, xticks=RADII, ylim=(0, 101), xlabel='Radius [px]')
        ax.legend(frameon=False)
    axes[0].set_ylabel('Mindestens ein starkes Residual [%]')
    fig.savefig(root/'test3_kumulative_abdeckung.png', dpi=190)
    plt.close(fig)


def count(v):
    return f'{v:,}'.replace(',', '.')


def pct(v, digits=2):
    return 'NA' if v == 'NA' else f'{v:.{digits}f}'.replace('.', ',')


def band_text(table, metric):
    return ' / '.join(pct(table[d][metric]) for d in DISTANCES)


def analysis_markdown(output, pooled, paired, neighbors, manifest):
    c = pooled['coverage']
    arms = tuple(paired)
    spatial = pooled['disjoint']
    lines = ['# Range-Residuals und History auf Sequenz 08',
             '',
             f'**Test 1.** Ein zuordenbares Residual fehlt bei **{pct(fraction(c[5, 1], c[0, 1]))} %** '
             f'der bewegten und **{pct(fraction(c[5, 0], c[0, 0]))} %** der statischen sichtbaren Pixel. '
             f'Davon entfallen {count(c[8, 1])} bewegte und {count(c[8, 0])} statische Pixel auf Ursache 3.',
             '',
             '**Test 2.** Korrekte gegenüber maskierter History, jeweils ΔRecall und ΔFPR in Prozentpunkten. '
             + ' '.join(f'**{arm}** insgesamt {pct(paired[arm]["gesamt"]["delta_recall_pp"])} / '
                        f'{pct(paired[arm]["gesamt"]["delta_fpr_pp"])} pp, ohne zuordenbares Residual '
                        f'{pct(paired[arm]["fehlend"]["delta_recall_pp"])} / '
                        f'{pct(paired[arm]["fehlend"]["delta_fpr_pp"])} pp.' for arm in arms),
             '',
             '**Test 3.** Die nachstehenden Endpunkte vergleichen Abstand 1 mit der Gruppe ohne gültigen Nachbarn '
             'bis 16 Pixel für alle fehlenden Vergleiche. '
             + ' '.join(f'Bei **{arm}** beträgt ΔRecall {pct(neighbors[arm]["fehlend"]["1"]["delta_recall_pp"])} '
                        f'gegenüber {pct(neighbors[arm]["fehlend"]["kein_gueltiges_bis_16"]["delta_recall_pp"])} pp, '
                        f'ΔFPR {pct(neighbors[arm]["fehlend"]["1"]["delta_fpr_pp"])} '
                        f'gegenüber {pct(neighbors[arm]["fehlend"]["kein_gueltiges_bis_16"]["delta_fpr_pp"])} pp.'
                        for arm in arms), '']
    if manifest['result']['state'] != 'COMPLETED':
        lines += [f'**Einschränkung.** Laufstatus `{manifest["result"]["state"]}`. '
                  'Details zum Checkpoint- und Benchmark-Abgleich stehen im Validierungsbericht.', '']
    lines += ['## Aufbau und Nenner', '',
              'SemanticKITTI 08, 000008–004070, LMNet 64×2048 und Offset 8. '
              'A verwendet den direkten Delta-Kopf, C den Decoder mit zeitlichem Skip. '
              'Beide Modelle stammen aus Epoche 50. Die Modelle erhalten ihre archivierten Eingaben. '
              'Die History-Intervention nullt ausschließlich die normalisierten History-Features und deren Belegung.',
              '',
              'Das Residual vergleicht metrische Entfernungen des Current und der ego-kompensierten History '
              'am gleichen Pixel. Der MF-MOS-Pfad filtert beide Rohpunktwolken vor der Pixelbelegung '
              'auf 2 < Range < 50 m. Die Modellprojektion verarbeitet die volle positive Range. '
              'Der Quotient abs(r_current − r_history) / max(r_current, 1e-6) geht ohne visuelles Clipping ein. '
              'Ein zuordenbares Residual erfordert zwei gefilterte Messungen und denselben Current-Gewinner. '
              'Abweichende History-Gewinner werden getrennt gezählt. Der Wert null ist bei einem gültigen '
              'Vergleich gering. Ungültige Nullfüllung zählt als fehlend.',
              '',
              'Die festen Grenzen aus dem Pilot sind 0.004103800747543573 (gering, inklusive) und '
              '0.21650098264217377 (hoch, inklusive). Der mittlere Bereich liegt strikt dazwischen. '
              'Die Hauptanalyse zählt jedes sichtbare, gültig gelabelte Current-Pixel einmal. '
              f'Ausgeschlossen sind {count(sum_empty(output, "empty"))} leere und '
              f'{count(sum_empty(output, "ignored"))} ignorierte Pixel. Gepoolte Raten verwenden gepoolte Zähler. '
              'Die separate Benchmark-Kontrolle projiziert direkt auf gültige Originalpunkte zurück.',
              '',
              '## Test 1 · Residualabdeckung', '',
              '| Gruppe | Moving | Anteil Moving | Static | Anteil Static |',
              '|---|---:|---:|---:|---:|']
    for key, n in zip(('Gesamt', *GROUP_LABELS), c[[0, 2, 3, 4, 5]]):
        lines.append(f'| {key} | {count(n[1])} | {pct(fraction(n[1], c[0, 1]))} % | '
                     f'{count(n[0])} | {pct(fraction(n[0], c[0, 0]))} % |')
    lines += ['', '| Ursache | Moving | Anteil an fehlenden Moving | Static | Anteil an fehlenden Static |',
              '|---|---:|---:|---:|---:|']
    for key, n in zip(CAUSE_LABELS, c[6:]):
        lines.append(f'| {key} | {count(n[1])} | {pct(fraction(n[1], c[5, 1]))} % | '
                     f'{count(n[0])} | {pct(fraction(n[0], c[5, 0]))} % |')
    o = pooled['overlaps']
    lines += ['', f'Bei {count(o[4, 1])} bewegten und {count(o[4, 0])} statischen sichtbaren Pixeln '
              'unterscheiden sich die History-Gewinner der beiden Projektionen bei beidseitiger History-Belegung. '
              f'Davon haben {count(o[5, 1])} beziehungsweise {count(o[5, 0])} ein zuordenbares Residual. '
              'Die disjunkten Ursachen stehen in Prioritätsreihenfolge. Überlappende Merkmale stehen separat in der CSV. '
              f'Ungeklärt bleiben {count(int(c[10].sum()))} Pixel. Die CSV zählt bei diesen Fällen zusätzlich, '
              'ob beide gefilterten Messungen vorliegen und ob eine gefilterte History ohne Rohbelegung vorliegt.',
              '', '![Residualabdeckung und Ursachen](figures/test1_residualabdeckung.png)', '',
              '## Test 2 · History-Wechsel und Hypothesen', '',
              '| Modell | Residualgruppe | N Moving | FN→TP | TP→FN | ΔRecall [pp] | N Static | TN→FP | FP→TN | ΔFPR [pp] |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm, table in paired.items():
        for key in ('gesamt', *GROUPS, 'history_ungefiltert_leer'):
            r = table[key]
            vals = [count(r[k]) if 'pp' not in k else pct(r[k]) for k in
                    ('n_moving', 'fn_tp', 'tp_fn', 'delta_recall_pp', 'n_static', 'tn_fp', 'fp_tn', 'delta_fpr_pp')]
            lines.append('| '+' | '.join((arm, key, *vals))+' |')
    lines += ['', '![Recall und FPR für beide Bedingungen](figures/test2_history_wechsel.png)', '']
    lines += ['| Modell | History | TP | FP | FN | Moving IoU | Precision | Recall | FPR Static |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm, table in paired.items():
        total = table['gesamt']
        for mode, name in (('full', 'korrekt'), ('mask_history', 'maskiert')):
            counts = [count(total[mode+'_'+k]) for k in ('tp', 'fp', 'fn')]
            rates = [pct(total[mode+'_'+k])+' %'
                     for k in ('moving_iou_pct', 'precision_pct', 'recall_pct', 'fpr_pct')]
            lines.append('| '+' | '.join((arm, name, *counts, *rates))+' |')
    lines.append('')
    for arm, table in paired.items():
        l, h, m, raw, v, t = (table[key] for key in ('gering', 'hoch', 'fehlend', 'history_ungefiltert_leer',
                                                     'gueltig', 'gesamt'))
        lines += [f'### Modell {arm}', '',
                  f'- **H1.** ΔRecall bei schwachem Residual ist '
                  f'{"positiv" if as_number(l["delta_recall_pp"]) > 0 else "nicht positiv"} '
                  f'({pct(l["delta_recall_pp"])} pp). {count(l["fn_tp"])} Verbesserungen stehen '
                  f'{count(l["tp_fn"])} Verschlechterungen gegenüber.',
                  f'- **H2.** Bei hohem Residual verschwinden {count(h["fp_tn"])} Fehlalarme. '
                  f'{count(h["tn_fp"])} kommen hinzu. ΔFPR beträgt {pct(h["delta_fpr_pp"])} pp.',
                  f'- **H3.** Mit korrekter History bleiben {count(h["fn_fn"] + h["tp_fn"])} von '
                  f'{count(h["n_moving"])} bewegten Pixeln mit hohem Residual unerkannt. '
                  f'{count(h["fn_fn"])} bleiben FN und {count(h["tp_fn"])} wechseln von TP zu FN. '
                  f'{count(h["full_tp"])} werden mit korrekter History erkannt.',
                  f'- **H4.** Bei geringem Residual entstehen {count(l["tn_fp"])} neue Fehlalarme '
                  f'({pct(l["new_fp_pct"], 3)} % aller statischen Pixel der Gruppe). '
                  f'{count(l["fp_tn"])} Fehlalarme verschwinden.',
                  f'- **H5.** ΔRecall ohne Vergleich beträgt {pct(m["delta_recall_pp"])} pp. '
                  f'In Ursache 3 sind es {pct(raw["delta_recall_pp"])} pp. '
                  f'{count(m["fn_tp"])} von {count(t["fn_tp"])} FN→TP-Wechseln insgesamt '
                  f'({pct(fraction(m["fn_tp"], t["fn_tp"]))} %) liegen ohne Vergleich.',
                  f'- **H6.** Bei Ursache 3 liegt die Rate neuer Fehlalarme bei {pct(raw["new_fp_pct"], 3)} % '
                  f'von {count(raw["n_static"])} statischen Pixeln. Bei gültigen Vergleichen sind es '
                  f'{pct(v["new_fp_pct"], 3)} % von {count(v["n_static"])}. ΔFPR beträgt '
                  f'{pct(raw["delta_fpr_pp"], 3)} pp beziehungsweise {pct(v["delta_fpr_pp"], 3)} pp.', '']
    lines += ['## Test 3 · Abstand zum nächsten starken Residual', '',
              'Die Nachbarsuche nutzt ausschließlich die Residualgeometrie. Azimut ist zyklisch. '
              'Vertikal endet das Fenster am Bildrand. Die Distanz ist das Maximum aus zyklischem horizontalem und '
              'vertikalem Abstand. Jedes Zielpixel zählt in genau eine Distanzgruppe. '
              'Ursache 3 ist eine Teilmenge und wird separat ausgewiesen. Kumulative Anteile überlappen.',
              '', '![Räumliche Nachbarschaft und Nettoeffekte](figures/test3_nachbarschaft.png)', '',
              '![Kumulative Abdeckung](figures/test3_kumulative_abdeckung.png)', '',
              'Reihenfolge der Werte in den folgenden Listen: 1, 2, 3–4, 5–8, 9–16 Pixel, '
              'nur gültiger Nachbar bis 16 Pixel, kein gültiger Nachbar bis 16 Pixel.', '']
    for i, target in enumerate(TARGETS):
        lines += [f'### {TARGET_LABELS[i]}', '',
                  'N Moving: '+ ' / '.join(count(n) for n in spatial[i, :, 1]) + '.',
                  'N Static: '+ ' / '.join(count(n) for n in spatial[i, :, 0]) + '.', '']
        for arm, table in neighbors.items():
            data = table[target]
            r1, rlast = data['1'], data['kein_gueltiges_bis_16']
            near = 'höher' if as_number(r1['delta_recall_pp']) > as_number(rlast['delta_recall_pp']) else 'gleich oder tiefer'
            fp = 'höher' if as_number(r1['new_fp_pct']) > as_number(rlast['new_fp_pct']) else 'gleich oder tiefer'
            ds = [as_number(data[d]['delta_recall_pp']) for d in DISTANCES[:5]]
            gradient = ('monoton fallend' if np.all(np.diff(ds) <= 0) else
                        'monoton steigend' if np.all(np.diff(ds) >= 0) else 'nicht monoton')
            lines += [f'- **{arm}** · ΔRecall {band_text(data, "delta_recall_pp")} pp. '
                      f'ΔFPR {band_text(data, "delta_fpr_pp")} pp. '
                      f'Rate neuer FP {band_text(data, "new_fp_pct")} %. '
                      f'Bei Abstand 1 liegt der Recall-Effekt {near} und die Rate neuer FP {fp} '
                      f'als in der Gruppe ohne gültigen Nachbarn. Über die fünf Distanzbänder '
                      f'mit starkem Nachbarn verläuft ΔRecall {gradient}.']
        lines.append('')
    lines += ['## Einordnung und nächster Prüfschritt', '',
              'Ein starkes Nachbarresidual kann zu einem anderen Objekt gehören. Die Pixelradien '
              'beschreiben geometrische Fenster im Rangeview. Aus ihnen lässt sich der intern genutzte '
              'Mechanismus der Cross-Attention nicht ableiten. Fehlende History-Belegung ist ein '
              'Messbefund. Verdeckung oder veränderte Abtastung wären mögliche Erklärungen.',
              '',
              'Diese Inferenzanalyse vergleicht vorhandene Modelle und eine History-Maskierung, die '
              'die Verteilung der Eingaben ändern kann. Ein trainierter Residualpfad ist nötig, um seinen '
              'Zusatznutzen oder einen Fusionsgewinn zu messen. Test 4 müsste Objektklassen, Instanzen, '
              'Größen und Entfernungen trennen. Test 5 müsste zeitliche Stabilität und die Dominanz einzelner '
              'Clips einschließlich der Pilotclips prüfen.',
              '',
              'Eine vertiefte Untersuchung fehlender Vergleiche ist naheliegend. '
              + ' '.join(f'{arm} gewinnt bei Ursache 3 {count(paired[arm]["history_ungefiltert_leer"]["fn_tp"])} '
                         f'bewegte Pixel und verliert {count(paired[arm]["history_ungefiltert_leer"]["tp_fn"])}. '
                         f'In derselben Gruppe entstehen {count(paired[arm]["history_ungefiltert_leer"]["tn_fp"])} '
                         f'Fehlalarme und {count(paired[arm]["history_ungefiltert_leer"]["fp_tn"])} verschwinden.'
                         for arm in arms),
              '', '[Validierung](validation_report.md) · [Test 1](residual_coverage.csv) · '
              '[Test 2](history_transitions.csv) · [Test 3](neighborhood_effects.csv) · '
              '[Kumulative Nachbarschaft](neighborhood_coverage.csv)', '']
    (output/'analysis_report.md').write_text('\n'.join(lines))


def sum_empty(output, column):
    with closing(sqlite3.connect(output/'frame_counts.sqlite')) as connection:
        return int(connection.execute('SELECT SUM(json_extract(data, ?)) FROM frames', (f'$.{column}',)).fetchone()[0])


def validation_markdown(output, manifest, benchmark):
    frame_info = json.loads((output/'frame_manifest.json').read_text())
    with (output/'pilot_regression.csv').open() as stream:
        pilots = list(csv.DictReader(stream))
    archive = json.loads((output/'pilot_archive_comparison.json').read_text())
    flips = [row for frame in archive.values() for row in frame.values()]
    state = manifest['result']['state']
    lines = ['# Validierung der Sequenzanalyse', '', f'Laufstatus **{state}**. '
             f'{manifest["result"]["frame_count"]} von 4.063 Current-IDs sind enthalten. '
             'Die Pilotframes stehen genau einmal in den Ergebnissen. '
             f'Das archivierte Frame-/History-Manifest stimmt überein: {frame_info["archive_agrees"]}.', '',
             'Synthetische Prüfungen umfassen Projektion, Ego-Kompensation, exakte Range-Grenzen, gültige und '
             'ungültige Null, die Ursachenpriorität, alle acht Übergänge, den zyklischen Azimut, beide vertikalen '
             'Grenzen und die fünf exakten Radien. Auf jedem Frame wurden Ursachen- und Gruppensummen, '
             'Konfusionsmatrizen, Nettoeffekte, Distanzsummen und kumulative Zähler geprüft.', '',
             '| Pilotanker | Soll | Ist | Differenz | Zulässige Differenz |', '|---|---:|---:|---:|---:|']
    for row in pilots:
        lines.append(f'| {row["check"]} | {row["expected"]} | {row["actual"]} | {row["difference"]} | '
                     f'{row["tolerance"]} |')
    lines += ['', 'Die Modelle wurden mit den SHA-256-identischen Checkpoints aus Schritt 1 strikt geladen. '
              'Die normalisierten Eingaben der rekonstruierten Modellprojektion wurden frameweise gegen den '
              'Benchmark-Einstieg geprüft. An den fünf Zentralframes wurde die Modellinferenz vor und nach '
              'der separaten Residualberechnung verglichen. [Logit-Prüfung](pilot_logit_check.json)', '',
              'Auf den 35 Pilotframes stimmen Geometrie, Gewinner und Labels mit den archivierten NPZs überein. '
              f'Auf GT-gültigen Pixeln änderten sich zwischen den GPU-Läufen {sum(r["labeled_flips"] for r in flips)} '
              f'Entscheidungen über beide Modelle und Bedingungen. Die größte absolute Logitmarge an einem '
              f'Wechselpixel beträgt {max((r["max_abs_margin_at_flip"] for r in flips), default=0):.6g}. '
              'Die beiden FP-Anker in 002530 erlauben je ein Pixel Differenz, '
              'sofern der pixelgenaue Vergleich einen Wechsel nahe der Entscheidungsgrenze findet. '
              'Die Auswertung verwendet die neu berechneten Zähler. '
              '[Archivierter Pixelabgleich](pilot_archive_comparison.json)', '',
              '## Direkte Rückprojektion auf Originalpunkte', '',
              '| Modell | History | Zähler | Soll | Ist | Ist−Soll | Frames mit Abweichung | Max. Betrag pro Frame | '
              'Summe absoluter Frame-Differenzen |', '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for row in benchmark:
        lines.append('| '+' | '.join(str(row[key]) for key in ('model', 'condition', 'metric', 'expected', 'actual',
                      'difference', 'frames_with_difference', 'max_absolute_frame_difference',
                      'sum_absolute_frame_difference'))+' |')
    flagged = manifest['result']['point_validation_issues']
    lines += ['', 'Abklärungsschwellen für kleine numerische Abweichungen sind max(10 Punkte, 0,01 % des '
              'Referenzzählers) gepoolt und 15 Punkte je Frame. Der Nenner gültiger Originalpunkte muss exakt '
              'reproduziert werden.',
              f'{len(flagged)} Zähler überschreiten die Prüfkriterien. Die Tabelle weist auch Abweichungen darunter aus.',
              '', '[Maschinenlesbarer Benchmark-Abgleich](benchmark_validation.csv) · '
              '[Laufmanifest](run_manifest.json) · [Frame-Manifest](frame_manifest.json)', '']
    (output/'validation_report.md').write_text('\n'.join(lines))


def render_results(output, records, manifest, benchmark):
    pooled = pooled_data(records)
    paired = {arm: {key: transition_metrics(values) for key, values in zip(STRATA, matrix)}
              for arm, matrix in pooled['paired'].items()}
    neighbors = {arm: {target: {key: transition_metrics(values) for key, values in zip(DISTANCES, matrix)}
                       for target, matrix in zip(TARGETS, matrices)}
                 for arm, matrices in pooled['neighbors'].items()}
    save_csv(output/'residual_coverage.csv', list(coverage_rows(pooled['coverage'], pooled['overlaps'])))
    save_csv(output/'history_transitions.csv', [dict(model=arm, stratum=key, **metrics)
                                               for arm, table in paired.items() for key, metrics in table.items()])
    save_csv(output/'neighborhood_effects.csv', [dict(model=arm, target=target, distance_px=key, **metrics)
                                                for arm, targets in neighbors.items() for target, groups in targets.items()
                                                for key, metrics in groups.items()])
    save_csv(output/'neighborhood_coverage.csv', list(cumulative_rows(pooled['cumulative'], pooled['coverage'])))
    export_frames(output, records)
    save_figures(output, pooled, paired, neighbors)
    validation_markdown(output, manifest, benchmark)
    analysis_markdown(output, pooled, paired, neighbors, manifest)
    with zipfile.ZipFile(output/'ergebnisarchiv.zip.tmp', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for suffix in ('*.md', '*.csv', 'config.yaml', '*manifest.json', 'pilot_*.json', 'figures/*.png'):
            for path in sorted(output.glob(suffix)):
                archive.write(path, path.relative_to(output))
    (output/'ergebnisarchiv.zip.tmp').replace(output/'ergebnisarchiv.zip')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    from analyze_residual_temporal_seq08 import benchmark, read_records
    with closing(sqlite3.connect(args.run/'frame_counts.sqlite')) as session:
        data = read_records(session)
    if list(data) != list(range(8, 4071)):
        parser.error('Die Frame-Zähler sind noch unvollständig')
    record = json.loads((args.run/'run_manifest.json').read_text())
    cfg = record['identity']['config']
    render_results(args.run, data, record, benchmark(data, cfg, next(iter(data.values()))['paired']))
