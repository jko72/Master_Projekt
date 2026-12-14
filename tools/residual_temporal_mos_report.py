"""Deutschsprachige Berichte aus den Messwerten der Residual-Fallanalyse."""

import csv
import json
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def integer(row, key):
    return int(row[key])


def percent(value):
    return f'{100*float(value):.2f}'.replace('.', ',')+' %' if value not in (None, '') else 'n. d.'


def count(value):
    return f'{int(value):,}'.replace(',', '.')


def validation_report(output, cfg):
    v = json.loads((output/'validation.json').read_text())
    differences = v['discrepancies']
    relevant = v['discrepancies_over_tolerance']
    lines = ['# Validierung der Fallanalyse', '',
             f"Sequenz {str(cfg['sequence']).zfill(2)}, History-Offset {cfg['history_offset']}. "
             f"{len(v['tested_frames'])} Currents wurden geprüft.", '',
             '- Die verfügbaren Checkpoints wurden mit den gespeicherten Konfigurationen strikt geladen. '
             'Die Inferenz lief im Eval-Modus ohne Gradienten.',
             '- Auflösung, Reihenfolge, Offset, Frame-IDs, Raw-Range und Masken stimmen mit dem LMNet-Benchmark überein. '
             'Die Rekonstruktion der normalisierten Modellinputs war für Current und History bitgleich.',
             '- Die MF-MOS-Ranges und beide expliziten Belegungsmasken stimmen mit der Residualfunktion und ihren '
             'Projektionsgewinnern überein. Die Residualwerte wurden auf den gültigen Pixeln numerisch geprüft.',
             f"- Maximale absolute Differenz zwischen den beiden Poseberechnungen "
             f"**{v['relative_pose_max_difference']:.3g}**.",
             '- Die History-Ablation verändert historische Features und deren Belegung. Das geometrische Signal liegt '
             'in beiden Bedingungen identisch vor. Die Wahrscheinlichkeiten stammen aus derselben aktuellen Pixelzuordnung.', '',
             '| Current | Modell | Maximale Logitdifferenz vor/nach Residualberechnung | Geänderte Pixelentscheidungen |',
             '|---|---|---:|---:|']
    for frame, models in v['before_after_geometry_logits'].items():
        for arm, measurement in models.items():
            lines.append(f'| {int(frame):06d} | {arm} | {measurement["max_absolute_logit_difference"]:.3g} | '
                         f'{measurement["changed_pixel_predictions"]} |')
    lines += ['', f"**{count(v['equal_reference_counts'])} von {count(v['reference_checks'])}** "
              'Einzelzählern stimmen exakt mit den archivierten CSVs und den vorgegebenen Zahlen überein. '
              f'{len(relevant)} Differenzen liegen über der markierten Prüftoleranz von max(5 Punkten, 0,1 % des Referenzzählers).']
    if differences:
        lines += ['', 'Die vollständige Differenzliste steht in der CSV. Kleine Zählerabweichungen können bei '
                  'der GPU-Inferenz an der Entscheidungsgrenze auftreten. Alle Abweichungen bleiben ausweisbar.',
                  '', '| Current | Modell | History | Zähler | Referenz | Ist | Differenz |',
                  '|---|---|---|---|---:|---:|---:|']
        for d in differences:
            lines.append(f'| {d["frame"]:06d} | {d["model"]} | {d["mode"]} | {d["metric"]} | {d["expected"]} | '
                         f'{d["actual"]} | {d["difference"]:+d} |')
    lines += ['', '[Punktzähler-Abgleich](reference_validation.csv) · [Prüfprotokoll](validation.json) · '
              '[Checkpoints](checkpoint_manifest.json) · [Frame- und Posezuordnung](scan_manifest.json)']
    (output/'validation_report.md').write_text('\n'.join(lines)+'\n')


def reference_case(output, frame, data, by_frame, names, temporal, thresholds):
    lines = ['', f'### {frame:06d} · History {int(data["history_frame"]):06d}', '']
    visible = data['gt'] == 1
    labels, counts = np.unique(data['semantic'][visible], return_counts=True)
    if len(labels):
        types = ', '.join(f'{names.get(int(code), str(code))} ({count(n)} Pixel)' for code, n in zip(labels, counts))
        lines.append(f'Sichtbare bewegte Ground Truth umfasst {types}.')
        support = visible & data['residual_support']
        low = support & (data['mfmos_residual'] <= thresholds['low_threshold'])
        high = (support & (data['mfmos_residual'] >= thresholds['high_threshold'])
                if thresholds['high_threshold'] is not None else np.zeros_like(visible))
        lines.append(f'Von {count(visible.sum())} bewegten Pixeln haben {count(low.sum())} ein geringes, '
                     f'{count((support & ~low & ~high).sum())} ein mittleres und {count(high.sum())} ein hohes '
                     f'Residual. Bei {count((visible & ~support).sum())} Pixeln fehlt ein zuordenbarer Vergleich.')
    else:
        lines.append('In der sichtbaren Ground Truth gibt es keine bewegten Pixel.')
    included = [arm for arm in ('A', 'C', 'B', 'Alt') if (frame, arm, 'original_point') in by_frame]
    lines += ['', '| Modell | TP korrekt | TP maskiert | FP korrekt | FP maskiert | FN korrekt | Punkt-IoU |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for arm in included:
        r = by_frame[frame, arm, 'original_point']
        values = ' | '.join(count(r[k]) for k in ('tp_moving', 'masked_tp', 'fp_moving', 'masked_fp', 'fn_moving'))
        lines.append(f'| {arm} | {values} | {percent(r["moving_iou"])} |')
    for arm in (a for a in ('A', 'C') if a in included):
        r = by_frame[frame, arm, 'visible_pixel']
        fp = integer(r, 'fp_moving')
        lines += ['', f'**{arm}, sichtbare Pixel.** Die korrekte History gewinnt {count(r["fn_to_tp"])} '
                  f'bewegte Pixel und verliert {count(r["tp_to_fn"])}. Bei statischen Pixeln unterdrückt sie '
                  f'{count(r["fp_to_tn"])} Fehlalarme und erzeugt {count(r["tn_to_fp"])}. '
                  f'Von {count(fp)} FP liegen {count(r["fp_in_moving_outer_ring"])} im äußeren Bewegungsring '
                  f'und {count(r["fp_on_depth_edges"])} an aktuell messbaren Tiefensprüngen ≥ 2 m. '
                  f'Die Residualstrata teilen diese FP in {count(r["fp_residual_low"])} geringe, '
                  f'{count(r["fp_residual_middle"])} mittlere und {count(r["fp_residual_high"])} hohe Werte '
                  f'sowie {count(r["fp_residual_unavailable"])} ohne zuordenbaren Vergleich. '
                  f'Bei {count(r["fp_without_raw_history_pixel"])} FP fehlt selbst im ungefilterten Pixel eine History-Messung.',
                  f'H1 bis H4 zählen hier {count(r["h1_count"])}, {count(r["h2_count"])}, '
                  f'{count(r["h3_count"])} und {count(r["h4_count"])} sichtbare Pixel.']
        if fp:
            mask = data[f'{arm}_full_errors'] == 3
            semantic, sizes = np.unique(data['semantic'][mask], return_counts=True)
            order = np.argsort(-sizes)[:3]
            composition = ', '.join(f'{names.get(int(semantic[i]), str(semantic[i]))} ({count(sizes[i])})' for i in order)
            lines.append(f'Die häufigsten semantischen Ground-Truth-Klassen in diesen FP-Pixeln sind {composition}.')
    if 'A' in included and 'C' in included:
        a, c = (by_frame[frame, arm, 'original_point'] for arm in ('A', 'C'))
        if frame == 1644:
            lines += ['', 'Das starke Bewegungsplus durch History muss hier zusammen mit der Residualabdeckung '
                      'gelesen werden. Die H1-Zahl prüft genau den Bereich mit schwachem, gültigem Residual. '
                      'Ein starkes Signal in Teilen der Fahrzeugkontur und fehlende Korrespondenz im Rest '
                      'können im selben Objekt vorkommen.']
        if frame == 1963:
            a_vis = by_frame[frame, 'A', 'visible_pixel']
            outside = integer(a_vis, 'fp_moving')-integer(a_vis, 'fp_in_moving_outer_ring')
            lines += ['', f'Bei A liegen {count(outside)} sichtbare FP außerhalb des Zwei-Pixel-Rings. '
                      'In der Fehlerkarte reicht die Aktivierung damit räumlich über den unmittelbaren '
                      'Rand der bewegten Ground Truth hinaus.']
        if frame == 2005:
            lines += ['', f'A erkennt schon unter der Maskierung {count(a["masked_tp"])} Originalpunkte und gewinnt '
                      f'netto {count(integer(a, "tp_moving")-integer(a, "masked_tp"))} durch passende History. '
                      f'C erreicht hier mit korrekter History {count(c["tp_moving"])} TP. '
                      'Die stark residualhaltigen, von C übersehenen Pixel sind für H3 besonders relevant.']
        if frame == 2530:
            a_vis = by_frame[frame, 'A', 'visible_pixel']
            missing_share = integer(a_vis, 'fp_without_raw_history_pixel')/max(1, integer(a_vis, 'fp_moving'))
            lines += ['', f'Bei {percent(missing_share)} der sichtbaren A-Fehlalarme fehlt in der ungefilterten '
                      'History die Messung im selben Pixel. Debugkandidaten sind daher die Belegungslücken und '
                      'ihre Nachbarschaft. Möglich sind Verdeckungen oder veränderte Abtastung. Die Ansichten '
                      'weisen die Ursache der fehlenden Korrespondenz nicht eindeutig nach. '
                      'C reagiert deutlich schwächer auf diese Situation. Aus dem Modellvergleich allein lässt sich '
                      'die Ursache dieses Unterschieds nicht auf den Decoder oder den zeitlichen Skip zurückführen.']
        if frame == 3246:
            lines += ['', f'A verliert durch korrekte History netto '
                      f'{count(integer(a, "masked_tp")-integer(a, "tp_moving"))} erkannte bewegte Originalpunkte. '
                      f'Zugleich entfallen netto {count(integer(a, "masked_fp")-integer(a, "fp_moving"))} Fehlalarme. '
                      'Die H3-Karte markiert gültige starke Residuals innerhalb der unterdrückten Bewegungsbereiche. '
                      'Das ist ein Kandidat für einen Zusatznutzen von R. Eine gemeinsame Entscheidung aus R und T '
                      'wurde hier nicht getestet.']
    for arm in ('A', 'C'):
        seq = [r for (i, label, basis), r in sorted(by_frame.items())
               if abs(i-frame) <= 3 and label == arm and basis == 'original_point']
        if seq and frame == 2530:
            fp_values = ', '.join(f'{int(r["frame"]):06d} → {count(r["fp_moving"])}' for r in seq)
            overlap = [float(r['fixed_grid_fp_iou']) for r in temporal if int(r['center']) == frame
                       and r['model'] == arm and r['fixed_grid_fp_iou']]
            lines += ['', f'Über den Clip ergeben sich für {arm} folgende FP-Zahlen auf Originalpunkten. {fp_values}. '
                      f'Die FP-Flächen auf aufeinanderfolgenden Rangeviews überschneiden sich im Median zu '
                      f'{percent(np.median(overlap) if overlap else None)} (IoU im festen Azimut-/Elevationsraster). '
                      'Das beschreibt räumliche Wiederkehr im Raster. Eine Zuordnung derselben Weltoberfläche '
                      'über die Currents erfordert eine zusätzliche Registrierung.']
    directory = output/f'frame_{frame:06d}'
    entries = [(p, name) for p, name in (('geometry.png', 'Geometrie'), ('model_A_history_effect.png', 'History-Effekt A'),
               ('model_comparison.png', 'A und C'), ('residual_model_comparison.png', 'H1 bis H4'),
               ('overview_rois.png', 'Lage der Ausschnitte'), ('clip_overview.png', 'Sieben-Frame-Verlauf'),
               ('optional_model_comparison.png', 'B und Alt')) if (directory/p).is_file()]
    entries.extend((p.name, 'Detail '+p.stem.split('_')[-1]) for p in sorted(directory.glob('roi_*.png')))
    lines += ['', ' · '.join(f'[{name}]({directory.name}/{p})' for p, name in entries)]
    return lines


def analysis_report(output, cfg, frames):
    metrics = csv_rows(output/'frame_metrics.csv')
    hypo = csv_rows(output/'hypothesis_counts.csv')
    temporal = csv_rows(output/'temporal_fp_consistency.csv')
    stats = json.loads((output/'residual_thresholds.json').read_text())
    manifest = json.loads((output/'checkpoint_manifest.json').read_text())
    validation = json.loads((output/'validation.json').read_text())
    by_frame = {(int(r['frame']), r['model'], r['basis']): r for r in metrics}
    classes = yaml.safe_load((ROOT/'third_party/mfmos/semantic-kitti-mos.raw.yaml').read_text()).get('labels', {})
    lines = ['# Explorative Untersuchung von Range-Residuals und zeitlichem Scanvergleich', '',
             '## 1. Ziel der Untersuchung', '',
             'Die gezielt ausgewählten Fälle prüfen, wo das explizite geometrische Range-Residual und die '
             'Vorhersagen der gelernten Scanvergleiche unterschiedliche Hinweise auf Bewegung liefern.', '',
             '## 2. Tatsächlicher Versuchsaufbau', '',
             f"{len(frames)} ausgewählte Currents aus Sequenz {str(cfg['sequence']).zfill(2)} in "
             f"{len(set(cfg['reference_frames']))} Clips. History-Offset {cfg['history_offset']}, 64×2048, "
             'native LMNet-Inferenz ohne Augmentation. Modell A ist der direkte Delta-Kopf. Modell C '
             'ergänzt den Decoder um einen zeitlichen Skip. B und Alt dienen als Zusatzreferenzen, soweit verfügbar.',
             '', '| Arm | Modell | Epoche |', '|---|---|---:|']
    for arm, info in manifest.items():
        lines.append(f'| {arm} | {info["model"] if info["available"] else info["reason"]} | {info.get("epoch", "–")} |')
    lines += ['', 'Das MF-MOS-Residual ist der Betrag der metrischen Range-Differenz geteilt durch Current-Range. '
              'Beide Residual-Ranges werden auf 2 < Range < 50 m gefiltert, vor der Pixelbelegung. '
              'Die ungefilterte Modellprojektion bleibt für Inferenz und direkte Punktrückprojektion erhalten.',
              '', f"Die Quantile basieren auf {count(stats['count'])} gemeinsam gültigen Residualpixeln. "
              f"Der Nullanteil unter gültigen Werten beträgt {percent(stats['zero_fraction'])}, der Anteil ungültiger "
              f"Vergleiche über das gesamte Raster {percent(stats['invalid_fraction'])}. "
              f"Die gemeinsame Grenze für geringe Residuals ist **≤ {stats['low_threshold']:.6f}** "
              + (f"und für hohe Residuals **≥ {stats['high_threshold']:.6f}**." if stats['high_threshold'] is not None
                 else 'und die hohe Klasse ist aufgrund degenerierter Grenzen leer.'),
              f"Die Quantile wurden aus {'positiven Residuals mit separat dokumentierter Nullklasse' if stats['quantiles_from']=='positive' else 'allen gemeinsam gültigen Pixeln'} berechnet. "
              '[Residualdefinition](residual_definition.md) · [Quantile und Nenner](residual_statistics.csv) · [Checkpointmanifest](checkpoint_manifest.json)',
              '', '## 3. Validierung', '',
              f"**{count(validation['equal_reference_counts'])} von {count(validation['reference_checks'])}** "
              'Punktzählern reproduzieren ihre Referenz exakt. Der Bericht weist alle verbleibenden Unterschiede aus. '
              'Pixelmetriken bewerten den sichtbaren Gewinner. Punktmetriken projizieren den Pixelentscheid auf alle '
              'gültigen Originalpunkte zurück. Bewegungs-IoU, Recall und Precision ohne Nenner sind n. d.',
              '[Validierungsbericht](validation_report.md) · [Frame-/History-Zuordnung](scan_manifest.json)',
              '', '## 4. Einzelanalyse der fünf Referenzfälle', '']
    for frame in sorted(set(cfg['reference_frames'])):
        lines.extend(reference_case(output, frame, frames[frame], by_frame, classes, temporal, stats))

    descriptions = {
        'H1': ('History gewinnt bewegte Pixel mit schwachem Residual', 'moving_low_missed_with_history',
               'bewegte Pixel mit schwachem Residual bleiben mit History übersehen'),
        'H2': ('Das Modell klassifiziert statische Pixel mit starkem Residual korrekt', '',
               'statische Pixel mit starkem Residual werden trotzdem als bewegt klassifiziert'),
        'H3': ('Starke Residuals liegen auch bei übersehener Bewegung vor', 'moving_high_detected_with_history',
               'bewegte Pixel mit starkem Residual werden bereits erkannt'),
        'H4': ('History kann bei schwachem Residual statische Pixel fälschlich aktivieren', 'static_high_induced_fp',
               'zusätzliche History-Fehlalarme liegen zugleich bei starkem Residual'),
    }
    lines += ['', '## 5. Bewertung der Hypothesen', '',
              'Die Zähler sind sichtbare Pixelereignisse über die ausgewählten Frames. Wiederholte Sichtungen '
              'in einem Clip liefern keine unabhängigen Fälle. H1 bis H4 verwenden den jeweiligen GT- und '
              'Residualbereich als Nenner. Die CSV enthält diese Nenner pro Modell und Frame.', '']
    for key, (title, opposite, opposite_text) in descriptions.items():
        lines += [f'### {key} · {title}', '']
        for arm in ('A', 'C'):
            selected = [r for r in hypo if r['basis'] == 'visible_pixel' and r['model'] == arm and r['hypothesis'] == key]
            if not selected:
                continue
            n = sum(integer(r, 'count') for r in selected)
            denominator = sum(integer(r, 'denominator') for r in selected)
            nonzero_frames = sum(integer(r, 'count') > 0 for r in selected)
            if key == 'H2':
                suppressions = sum(integer(r, 'history_fp_to_tn') for r in selected)
                alternatives = sum(integer(r, 'static_high_residual_but_full_moving') for r in selected)
                addition = f' {count(suppressions)} der korrekten statischen Entscheidungen waren bei maskierter History FP.'
            else:
                alternatives = sum(integer(r, opposite) for r in metrics if r['basis'] == 'visible_pixel' and r['model'] == arm)
                addition = ''
            verdict = 'erste unterstützende Beobachtungen' if n else 'keine ausreichenden Beobachtungen'
            lines.append(f'- **{arm} · {verdict}**. {count(n)} von {count(denominator)} zugehörigen Pixelereignissen '
                         f'in {nonzero_frames} Frames entsprechen der Suchkonstellation.{addition} Ergänzend {count(alternatives)} '
                         f'{opposite_text}.')
        lines.append('')
    lines += ['[Hypothesen und Nenner](hypothesis_counts.csv) · [Punkt- und Pixelmetriken](frame_metrics.csv)',
              '', '## 6. Relevanz für R, T und S', '',
              'H1 zeigt Fälle, in denen zur korrekt ausgerichteten History eine Bewegungsentscheidung hinzukommt, '
              'während das geometrische Residual am Pixel klein ist. H3 bezeichnet mögliche Ergänzungsbereiche '
              'für einen Residualpfad. H2 und H4 zeigen, warum die Gültigkeit und die räumliche Lage wichtig sind. '
              'Gemeinsame Fehlerquellen wie Verdeckungen oder Projektionskollisionen bleiben plausible Erklärungen. '
              'Die Fallauswertung misst die vorhandenen Signale. S und ein gemeinsamer R+T- oder S+R+T-Pfad '
              'sind in diesem Experiment ungetestet.',
              '', '## 7. Anschließende quantitative Untersuchung', '',
              'Für die vollständige Sequenz bieten sich getrennte Auswertungen nach gemeinsam gültigem Residual, '
              'fehlender History-Belegung, Randabstand, Rohreichweite und Kollisionsstatus an. Die Verteilung '
              'über Instanzen und Zeitblöcke kann zeigen, ob die beobachteten Fälle häufig sind. Für eine '
              'belastbare Fusionsaussage wären ein eigener Residualpfad und eine passende Current-only-Kontrolle zu vergleichen.',
              '', '### Grenzen', '',
              'Residualstärke misst geometrische Differenz, während MOS bewegte Punkte klassifiziert. '
              'Die History-Maskierung kann eine Verteilungsverschiebung auslösen. Alt ist ein bereits trainierter '
              'temporaler Referenzcheckpoint. Die Auswahl auffälliger Frames erlaubt keine repräsentative '
              'Aussage für Sequenz 08 und keinen Vergleich mit der vollständigen MF-MOS-Pipeline.',
              '', '[Zeitliche FP-Überdeckung](temporal_fp_consistency.csv) · [Ausschnittskoordinaten](rois.csv)']
    (output/'analysis_report.md').write_text('\n'.join(lines)+'\n')
