#!/usr/bin/env python3
"""Build a German, reproducible report from archived training CSVs and p1 evaluations."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ORDER = ['9196', '9231', '9197', '9198']
LABELS = {'9196': 'A: Current/History + CA', '9231': 'B: Current/History + MLP',
          '9197': 'C: Residualstapel', '9198': 'D: Residuals + CA'}
COLORS = dict(zip(ORDER, ['#1875ad', '#d88415', '#168269', '#a95498']))


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def percent(value):
    return f'{100*float(value):.2f}'.replace('.', ',')


def pp(value):
    return f'{100*value:+.6f}'.replace('.', ',')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--eval-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.report_dir
    manifest = json.loads((root/'runs.json').read_text())
    rows = {jid: read_csv(root/f'{jid}_epochs.csv') for jid in ORDER}
    summaries, diagnostics, comparisons = {}, {}, []
    metrics_dir = root/'evaluation_metrics'
    metrics_dir.mkdir(exist_ok=True)
    for jid in ORDER:
        source = args.eval_root/'full'/jid
        summary = json.loads((source/'suite_summary.json').read_text())
        summaries[jid] = summary
        normal = summary['results'][0]
        checkpoint_hash = None
        for result in summary['results']:
            mode = result['mode']
            dest = metrics_dir/jid/mode
            dest.mkdir(parents=True, exist_ok=True)
            for name in ('point_metrics.csv', 'pixel_metrics.csv', 'benchmark_eval_config.yaml',
                         'attention_diagnostics.json'):
                if (source/mode/name).exists():
                    shutil.copy2(source/mode/name, dest/name)
            for key in ('point_metrics', 'pixel_metrics'):
                if int(result[key]['n_scans']) != 4071:
                    raise ValueError(f'{jid}/{mode}/{key} is not complete Val08')
            meta = source/mode/'benchmark_eval_config.yaml'
            import yaml
            metadata = yaml.safe_load(meta.read_text())
            if checkpoint_hash is None:
                checkpoint_hash = metadata['checkpoint_sha256']
            if metadata['checkpoint_sha256'] != checkpoint_hash:
                raise ValueError('Ablations use different checkpoint weights')
            if metadata['checkpoint_epoch'] != manifest['runs'][jid]['best_pixel_epoch']:
                raise ValueError('Evaluation is not using the best moving-IoU checkpoint')
            if metadata['moving_threshold'] != .5 or metadata['postprocessing']['method'] != 'knn':
                raise ValueError('Inconsistent evaluation operating point')
            for key, valid_key in (('point_metrics', 'n_gt_valid'), ('pixel_metrics', 'valid_pixels')):
                observed, baseline = result[key], normal[key]
                if observed[valid_key] != baseline[valid_key]:
                    raise ValueError('Ablation changes the ground-truth evaluation mask')
                if int(observed['tp_moving'])+int(observed['fn_moving']) != (
                        int(baseline['tp_moving'])+int(baseline['fn_moving'])):
                    raise ValueError('Ablation changes the ground-truth moving population')
            comparisons.append(dict(run_id=jid, variant=LABELS[jid], mode=mode,
                epoch=metadata['checkpoint_epoch'], n_scans=4071,
                pixel_moving_iou=float(result['pixel_metrics']['pixel_moving_iou']),
                point_moving_iou=float(result['point_metrics']['point_moving_iou']),
                pixel_delta_vs_normal=float(result['pixel_metrics']['pixel_moving_iou'])-
                                      float(normal['pixel_metrics']['pixel_moving_iou']),
                point_delta_vs_normal=float(result['point_metrics']['point_moving_iou'])-
                                      float(normal['point_metrics']['point_moving_iou'])))
        path = source/'normal/attention_diagnostics.json'
        if path.exists():
            diagnostics[jid] = json.loads(path.read_text())
        shutil.copy2(source/'suite_summary.json', metrics_dir/f'{jid}_suite_summary.json')
    with (root/'comparison.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=comparisons[0].keys())
        writer.writeheader()
        writer.writerows(comparisons)

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, jid in zip(axes.flat, ORDER):
        data = rows[jid]
        epochs = [int(r['epoch']) for r in data]
        ax.plot(epochs, [100*float(r['train_moving_iou']) for r in data],
                color=COLORS[jid], alpha=.55, label='Training (Pixel)')
        ax.plot(epochs, [100*float(r['val_moving_iou']) for r in data],
                color=COLORS[jid], lw=1.5, label='Validierung (Pixel)')
        best = manifest['runs'][jid]['best_pixel_row']
        ax.scatter([int(best['epoch'])], [100*float(best['val_moving_iou'])],
                   color='black', s=30, zorder=5, label=f"Best: Ep. {best['epoch']}")
        ax.set(title=f'{LABELS[jid]} · Job {jid}', xlabel='Epoche', ylabel='Moving IoU [%]',
               ylim=(0, 100), xlim=(1, 100))
        ax.grid(alpha=.2)
        ax.legend(loc='lower right', fontsize=8)
    fig.suptitle('Vier Läufe: Training, Generalisierung und Validierungsschwankungen', fontsize=14)
    fig.savefig(root/'training_curves.png', dpi=180)
    fig.savefig(root/'training_curves.svg')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    x = np.arange(4)
    for shift, key, label, color in [(-.19, 'pixel_moving_iou', 'Pixel-IoU', '#366ea0'),
                                    (.19, 'point_moving_iou', 'Point-IoU (KNN)', '#d7842a')]:
        vals = [100*next(r for r in comparisons if r['run_id'] == jid and r['mode'] == 'normal')[key]
                for jid in ORDER]
        bars = ax.bar(x+shift, vals, width=.36, color=color, label=label)
        ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=9)
    ax.set_xticks(x, [LABELS[jid].replace(': ', ':\n')+'\nJob '+jid for jid in ORDER])
    ax.set(ylabel='Moving IoU [%]', ylim=(0, 80),
           title='Beste Moving-IoU-Checkpoints · Val08: 4.071 Scans · Schwellwert 0,5')
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(root/'results_comparison.png', dpi=180)
    fig.savefig(root/'results_comparison.svg')
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for jid in ('9196', '9231'):
        data = rows[jid]
        epochs = [int(r['epoch']) for r in data]
        color = COLORS[jid]
        label = LABELS[jid]
        axes[0, 0].plot(epochs, [100*float(r['train_usage_probe_mask_history_moving_iou_drop'])
                                for r in data], color=color, label=label)
        axes[0, 1].plot(epochs, [100*float(r['train_usage_probe_mask_current_moving_iou_drop'])
                                for r in data], color=color, label=label)
        axes[1, 0].semilogy(epochs, [float(r['train_usage_history_to_current_bottleneck_grad_rms_ratio'])
                                   for r in data], color=color, label=label)
        key = 'train_usage_attention_update_relative_l2' if jid == '9196' else 'train_usage_fusion_update_relative_l2'
        axes[1, 1].semilogy(epochs, [float(r[key]) for r in data], color=color, label=label)
    axes[0, 0].set(title='History-Features maskiert: praktisch kein IoU-Verlust',
                   ylabel='IoU-Verlust [Prozentpunkte]')
    axes[0, 0].axhline(0, color='black', lw=.6)
    axes[0, 1].set(title='Current-Features + alle Current-Skips maskiert',
                   ylabel='IoU-Verlust [Prozentpunkte]', ylim=(0, 100))
    axes[1, 0].set(title='RMS-Gradient History / Current am Bottleneck', ylabel='Verhältnis (logarithmisch)')
    axes[1, 1].set(title='Relative Stärke des Fusionsupdates', ylabel='||Fused − Current||₂ / ||Current||₂ (log)')
    for ax in axes.flat:
        ax.set(xlabel='Epoche', xlim=(1, 100))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Nutzung der Pfade während des Trainings · 192 geprüfte Samples pro Epoche', fontsize=14)
    fig.savefig(root/'history_usage_training.png', dpi=180)
    fig.savefig(root/'history_usage_training.svg')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, jid in zip(axes, ['9196', '9198']):
        d = diagnostics[jid]
        tick_labels = [f"{'History' if jid == '9196' else 'Residual'}\n−{off/10:.1f} s"
                       for off in d['context_offsets_frames']] + ['Null\nkein Match']
        vals = [100*v for v in d['per_context_mean_mass']] + [100*d['mean_null_mass']]
        ax.bar(np.arange(len(vals)), vals, color=[COLORS[jid]]*(len(vals)-1)+['#999999'])
        ax.set_xticks(np.arange(len(vals)), tick_labels, fontsize=8)
        ax.set(title=LABELS[jid], ylabel='Mittlere Attention-Masse [%]', ylim=(0, 100 if jid == '9196' else 30))
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Attention-Gewichte auf Val08 – keine Aussage über kausale Bedeutung', fontsize=13)
    fig.savefig(root/'attention_mass_validation.png', dpi=180)
    plt.close(fig)

    lines = ['# Auswertung der vier MOS-Läufe', '',
        'Läufe 9196, 9231, 9197 und 9198; Auswertung am 18.11.2026 auf p1. '
        'Alle vier Trainingsläufe haben 100 Epochen abgeschlossen.', '',
        '**A liefert den höchsten Bestwert. Die trainierten Fusionspfade nutzen History '
        'bzw. die sieben Kontext-Residuals praktisch nicht.** Das zeigen sowohl die '
        'vollständigen Val08-Interventionen als auch das Trainingstracking von A/B. '
        'D nutzt überwiegend das kürzeste Query-Residual und dessen Decoder-Skips. '
        'Der gemeinsame Residualstapel C ist deutlich besser als D und im späten '
        'Training wesentlich stabiler.', '',
        '## Einheitliches Evaluationsprotokoll', '',
        'Jeweils `best_moving_iou.pt`, strikt anhand der gespeicherten Konfiguration geladen. '
        'Vollständige Validierungssequenz 08 mit 4.071 Scans; Schwellwert 0,5, kein Schwellwert-Sweep. '
        'Pixel-IoU auf der unveränderten Range-View-Projektion; Point-IoU nach KNN '
        '(k=5, Suchfenster=5, sigma=1, cutoff=1). KNN verändert die Pixel-IoU nicht. '
        'Keine Testset-Auswertung, kein SIEM. Alle Ablationen verwenden denselben Checkpoint '
        'ohne Nachtraining oder Parameteränderung.', '',
        'Die Residuals für Val08 wurden auf p1 mit dem bestehenden CUDA-Generator neu berechnet, '
        'einschließlich dessen NumPy-Paritätsprüfung. Die zusätzlichen Attention-Hooks liefern '
        'das unveränderte Fused-Tensor zurück; ein CPU-Vergleich für beide CA-Architekturen '
        'bestätigte bitweise identische Logits mit und ohne Hooks.', '',
        '## Ergebnisse', '',
        '| Variante | Trainingsjob | Beste Epoche | Pixel-IoU [%] | Point-IoU KNN [%] | Precision Point [%] | Recall Point [%] |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for jid in ORDER:
        n = summaries[jid]['results'][0]
        p = n['point_metrics']
        lines.append(f"| {LABELS[jid]} | {jid} | {manifest['runs'][jid]['best_pixel_epoch']} | "
                     f"{percent(n['pixel_metrics']['pixel_moving_iou'])} | {percent(p['point_moving_iou'])} | "
                     f"{percent(p['point_moving_precision'])} | {percent(p['point_moving_recall'])} |")
    normal_rows = {r['run_id']: r for r in comparisons if r['mode'] == 'normal'}
    reproduction = {jid: dict(
        saved_training_validation_iou=float(manifest['runs'][jid]['best_pixel_row']['val_moving_iou']),
        p1_evaluation_iou=normal_rows[jid]['pixel_moving_iou'],
        delta_pp=100*(normal_rows[jid]['pixel_moving_iou']-
                      float(manifest['runs'][jid]['best_pixel_row']['val_moving_iou'])))
        for jid in ORDER}
    (root/'pixel_reproduction_check.json').write_text(json.dumps(reproduction, indent=2)+'\n')
    for jid, check in reproduction.items():
        if abs(check['delta_pp']) > .1:
            print(f'Pixel-IoU differs from the training log; include reproduction checks: {jid}: {check}')
    reproduction_folder = args.eval_root/'pixel_reproduction'
    repro_results = {}
    if reproduction_folder.exists():
        dest = root/'pixel_reproduction'
        dest.mkdir(exist_ok=True)
        for path in reproduction_folder.glob('*.json'):
            repro_results[path.stem] = json.loads(path.read_text())
            shutil.copy2(path, dest/path.name)
    a, b, c, d = (normal_rows[jid] for jid in ORDER)
    masked_a = next(r for r in comparisons if r['run_id'] == '9196' and r['mode'] == 'mask_history')
    masked_d = next(r for r in comparisons if r['run_id'] == '9198' and r['mode'] == 'mask_context')
    lines += ['',
        f"A liegt gegenüber B um {percent(a['pixel_moving_iou']-b['pixel_moving_iou'])} "
        f"Pixel-Prozentpunkte und {percent(a['point_moving_iou']-b['point_moving_iou'])} "
        'Point-Prozentpunkte höher. Dieser Unterschied zwischen separat trainierten Modellen '
        'belegt allein keine Nutzung der History. Dafür ist die Intervention im selben Modell entscheidend: '
        f"Bei A ändert das Entfernen der History die Pixel-IoU um {pp(masked_a['pixel_delta_vs_normal'])} "
        f"und die Point-IoU um {pp(masked_a['point_delta_vs_normal'])} Prozentpunkte.", '',
        f"D liegt gegenüber C um {percent(c['pixel_moving_iou']-d['pixel_moving_iou'])} "
        f"Pixel-Prozentpunkte und {percent(c['point_moving_iou']-d['point_moving_iou'])} "
        'Point-Prozentpunkte niedriger. Das Entfernen der sieben Kontext-Residuals ändert bei D '
        f"die Pixel-IoU um {pp(masked_d['pixel_delta_vs_normal'])} und die Point-IoU um "
        f"{pp(masked_d['point_delta_vs_normal'])} Prozentpunkte. Positive Deltas bedeuten eine "
        'Verbesserung ohne Kontext, negative Deltas eine Verschlechterung.']
    lines += ['', '![Ergebnisvergleich](results_comparison.png)', '',
        '## Nutzen von History bzw. Residual-Kontext auf der vollständigen Validierung', '',
        '`mask_history` entfernt die History-Eingabe und deren Gültigkeitsmaske. '
        '`bypass_temporal` umgeht die gesamte Fusion. Bei D entfernt `mask_context` die sieben '
        'Kontext-Residuals, während das Query-Residual mit Offset 1 erhalten bleibt; '
        '`bypass_attention` decodiert direkt dessen Encodermerkmale und Skips. '
        'Diese Interventionen prüfen die Abhängigkeit des bereits trainierten Modells, '
        'nicht die Leistung eines separat neu trainierten Ein-Frame-Modells.', '',
        '| Job | Intervention | Pixel-IoU [%] | Δ Pixel zur normalen Auswertung [pp] | Point-IoU [%] | Δ Point [pp] |',
        '|---:|---|---:|---:|---:|---:|']
    for r in comparisons:
        lines.append(f"| {r['run_id']} | {r['mode']} | {percent(r['pixel_moving_iou'])} | "
                     f"{pp(r['pixel_delta_vs_normal'])} | {percent(r['point_moving_iou'])} | "
                     f"{pp(r['point_delta_vs_normal'])} |")
    lines += ['', 'Attention-Statistiken des normalen Checkpoints, gemittelt über gültige '
        'Query-Positionen auf Val08:', '',
        '| Job | Kontext-Masse [%] | Null-Masse [%] | Relatives Fusionsupdate | Mittelwert abs(γ) |',
        '|---:|---:|---:|---:|---:|']
    for jid, d in diagnostics.items():
        lines.append(f"| {jid} | {percent(d['mean_context_mass'])} | {percent(d['mean_null_mass'])} | "
                     f"{d['fusion_update_relative_l2']:.8g} | {d['gamma_mean_abs']:.8g} |")
    lines += ['', 'Die Attention-Masse allein ist kein Nutzungsnachweis: Die Ausgabe enthält '
        'einen direkten Query-Pfad plus ein mit γ skaliertes Update. Ein hoher Kontextanteil '
        'kann mit einem sehr kleinen tatsächlichen Update und praktisch unveränderten '
        'Vorhersagen ohne Kontext zusammenfallen.', '',
        '![Attention-Masse](attention_mass_validation.png)', '',
        '## Aufgezeichnete Nutzung während des Trainings', '',
        'A und B: Messung alle 100 lokalen Microbatches, in diesen Läufen insgesamt '
        '24 Probe-Batches bzw. 192 Trainingssamples je Epoche. Reale Backward-Gradienten '
        'und gepaarte Forward-Ablationen in `model.train()`, mit denselben bereits '
        'encodierten Features; RNG und BatchNorm-Puffer werden restauriert. '
        'Beim Maskieren von Current werden auch alle vier Current-Decoder-Skips maskiert. '
        'Für D war dieses Trainingstracking nicht aktiviert; dessen Kontextabhängigkeit '
        'wird hier durch die vollständigen Validierungsablationen geprüft.', '',
        '| Job | Epoche | History maskiert: IoU-Verlust [pp] | Current + Skips maskiert: IoU-Verlust [pp] | Grad-RMS History/Current |',
        '|---:|---:|---:|---:|---:|']
    for jid in ('9196', '9231'):
        for ep in (manifest['runs'][jid]['best_pixel_epoch'], 100):
            r = rows[jid][ep-1]
            lines.append(f"| {jid} | {ep} | {pp(float(r['train_usage_probe_mask_history_moving_iou_drop']))} | "
                         f"{pp(float(r['train_usage_probe_mask_current_moving_iou_drop']))} | "
                         f"{float(r['train_usage_history_to_current_bottleneck_grad_rms_ratio']):.8g} |")
    lines += ['', '![History-Nutzung im Training](history_usage_training.png)', '',
        '## Trainingsverlauf und Vergleichsgrenzen', '',
        '| Job | Train-IoU Ep. 100 [%] | Val-IoU Ep. 100 [%] | Mittlere Val-IoU Ep. 81–100 [%] | Train-Zielframes | Updates/Epoche |',
        '|---:|---:|---:|---:|---:|---:|']
    for jid in ORDER:
        last = rows[jid][-1]
        tail = statistics.mean(float(r['val_moving_iou']) for r in rows[jid][-20:])
        lines.append(f"| {jid} | {percent(last['train_moving_iou'])} | {percent(last['val_moving_iou'])} | "
                     f"{percent(tail)} | {'19.130' if jid in ('9196','9231') else '8.379'} | "
                     f"{last['train_optimizer_updates']} |")
    if (root/'training_timings.json').exists():
        timings = json.loads((root/'training_timings.json').read_text())
        lines += ['', 'Trainingsdauer aus TensorBoard-Walltimes (ab Event-Datei-Anlage bis Epoche 100):', '',
                  '| Job | Trainingsdauer [h] | Median Epoche [min] | Höchster erfasster Trainings-VRAM/GPU [GiB] |',
                  '|---:|---:|---:|---:|']
        for jid in ORDER:
            t = timings[jid]
            peak = max(float(r['train_peak_vram_bytes']) for r in rows[jid])/2**30
            lines.append(f"| {jid} | {t['training_hours']:.2f} | {t['median_epoch_minutes']:.2f} | {peak:.2f} |")
    lines += ['', '![Trainingskurven](training_curves.png)', '',
        '- Die hohen Trainings-IoUs bei deutlich niedrigerer Validierungs-IoU sprechen für '
        'eine erhebliche Generalisierungslücke. D zeigt zusätzlich starke Schwankungen '
        'der Validierung, auch spät im Training; der Bestwert allein beschreibt diese Instabilität nicht.',
        '- A/B verwenden alle 19.130 Trainings-Zielframes, C/D das feste MF-MOS-Manifest '
        'mit 8.379. Bei C/D zählt DDP 8.380 Samples pro Epoche durch ein Padding-Duplikat. '
        '100 Epochen entsprechen etwa 119.600 gegenüber 52.400 Optimierungsupdates. '
        'Der Vergleich Range/Residuals isoliert deshalb den Eingabetyp nicht.',
        '- Effektive Batchgröße überall 16. A/C/D: 2 GPUs × Batch 8; B: 1 GPU × Batch 8 '
        'mit Akkumulation 2. Akkumulation und eine andere Verteilung der Daten auf Prozesse '
        'erzeugen trotz gleicher globaler Batchgröße keinen identischen Optimierungsverlauf. '
        'Alle Ergebnisse stammen aus einem Seed pro Variante.',
        '- C verarbeitet alle acht Residuals gemeinsam ab dem ersten Faltungslayer und in allen '
        'Decoder-Skips. D encodiert sie einzeln mit geteilten Gewichten, nutzt ausschließlich '
        'Query-Skips des kürzesten Residuals und führt Kontext erst am 4×8-Bottleneck zu. '
        'D ist deshalb eine andere Repräsentation/Fusion und keine reine Entfernung eines CA-Blocks aus C.',
        '- D hat keinen separaten Current-Range-Input. Sein Query-Residual vergleicht bereits '
        't mit t−0,1 s. Fehlender Nutzen der sieben Kontext-Residuals bedeutet daher nicht, '
        'dass D keinerlei zeitliche Information nutzt.', '',
        '## Kontrolle der erneuten Pixel-Auswertung', '',
        'Die Haupttabelle verwendet für alle Varianten dieselbe neue p1-Auswertung mit einem '
        'Scan pro Forward. Gegenüber dem gespeicherten Trainingsvalidierungswert ergibt sich:', '',
        '| Job | Trainingslog Pixel-IoU [%] | p1 Pixel-IoU [%] | Δ [pp] |',
        '|---:|---:|---:|---:|']
    for jid, check in reproduction.items():
        lines.append(f"| {jid} | {percent(check['saved_training_validation_iou'])} | "
                     f"{percent(check['p1_evaluation_iou'])} | {check['delta_pp']:+.6f} |")
    if repro_results:
        lines += ['', 'Zusätzliche vollständige Pixel-Auswertungen von D mit dem ursprünglichen '
                  'DataLoader und Argmax wie im Training:', '',
                  '| Batchgröße | Scans | Pixel-IoU Argmax [%] | Pixel-IoU Softmax > 0,5 [%] |',
                  '|---:|---:|---:|---:|']
        for name, result in sorted(repro_results.items()):
            if result['samples'] != 4071:
                raise ValueError('Incomplete reproduction check')
            soft = result.get('softmax_threshold_metrics', {}).get('moving_iou')
            lines.append(f"| {result['batch_size']} | {result['samples']} | {percent(result['moving_iou'])} | "
                         f"{percent(soft) if soft is not None else 'nicht separat erfasst'} |")
        lines += ['', 'Die ursprüngliche Batchgröße 8 passte beim Zusatzcheck nicht auf die '
                  '16-GB-P100 von p1 (CUDA-OOM in Job 10230). Dieser fehlgeschlagene Zusatzcheck '
                  'änderte weder Gewichte noch die vier vollständigen Hauptauswertungen. '
                  'Die verbleibende Abweichung von D gegenüber dem Trainingslog wird transparent '
                  'ausgewiesen; die Rangfolge der Varianten ist davon nicht betroffen. '
                  'Batch 1 und Batch 4 reproduzieren auf p1 exakt dieselben Pixel-Zählwerte; '
                  'bei Batch 1 erzeugen Argmax und Softmax > 0,5 ebenfalls exakt dieselben '
                  'Vorhersagen. Diese beiden Faktoren erklären die Differenz zum A100-Trainingslog '
                  'somit nicht. Die genaue verbleibende Ursache wurde hier nicht bestimmt.']
    lines += ['', '## Ableitung für die nächsten Experimente', '',
        'Vor weiteren langen Trainingsläufen sollte die Optimierung der Fusion geprüft werden: '
        'γ startet mit 0,001 und bleibt klein; das tatsächliche Update hat auf Val08 nur etwa '
        '0,0035 % (A) bzw. 0,0046 % (D) der Query-Merkmalsnorm. Zusammen mit den Ablationen '
        'ist dies ein konkreter Ansatzpunkt für kurze Kontrollen der Fusionsskalierung und '
        'des Gradientenflusses. Die Daten belegen den verschwindend kleinen Einfluss des '
        'Fusionspfads; sie bestimmen noch nicht, welche Änderung ihn zuverlässig nutzbar macht.', '',
        'Für einen isolierten Vergleich des Eingabetyps sollten Current/History und Residuals '
        'dieselben Ziel-Frame-IDs und ein vergleichbares Updatebudget erhalten. Zudem ist '
        'für D entscheidend, ob längere Residuals weiterhin ausschließlich am Bottleneck '
        'oder auch in den Decoder-Skips verfügbar sind. Alle vorgeschlagenen Änderungen '
        'erfordern neue, kontrollierte Trainingsläufe; diese Auswertung hat keine '
        'Trainingskonfiguration oder Modellgewichte verändert.']
    lines += ['',
        '## Reproduzierbare Quellen', '',
        '`runs.json` enthält Run- und Checkpoint-Pfade sowie beste/letzte Trainingszeilen. '
        '`*_epochs.csv` und `*_config*.yaml` sind unveränderte Kopien der Trainingsartefakte. '
        '`evaluation_metrics/` enthält Metriken, Checkpoint-Hashes, vollständige Evaluationskonfigurationen '
        'und Attention-Statistiken. `comparison.csv` enthält alle normalen und ablierten Ergebnisse. '
        'Hauptjobs auf p1: Vorbereitung 10225; A 10226, B 10227, C 10228, D 10229. '
        'Zusätzliche Pixel-Kontrollen: 10230 (Batch 8, OOM), 10231 (Batch 4), 10232 (Batch 1). '
        'Die vollständigen Evaluationsausgaben einschließlich Projektionsabdeckung stehen unter '
        '`logs/mos/evaluations/four_runs_20261118/full/` im HPC-Workspace.', '']
    if (root/'history_gradient_tracking/README.md').exists():
        lines += ['', '## Verlauf der History-Gradienten über alle Epochen', '',
                  'Die [vertiefte Gradientenanalyse](history_gradient_tracking/README.md) '
                  'enthält absolute Bottleneck-Gradienten, relative Sensitivität, '
                  'Optimizer-Updates und funktionale History-Proben für alle 100 Epochen '
                  'von A/B sowie einen CSV-Export aller Werte.', '']
    (root/'README.md').write_text('\n'.join(lines))
    (root/'results.json').write_text(json.dumps(dict(comparisons=comparisons, attention=diagnostics), indent=2)+'\n')
    print(root/'README.md')
    print(json.dumps(comparisons, indent=2))


if __name__ == '__main__':
    main()
