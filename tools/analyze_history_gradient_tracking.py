#!/usr/bin/env python3
"""Inspect all recorded epoch aggregates of Current/History feature gradients."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


def load(path):
    with path.open() as handle:
        return [{key: float(value) for key, value in row.items() if value != ''}
                for row in csv.DictReader(handle)]


def series(rows, name):
    return np.array([r['train_usage_'+name] for r in rows])


def sci(value):
    return f'{value:.3e}'.replace('.', ',')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.report_dir/'history_gradient_tracking'
    root.mkdir(exist_ok=True)
    runs = {jid: load(args.report_dir/f'{jid}_epochs.csv') for jid in ('9196', '9231')}
    colors = {'9196': '#176eaa', '9231': '#ce7b0c'}
    labels = {'9196': 'A: Current/History + CA', '9231': 'B: Current/History + MLP'}
    exported, summary = [], {}
    for jid, rows in runs.items():
        assert [int(r['epoch']) for r in rows] == list(range(1, 101))
        updates = np.cumsum([int(r['train_optimizer_updates']) for r in rows])
        ratio = series(rows, 'history_to_current_bottleneck_grad_rms_ratio')
        h, c = (series(rows, f'{branch}_bottleneck_grad_rms') for branch in ('history', 'current'))
        assert np.allclose(ratio, h/c, rtol=1e-12)
        for i, r in enumerate(rows):
            assert r['train_usage_probe_nonfinite_batches'] == 0
            exported.append(dict(run_id=jid, epoch=int(r['epoch']),
                optimizer_updates_end_of_epoch=int(updates[i]),
                observed_samples=int(r['train_usage_observed_samples']),
                current_bottleneck_grad_rms=c[i], history_bottleneck_grad_rms=h[i],
                history_current_grad_rms_ratio=ratio[i],
                history_current_grad_activation_ratio=(
                    r['train_usage_history_bottleneck_grad_activation_mean_abs']/
                    r['train_usage_current_bottleneck_grad_activation_mean_abs']),
                mask_history_iou_loss_pp=100*r['train_usage_probe_mask_history_moving_iou_drop'],
                mask_history_mean_absolute_probability_change=r['train_usage_probe_mask_history_moving_probability_change'],
                gamma_mean_abs=r['train_usage_gamma_mean_abs']))
        windows = {}
        for start, end in ((1, 10), (11, 30), (31, 60), (61, 80), (81, 100), (91, 100)):
            sl = slice(start-1, end)
            windows[f'{start}-{end}'] = dict(history_grad_rms_median=float(np.median(h[sl])),
                current_grad_rms_median=float(np.median(c[sl])),
                history_current_ratio_median=float(np.median(ratio[sl])))
        prob = series(rows, 'probe_mask_history_moving_probability_change')
        gamma = series(rows, 'gamma_mean_abs')
        summary[jid] = dict(first_ratio=ratio[0], last_ratio=ratio[-1],
            first_to_last_ratio_decline_factor=ratio[0]/ratio[-1],
            early10_to_last10_ratio_decline_factor=float(np.median(ratio[:10])/np.median(ratio[-10:])),
            absolute_history_peak_epoch=int(np.argmax(h)+1), absolute_history_peak_rms=float(h.max()),
            max_absolute_history_mask_iou_loss_pp=float(np.max(np.abs(series(rows, 'probe_mask_history_moving_iou_drop')))*100),
            probability_change_first=prob[0], probability_change_last=prob[-1],
            gamma_first=gamma[0], gamma_last=gamma[-1], windows=windows)
    with (root/'all_epochs.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=exported[0].keys())
        writer.writeheader()
        writer.writerows(exported)
    (root/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')

    plt.rcParams.update({'font.size': 10, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
                         'axes.spines.right': False})
    epochs = np.arange(1, 101)
    a = runs['9196']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    axes[0].semilogy(epochs, series(a, 'current_bottleneck_grad_rms'),
                     color='#df8b22', label='Current-Bottleneck', lw=1.7)
    axes[0].semilogy(epochs, series(a, 'history_bottleneck_grad_rms'),
                     color=colors['9196'], label='History-Bottleneck', lw=1.7)
    axes[0].set(title='Absolute Gradienten: History schon früh sehr klein',
                ylabel='RMS von ∂Loss/∂Feature (logarithmisch)')
    ratio = series(a, 'history_to_current_bottleneck_grad_rms_ratio')
    axes[1].semilogy(epochs, ratio, color=colors['9196'], alpha=.5, lw=1,
                     marker='.', markersize=3, label='Alle 100 Epochenaggregate')
    smooth = [np.median(ratio[max(0, i-2):min(len(ratio), i+3)]) for i in range(len(ratio))]
    axes[1].semilogy(epochs, smooth, color=colors['9196'], lw=2, label='Gleitender Median (5 Epochen)')
    for ep, text, xytext in ((1, 'Ep. 1: 3,62 × 10⁻⁵', (10, -25)),
                              (100, 'Ep. 100: 4,79 × 10⁻⁶', (-155, 20))):
        axes[1].scatter([ep], [ratio[ep-1]], color='black', s=20, zorder=5)
        axes[1].annotate(text, (ep, ratio[ep-1]), textcoords='offset points', xytext=xytext,
                         fontsize=9, bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
    axes[1].set(title='Relativer History-Gradient sinkt weiter: Faktor 7,6',
                ylabel='RMS(History) / RMS(Current), logarithmisch')
    updates_per_epoch = int(a[0]['train_optimizer_updates'])
    top = axes[1].secondary_xaxis('top', functions=(lambda e: e*updates_per_epoch,
                                                   lambda u: u/updates_per_epoch))
    top.set_xlabel('Optimizer-Updates bis zum Ende der Epoche')
    top.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x/1000:g}k'))
    for ax in axes:
        ax.set(xlabel='Epoche', xlim=(1, 100))
        ax.grid(alpha=.2, which='both')
        ax.legend(fontsize=8, loc='lower left')
    fig.suptitle('Run 9196 · Current/History mit CA · gesamtes Training', fontsize=14)
    for suffix in ('png', 'svg'):
        fig.savefig(root/f'A_bottleneck_gradients_all_epochs.{suffix}', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for jid, rows in runs.items():
        color, label = colors[jid], labels[jid]
        axes[0, 0].semilogy(epochs, series(rows, 'history_to_current_bottleneck_grad_rms_ratio'),
                            color=color, label=label)
        axes[0, 1].semilogy(epochs, series(rows, 'probe_mask_history_moving_probability_change'),
                            color=color, label=label)
        axes[1, 0].plot(epochs, 100*series(rows, 'probe_mask_history_moving_iou_drop'),
                        color=color, label=label)
        gamma = series(rows, 'gamma_mean_abs')
        axes[1, 1].plot(epochs, gamma/gamma[0], color=color, label=label)
    axes[0, 0].set(title='Relativer Gradient: CA und MLP im Vergleich',
                   ylabel='RMS(History) / RMS(Current), logarithmisch')
    axes[0, 1].set(title='Vorhersageänderung durch Maskieren der History',
                   ylabel='Mittleres |Δp(moving)| (logarithmisch)')
    axes[1, 0].set(title='IoU-Verlust durch Maskieren der History bleibt winzig',
                   ylabel='IoU-Verlust [Prozentpunkte]')
    axes[1, 0].axhline(0, color='black', lw=.7)
    axes[1, 1].set(title='γ allein erklärt den zeitlichen Verlauf nicht',
                   ylabel='Mittleres |γ| relativ zu Epoche 1')
    axes[1, 1].axhline(1, color='black', lw=.7)
    for ax in axes.flat:
        ax.set(xlabel='Epoche', xlim=(1, 100))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Echte Trainingsgradienten und gepaarte History-Ablationen · 192 Samples/Epoche', fontsize=14)
    for suffix in ('png', 'svg'):
        fig.savefig(root/f'history_influence_and_gamma_all_epochs.{suffix}', dpi=180)
    plt.close(fig)

    lines = ['# History-Bottleneck über das gesamte Training', '',
        '**Der relative History-Gradient nimmt bei A im Verlauf weiter ab. Er ist bereits '
        'in der ersten aufgezeichneten Epoche extrem klein. Ein anfangs erheblicher und '
        'erst später verlorener MOS-Beitrag ist in diesen Messungen nicht erkennbar.**', '',
        '## Was genau aufgezeichnet wurde', '',
        'Run A 9196 (CA) und Kontrolllauf B 9231 (Concat-MLP), jeweils Epochen 1–100. '
        'Gemessen wird der echte Backward-Gradient des MOS-Loss bezüglich der encodierten '
        'Bottleneck-Features. Es handelt sich nicht um getrennte Encoder-Parametergradienten: '
        'Die Encodergewichte sind geteilt. RMS bedeutet sqrt(Summe Gradient² / Anzahl Elemente). '
        'Die Epocheneinträge aggregieren die ausgewählten Batches über die Prozesse; '
        'AMP-/Akkumulationsskalierung wird in der Messung korrigiert.', '',
        'Gemessen wurde alle 100 lokalen Microbatches, insgesamt 24 Batches bzw. 192 '
        'Samples pro Epoche. Alle 100 Aggregate sind dargestellt; zwischen den Messbatches '
        'gibt es keine gespeicherten Detailwerte. Die gepaarten Funktionsproben bleiben '
        'im Trainingsmodus und verwenden dieselben encodierten Features bei restauriertem '
        'RNG-/BatchNorm-Zustand. Run D hat keine entsprechenden Trainingsaufzeichnungen.', '',
        '![Alle Bottleneck-Gradienten](A_bottleneck_gradients_all_epochs.png)', '',
        '## Zahlen für Run A', '',
        '| Epoche | Updates am Epochenende | Current RMS | History RMS | History/Current RMS |',
        '|---:|---:|---:|---:|---:|']
    for ep in (1, 5, 10, 20, 50, 70, 84, 100):
        r = a[ep-1]
        lines.append(f"| {ep} | {ep*updates_per_epoch} | {sci(r['train_usage_current_bottleneck_grad_rms'])} | "
                     f"{sci(r['train_usage_history_bottleneck_grad_rms'])} | "
                     f"{sci(r['train_usage_history_to_current_bottleneck_grad_rms_ratio'])} |")
    s = summary['9196']
    lines += ['', f"Das Verhältnis sinkt von Epoche 1 bis 100 um Faktor "
        f"{s['first_to_last_ratio_decline_factor']:.2f}. Der Median der ersten zehn Epochen "
        f"liegt um Faktor {s['early10_to_last10_ratio_decline_factor']:.2f} über dem Median "
        'der letzten zehn Epochen. Die Quotienten sind Sensitivitätsverhältnisse an '
        'Features, keine prozentualen Anteile an der Modellentscheidung.', '',
        'Die absoluten History-Gradienten fallen nicht monoton: In Epochen 11–30 sind '
        'sie im Median höher als in Epochen 1–10. Der höchste absolute Wert liegt sogar '
        f"in Epoche {s['absolute_history_peak_epoch']}; dort steigt auch der Current-Gradient "
        'stark. Darum darf ein kleiner werdender History/Current-Quotient nicht mit einem '
        'in jedem Schritt fallenden absoluten History-Gradienten gleichgesetzt werden.', '',
        '## Hat History anfangs einen höheren funktionalen Einfluss?', '',
        'Im kleinen numerischen Sinn ja: Bei A ändert das Maskieren der History in '
        f"Epoche 1 die Moving-Wahrscheinlichkeit im Mittel um "
        f"{sci(s['probability_change_first'])}, in Epoche 100 nur noch um "
        f"{sci(s['probability_change_last'])}. Die Klassifikationsleistung reagiert aber "
        f"über alle Epochen höchstens um {s['max_absolute_history_mask_iou_loss_pp']:.6f} "
        'Prozentpunkte IoU (Absolutbetrag; die Änderung kann beide Vorzeichen haben). '
        'Die bereits gespeicherten Val08-Ablationen des besten Checkpoints ergänzen '
        'dies: History entfernen verändert die Point-IoU dort gar nicht.', '',
        'B zeigt denselben Grundeffekt trotz anderer Fusion: Der History/Current-Quotient '
        f"sinkt zwischen Epoche 1 und 100 um Faktor {summary['9231']['first_to_last_ratio_decline_factor']:.2f}. "
        'Er steigt zunächst bis ungefähr Epoche 20 und fällt anschließend. Sein mittleres '
        '|γ| ist am Ende größer als am Anfang. Der Rückgang der History-Sensitivität '
        'lässt sich somit nicht allgemein mit einem stetig sinkenden γ erklären.', '',
        '![Einfluss und Skalierung](history_influence_and_gamma_all_epochs.png)', '',
        '## Warum dieser Pfad schwach werden kann', '',
        'Im implementierten Modell gilt am Bottleneck vereinfacht `Z = Current + γ · Δ(Current, History)`. '
        'History erreicht den Decoder nur über diesen skalierten Fusionspfad. Der Gradient '
        'bezüglich History enthält daher γ und die Ableitungen der Fusion. Current hat '
        'zusätzlich den direkten Additionspfad und vier eigene Decoder-Skips. γ startet '
        'bereits mit 0,001. Diese Architektur liefert eine konkrete Erklärung für die '
        'schwachen History-Gradienten von Anfang an und erlaubt dem Modell, die Aufgabe '
        'weitgehend mit Current zu lösen.', '',
        'Das ist eine durch Architektur und Messungen gestützte Erklärung, noch kein '
        'kontrollierter Nachweis, welcher Faktor den Rückgang verursacht. Bei A sinkt '
        'das mittlere |γ| von etwa 0,000994 auf 0,000726, deutlich weniger stark als der '
        'Gradientenquotient. Zusätzlich wirken die gelernten Fusionsableitungen, '
        'Feature-Skalierungen und die sich ändernde Loss-Sensitivität. Die insgesamt '
        'rückläufige Bedeutung lässt sich nicht ausschließlich γ zuordnen.', '',
        '## Antwort auf die Hypothese', '',
        'Die Messungen zeigen **anfangs bereits schwache History-Sensitivität, die relativ '
        'zu Current im Verlauf weiter abnimmt**. Sie zeigen keinen nennenswerten '
        'History-Nutzen zu Beginn, der erst durch viele Epochen verloren geht. Für die '
        'aufgezeichneten Epochen spricht das gegen die Erwartung, dass bloß längeres '
        'Training den History-Pfad aktiviert.', '',
        'Epoche 1 ist allerdings ein Aggregat über Messbatches im gesamten ersten '
        'Epochenverlauf; sie ist keine isolierte Messung bei Initialisierung. Die '
        'allerersten einzelnen Optimierungsschritte sind nachträglich nicht auflösbar. '
        'Für diese engere Frage wäre ein kurzer neuer Diagnoselauf mit Logging vor '
        'dem ersten Update und anschließend pro Schritt nötig. Für einen kausalen '
        'Architekturtest sollten dabei zuerst Fusionsskalierung und der direkte '
        'Current-Pfad gezielt variiert werden; weitere 100 Epochen mit unverändertem '
        'Aufbau beantworten diese Frage nicht.', '',
        '## Daten', '',
        '`all_epochs.csv` enthält alle 200 Epocheneinträge für A/B mit absoluten '
        'Gradienten, Quotienten, Aktivierung×Gradient-Quotient, Optimierungsschritten '
        'und Funktionsproben. `summary.json` enthält Anfang/Ende, Zeitfenster-Mediane '
        'und Extremwerte. Quellen sind die unveränderten `9196_epochs.csv` und '
        '`9231_epochs.csv` im übergeordneten Auswertungsverzeichnis. Es wurden keine '
        'Trainingsläufe gestartet und keine Modellparameter verändert.', '']
    (root/'README.md').write_text('\n'.join(lines))
    print(root/'README.md')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
