#!/usr/bin/env python3
"""Run or inspect the matched A–C History training study."""

import argparse
import copy
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import torch
import yaml

from temporal_mos_short_core import (
    MEASUREMENT_STEPS, VARIANTS, batches_for_groups, build_variant, evaluate_synthetic,
    materialize_pairs, pair_summary, sample_indices, train_updates, training, write_rows,
)
from temporal_mos_short_pilot import PILOT_BATCH, PILOT_GRID, TRAIN_CLIPS, VAL_CLIPS, run_real_pilot
from train_history_testbed import state_hash
from helper.history_testbed import configure_loss_protocol, file_sha256, write_json


ROOT = Path(__file__).resolve().parents[1]
SCENE_SEEDS = {'train': 700, 'val': 100700}
PAIR_COUNTS = {'overfit': 8, 'generalization': 64, 'val': 32}
PAIR_BATCH = 8
SOLVED_RATE = .90
BASE_ARMS = ('A', 'B', 'C')
COUNTERPROBES = ('B_fixed', 'C_scaled', 'C_high')


def configuration(args):
    real = yaml.safe_load(args.train_config.read_text())
    real['model_params'].update(grid_height=32, grid_width=256)
    real['mos_model_params'].update(
        name='salsanext_temporal_e2e', backbone_variant='legacy', temporal_fusion='cross_attention',
        gamma_init=.001, temporal_skip2=False, movable_branch='shared_decoder', semantic_fusion='none')
    real['mos_auxiliary'] = {'enabled': False}
    real['mos_augmentation'] = {'mode': 'none'}
    real['mos_data_params'].pop('temporal_offset_sampling', None)
    if (real['mos_data_params']['input_mode'], real['mos_data_params']['previous_offsets'],
            real['mos_data_params']['projection_mode']) != ('range_xyz_intensity', [8], 'lmnet'):
        raise ValueError('The comparison requires XYZRI, LMNet projection and the fixed offset 8')
    real['mos_train_params'].update(amp=False, num_workers=0, gradient_accumulation=1, clip_grad_norm=0.)
    if args.dataset_root is not None:
        real['dataset_path'] = str(args.dataset_root.resolve())
    synthetic = copy.deepcopy(real)
    configure_loss_protocol(synthetic, 'balanced_object', 'synthetic')
    return synthetic, real


def make_plans(seeds, updates):
    return {task: {str(seed): batches_for_groups(PAIR_COUNTS[task], PAIR_BATCH // 2, updates, seed)
                   for seed in seeds} for task in ('overfit', 'generalization')}


def common_initialization(model):
    return state_hash({key: value for key, value in model.state_dict().items()
                       if key.startswith(('encoder.', 'temporal.')) and key != 'temporal.gamma'})


def synthetic_arm(cfg, task, variant, seed, device, datasets, plan, output, traces, pair_rows, hashes, initial_state):
    model = build_variant(cfg, variant, seed, initial_state)
    if variant in BASE_ARMS + COUNTERPROBES:
        digest = common_initialization(model)
        if digest != hashes.setdefault(str(seed), digest):
            raise RuntimeError(f'Common initial weights differ for {variant}, seed {seed}')
    model.to(device)
    training.seed_all(seed + 10000, True)
    dataset = datasets['train']
    if task == 'overfit':
        dataset = tuple(tensor[:2 * PAIR_COUNTS[task]] for tensor in dataset)
    splits = {'train': dataset}
    if task == 'generalization':
        splits['val'] = datasets['val']
    print(f'[{task}] {variant} seed={seed}, {len(plan)} updates', flush=True)

    def measure(step, trace, info):
        model.eval()
        row = dict(task=task, variant=variant, seed=seed, step=step, **info)
        for split, tensors in splits.items():
            fixed = []
            evaluated, diagnostics = evaluate_synthetic(model, tensors, trace, SCENE_SEEDS[split], PAIR_BATCH, fixed)
            pair_rows.extend(dict(task=task, split=split, variant=variant, seed=seed, step=step, **result)
                             for result in evaluated + fixed)
            row.update({f'{split}_{key}': value for key, value in dict(pair_summary(evaluated), **diagnostics).items()})
        traces.append(row)
        write_rows(output / 'train_trace.csv', traces)
        write_rows(output / 'pair_results.csv', pair_rows)
        summary = f'train={row["train_both_correct"]}/{row["train_pairs"]}'
        if 'val_pairs' in row:
            summary += f' val={row["val_both_correct"]}/{row["val_pairs"]}'
        print(f'  step {step}: {summary}', flush=True)

    train_updates(model, cfg, device, plan, lambda ids: tuple(t[sample_indices(ids)] for t in dataset[:4]), measure)


def endpoints(traces, task, variant, updates):
    return [r for r in traces if (r['task'], r['variant'], r['step']) == (task, variant, updates)]


def qualified(traces, variant, updates):
    rows = endpoints(traces, 'generalization', variant, updates)
    return bool(rows) and all(row['val_pair_rate'] >= SOLVED_RATE for row in rows)


def choose_followup(traces, updates):
    control_ok = (qualified(traces, 'range_mlp', updates)
                  and all(r['train_pair_rate'] == 1 for r in endpoints(traces, 'overfit', 'range_mlp', updates))
                  and all(r['train_pair_rate'] == 0 and r['val_pair_rate'] == 0
                          for r in endpoints(traces, 'generalization', 'current_only', updates)))
    if not control_ok:
        return False, None, 'Die Positiv- oder Negativkontrolle verfehlt das vorab festgelegte Kriterium.'
    if qualified(traces, 'C', updates) and not any(qualified(traces, v, updates) for v in ('A', 'B')):
        return True, 'C_scaled', 'C löst gehaltene Paare reproduzierbar. Dieselbe Auslese erhält in der Gegenprobe gamma × delta.'
    if qualified(traces, 'B', updates) and not qualified(traces, 'A', updates):
        return True, None, 'B übertrifft A auf getrennten Szenen. A und B unterscheiden sich beim Start nur in Gamma. Der reale Pilot prüft den Nutzen der stärkeren Initialisierung.'
    if any(qualified(traces, v, updates) for v in BASE_ARMS):
        return True, None, 'Mindestens eine Basisvariante löst gehaltene Paare reproduzierbar. Der reale Pilot prüft den Nutzen korrekter History.'
    b = endpoints(traces, 'generalization', 'B', updates)
    if all(r['gamma_abs_mean'] <= .01 and abs(r['val_median_margin_gap']) < .01
           and r['val_mask_logit_margin_rms'] < .01 for r in b):
        return True, 'B_fixed', 'B fällt auf mittleres |gamma| ≤ 0,01 zurück. Die Gegenprobe hält gamma bei 0,1 fest.'
    if max(r['train_both_correct'] for r in endpoints(traces, 'overfit', 'C', updates)) < 4:
        return True, 'C_high', 'C löst in beiden Seeds weniger als vier der acht Trainingspaare. Die Gegenprobe nutzt denselben Vergleich und Kopf auf dem höher aufgelösten dritten Encoder-Skip.'
    return True, None, 'Der Vergleich erreicht das Kriterium für getrennte Szenen nicht. Die Paar- und Szenendaten bleiben die Basis für die Generalisierungsanalyse.'


def best_candidate(traces, updates, followup):
    candidates = [v for v in BASE_ARMS + ((followup,) if followup else ()) if qualified(traces, v, updates)]
    if not candidates:
        return None
    return max(candidates, key=lambda v: min(r['val_pair_rate'] for r in endpoints(traces, 'generalization', v, updates)))


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def format_metric(x):
    return '–' if x is None else f'{x:.3g}'


def report(output, metadata, traces, followup, finding, candidate, pilot, pilot_note):
    updates = metadata['synthetic_updates']
    lines = ['# Analyse des MOS-Kurztrainings', '', finding, '',
             '## Paarleistung nach dem letzten Update', '',
             '| Variante | Seed | 8 Trainingspaare | 64 Trainingspaare | 32 gehaltene Paare | Gehaltene Paare richtig geordnet | Median der Margin-Differenz |',
             '|---|---:|---:|---:|---:|---:|---:|']
    if traces and not metadata['pilot_only']:
        for row in (r for r in traces if r['task'] == 'generalization' and r['step'] == updates):
            variant, seed = row['variant'], row['seed']
            fit = next(r for r in endpoints(traces, 'overfit', variant, updates) if r['seed'] == seed)
            lines.append(f'| {variant} | {seed} | {fit["train_both_correct"]}/8 | '
                         f'{row["train_both_correct"]}/64 | {row["val_both_correct"]}/32 | '
                         f'{row["val_ordered_rate"]:.1%} | {row["val_median_margin_gap"]:.3g} |')
        steps = ', '.join(map(str, metadata['measurement_steps']))
        lines += ['', '## Lernkurven und MOS-Gradienten', '',
                  f'Paarquote über die Updates {steps}. Die beiden Werte je Messpunkt im Generalisierungslauf sind Training und Validierung.', '',
                  '| Variante | Seed | Überanpassung, gelöste Paare | Generalisierung, gelöste Paare |',
                  '|---|---:|---|---|']
        variants = BASE_ARMS + ((followup,) if followup else ())
        for variant in variants:
            for seed in metadata['seeds']:
                groups = [[r for r in traces if (r['task'], r['variant'], r['seed']) == (task, variant, seed)]
                          for task in ('overfit', 'generalization')]
                fit = ', '.join(str(r['train_both_correct']) for r in groups[0])
                general = ', '.join(f'{r["train_both_correct"]}/{r["val_both_correct"]}' for r in groups[1])
                lines.append(f'| {variant} | {seed} | {fit} | {general} |')
        lines += ['', '| Variante | Seed | RMS ∂L/∂delta, Schritt 1 | RMS ∂L/∂fused, Schritt 1 | RMS ∂L/∂History-Feature, Schritt 1 | RMS Gamma-Gradient, Schritt 1 | Mittelwert abs(Gamma), letzter Schritt |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for variant in variants:
            for final in endpoints(traces, 'generalization', variant, updates):
                initial = next(r for r in endpoints(traces, 'generalization', variant, 1) if r['seed'] == final['seed'])
                measure_keys = ('delta_grad_rms', 'fused_grad_rms', 'history_grad_rms', 'gamma_grad_rms')
                values = [format_metric(initial.get(key)) for key in measure_keys]
                lines.append('| ' + ' | '.join([variant, str(final['seed']), *values,
                                              format_metric(final.get('gamma_abs_mean'))]) + ' |')
        lines += ['', '| Variante | Seed | Feature-Raster | Gültige Objektzellen im Mittel | History-Verschiebung in Feature-Zellen | RMS Δdelta | RMS nach Gamma |',
                  '|---|---:|---|---:|---:|---:|---:|']
        for variant in variants:
            for row in endpoints(traces, 'generalization', variant, updates):
                feature = f'{row["val_feature_height"]} × {row["val_feature_width"]}'
                keys = ('val_feature_object_cells_mean', 'val_synthetic_azimuth_shift_feature_cells',
                        'val_pair_delta_rms', 'val_pair_scaled_delta_rms')
                lines.append('| ' + ' | '.join([variant, str(row['seed']), feature,
                                              *(format_metric(row.get(key)) for key in keys)]) + ' |')
        lines += ['', 'Die Gradienten stammen aus dem MOS-Loss im regulären FP32-Trainingsgraphen. Der History-Gradient misst den Eingang der zeitlichen Attention. Die BatchNorm des gemeinsamen Encoders sieht beide Frames gemeinsam. A gegen B isoliert die Gamma-Initialisierung. C ändert Kopf, Current-Einspeisung und Gradientenpfad gemeinsam. Der MOS-Kopf von C enthält indirekt Current-Information aus dem Vergleich selbst, daher sind die Maskierungsinterventionen weiterhin entscheidend.',
                  'Die CSV protokolliert je Messpunkt den aktuellen MOS-Loss, die History- und Gamma-Pfade, die Optimizer-Zugehörigkeit und tatsächliche Schritte. Die Ablationen und das wiederholte Forward wurden auf dem ersten festen Batch jedes Splits im Eval-Modus gemessen. Die regulären Paarquoten umfassen den gesamten Split.']
    lines += ['', '## Realer Pilot und Architekturentscheidung', '', pilot_note]
    for row in pilot:
        full, masked = row['totals']['full'], row['totals']['mask_history']
        low, high = row['full_minus_mask_conditional_95']
        delta = 100 * row['full_minus_mask_iou']
        lines += ['', f'- {row["variant"]} auf {row["frames"]} Frames in {row["clips"]} Clips. '
                  f'Echte History liefert Moving-IoU {full["point_moving_iou"]:.2%}, Recall {full["point_moving_recall"]:.2%} '
                  f'und Precision {full["point_moving_precision"]:.2%}. Maskierte History liefert Moving-IoU '
                  f'{masked["point_moving_iou"]:.2%}. Differenz {delta:+.4f} Prozentpunkte '
                  f'(Clip-Bootstrap {100*low:+.4f} bis {100*high:+.4f}). '
                  f'Echte History korrigiert {masked["moving_corrected_by_true_history"]} bewegte und '
                  f'{masked["static_corrected_by_true_history"]} statische Punkte und führt '
                  f'{masked["moving_new_errors_with_true_history"]} bzw. {masked["static_new_errors_with_true_history"]} neue Fehler ein.']
    real_candidate = next((p for p in pilot if p['variant'] == candidate), None)
    if real_candidate and real_candidate['full_minus_mask_conditional_95'][0] > 0:
        conclusion = f'{candidate} ist als nächster Fusionskandidat begründet. Die Pilotunsicherheit gilt für diese vier ausgewählten Clips.'
    elif candidate:
        conclusion = f'{candidate} bleibt der Kandidat aus dem synthetischen Test. Für die Fusion fehlt ein hinreichend klarer realer Nutzen.'
    else:
        conclusion = 'A bleibt die Vergleichsreferenz. Für die Übernahme eines gelernten zeitlichen Zweigs in die Fusion fehlt ein reproduzierbarer Paar-Erfolg.'
    lines += ['', conclusion, '', '## Reproduktion', '',
              f'Basiscommit `{metadata["commit"]}`. CUDA-Gerät und Prüfsummen des Arbeitsstands stehen in `protocol.json`.',
              f'Die Szenen-Seeds sind 700 und 100700. Trainings-Seeds `{metadata["seeds"]}`. '
              f'Budget {updates} Updates auf 32 × 256 bei Batchgröße 8. Zwei Mitglieder eines Paares teilen denselben Batch. '
              'Der zweite Trainingsseed nutzt dieselben Szenen. Gemeinsame Gewichte sind je Seed gehasht, '
              'die festen Batchsequenzen stehen in `batch_plan.json`. Positivkontrolle und Modellentscheidung verwenden dieselbe 0,5-Schwelle. '
              'Die vorab festgelegte Kandidatenschwelle sind mindestens 90 % gelöste gehaltene Paare je Seed.',
              '', '```sh', metadata['command'], '```', '',
              'Die Dateien `train_trace.csv` und `pair_results.csv` enthalten die Einzelmessungen. '
              'Der vorangegangene Checkpoint mit semantischem Gate ist als Vorbefund in `Diagnose_zeitlicher_Scanvergleich.md` dokumentiert.']
    (output / 'Analyse_Kurztraining.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args):
    output = args.output.resolve()
    status_file = output / 'status.json'
    if status_file.exists():
        raise FileExistsError(status_file)
    job_id = os.environ.get('SLURM_JOB_ID') or f'local-{os.getpid()}'
    status = dict(job_id=job_id, pid=os.getpid(), state='RUNNING', started_at=stamp())
    write_json(status_file, status)
    try:
        execute(args, output)
    except BaseException as exc:
        write_json(status_file, dict(status, state='FAILED', finished_at=stamp(), error=f'{type(exc).__name__}: {exc}'))
        raise
    write_json(status_file, dict(status, state='COMPLETED', finished_at=stamp()))
    print(f'[COMPLETED] {job_id} {output}', flush=True)


def execute(args, output):
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    synthetic, real = configuration(args)
    updates = 2 if args.smoke else args.synthetic_updates
    seeds = args.seeds[:1] if args.smoke else args.seeds
    metadata = dict(
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        command=shlex.join([sys.executable, *[x for x in sys.argv if x != '--worker']]),
        source_sha256={str(path.relative_to(ROOT)): file_sha256(path) for path in
                       [Path(__file__).resolve(), ROOT/'tools/temporal_mos_short_core.py',
                        ROOT/'tools/temporal_mos_short_pilot.py', ROOT/'src/models/range_view_local_temporal_attention.py']},
        original_config=str(args.train_config.resolve()), original_config_sha256=file_sha256(args.train_config),
        device=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        torch=torch.__version__, numpy=np.__version__, precision='float32',
        seeds=seeds, scene_seeds=SCENE_SEEDS, pair_counts=PAIR_COUNTS, pair_batch=PAIR_BATCH,
        measurement_steps=sorted({s for s in MEASUREMENT_STEPS if s <= updates} | {updates}), synthetic_updates=updates,
        pilot_only=args.pilot_only, real_updates=args.real_updates, real_train_clips=TRAIN_CLIPS,
        real_val_clips=VAL_CLIPS, real_batch=PILOT_BATCH, real_grid=PILOT_GRID,
        real_backprojection='direct LMNet, usable labeled points; no KNN',
        synthetic_pair_success_threshold=SOLVED_RATE)
    write_json(output / 'protocol.json', metadata)
    real['model_params'].update(grid_height=PILOT_GRID[0], grid_width=PILOT_GRID[1])
    (output / 'config.yaml').write_text(yaml.safe_dump(dict(synthetic=synthetic, real=real), sort_keys=False))
    print(f'[start] {metadata["device"]}, commit {metadata["commit"]}', flush=True)
    traces, pairs, hashes = [], [], {}
    plans = make_plans(seeds, updates)
    write_json(output / 'batch_plan.json', plans)
    followup, candidate = None, args.pilot_only
    finding = 'Separater realer Pilot.'
    if not args.pilot_only:
        initial_states = {seed: build_variant(synthetic, 'A', seed).state_dict() for seed in seeds}
        datasets = {split: materialize_pairs(synthetic, n, SCENE_SEEDS[split], device)
                    for split, n in (('train', PAIR_COUNTS['generalization']), ('val', PAIR_COUNTS['val']))}
        for task, by_seed in plans.items():
            for seed in seeds:
                for variant in VARIANTS:
                    synthetic_arm(synthetic, task, variant, seed, device, datasets,
                                  by_seed[str(seed)], output, traces, pairs, hashes, initial_states[seed])
        if args.smoke:
            finding = 'Kurzer technischer Durchlauf mit zwei Updates.'
        else:
            controls_valid, followup, finding = choose_followup(traces, updates)
            print(f'[analysis] {finding}', flush=True)
            if followup:
                for task, by_seed in plans.items():
                    for seed in seeds:
                        synthetic_arm(synthetic, task, followup, seed, device, datasets,
                                      by_seed[str(seed)], output, traces, pairs, hashes, initial_states[seed])
            candidate = best_candidate(traces, updates, followup) if controls_valid else None
        del datasets
    metadata['common_initialization_sha256'] = hashes
    pilot, pilot_note = [], 'Der reale Pilot war an das Bestehen der synthetischen Kandidatenschwelle gebunden.'
    if candidate:
        try:
            pilot, plans['real'] = run_real_pilot(
                real, args.dataset_root or Path(real['dataset_path']), device,
                candidate, seeds[0], args.real_updates, output, traces)
            arms = 'A' if candidate == 'A' else f'A und {candidate}'
            pilot_note = (f'Realer Pilot {arms} mit {args.real_updates} Updates, '
                          'Offset 8, regulärem pixelweisem MOS-Loss und direkter LMNet-Rückprojektion. '
                          'Die Clips aus Sequenz 08 wurden komplett zurückgehalten.')
        except FileNotFoundError as exc:
            pilot_note = f'Der reale Pilot benötigt lokale Rohdaten. Fehlender Pfad: {exc}.'
            pilot_note += f' Aufruf mit verfügbarem Datensatz: `{metadata["command"]} --pilot-only {candidate}`, mit neuem Ausgabepfad.'
    write_json(output / 'protocol.json', metadata)
    write_json(output / 'batch_plan.json', plans)
    write_json(output / 'summary.json', dict(candidate=candidate, followup=followup, finding=finding,
                                             pilot=pilot, pilot_note=pilot_note))
    report(output, metadata, traces, followup, finding, candidate, pilot, pilot_note)


def proc_stat(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[0], fields[19]
    except FileNotFoundError:
        return None, None


def inspect(output):
    output = output.resolve()
    job = json.loads((output / 'job.json').read_text())
    path = output / 'status.json'
    status = json.loads(path.read_text()) if path.exists() else {'state': 'STARTING'}
    state, start = proc_stat(job['pid'])
    if status['state'] in {'RUNNING', 'STARTING'} and (state in {None, 'Z'} or start != job['process_start_ticks']):
        status.update(state='EXITED_WITHOUT_FINAL_STATUS', error='Check run.log for the last message')
    print(json.dumps(dict(job, **status), indent=2))


def detach(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    log = output / 'run.log'
    arguments = [x for x in sys.argv[1:] if x != '--detach']
    with log.open('x') as stream:
        worker = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), *arguments, '--worker'],
                                  cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                  start_new_session=True)
    job = dict(job_id=f'local-{worker.pid}', pid=worker.pid, launched_at=stamp(),
               launch_command=shlex.join([sys.executable, *sys.argv]),
               process_start_ticks=proc_stat(worker.pid)[1], run_dir=str(output), log=str(log),
               train_trace=str(output / 'train_trace.csv'), pair_results=str(output / 'pair_results.csv'),
               report=str(output / 'Analyse_Kurztraining.md'), conditional_real_pilot=str(output / 'real_pilot.csv'))
    write_json(output / 'job.json', job)
    write_json(output.parent / 'latest.json', job)
    print(json.dumps(job, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-config', type=Path)
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43])
    parser.add_argument('--synthetic-updates', type=int, default=200)
    parser.add_argument('--real-updates', type=int, default=300)
    parser.add_argument('--pilot-only', choices=BASE_ARMS + COUNTERPROBES)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--status', type=Path, help='Inspect an existing detached run directory')
    args = parser.parse_args()
    if args.status:
        inspect(args.status)
        return
    if not args.train_config or not args.output:
        parser.error('--train-config and --output are required for a new run')
    if min(args.synthetic_updates, args.real_updates) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Use positive update budgets and distinct seeds')
    if args.smoke and args.pilot_only:
        parser.error('Use either --smoke or --pilot-only')
    if args.detach:
        detach(args.output)
        return
    if not args.worker:
        args.output.mkdir(parents=True, exist_ok=False)
    run(args)


if __name__ == '__main__':
    main()
