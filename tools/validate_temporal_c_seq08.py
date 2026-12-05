#!/usr/bin/env python3
"""Extend the saved C comparison to a frozen sequence and a second seed."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from compare_temporal_c_resolution import artifact, diagnostic_batch
from helper.history_testbed import file_sha256, write_json
from helper.mos_benchmark_eval import point_counts, point_metrics
from run_temporal_mos_short_training import inspect, proc_stat, stamp
from temporal_c_resolution import (
    ATOL, CLASSES, MODES, ROOT, VARIANTS, ValidationInputs, check_neighborhood,
    load_archive, logits, make_model, model_config, variant_options, write_npz,
)
from temporal_c_resolution_analysis import COUNT_KEYS, DIAGNOSTICS, verify_artifact
from temporal_c_seq08_analysis import evaluate_summaries
from temporal_c_seq08_data import ExactAPSpool, SEEDS, SequenceInputs, freeze_frame_manifest, load_json, original_frames, weighted_counts
from temporal_mos_short_core import build_variant, train_updates, training, write_rows
from temporal_mos_short_pilot import coverage, load_real
from train_history_testbed import state_hash


SCRIPT = Path(__file__).resolve()
DEFAULT_COMPARISON = ROOT/'experiments/temporal_c_resolution/run_20261202T150551Z'
DEFAULT_DATASET = ROOT/'data/datasets/SemanticKitti'


def relevant_sources():
    return [SCRIPT, *(ROOT/p for p in (
        'tools/temporal_c_seq08_data.py', 'tools/temporal_c_seq08_analysis.py',
        'tools/temporal_c_resolution.py', 'tools/temporal_c_resolution_analysis.py', 'tools/temporal_mos_short_core.py',
        'tools/temporal_mos_short_pilot.py', 'tools/train_temporal_mos_e2e.py',
        'tools/evaluate_mos_benchmark.py', 'src/helper/mos_projection.py', 'src/helper/mos_point_projection.py',
        'src/models/range_view_local_temporal_attention.py', 'src/mos_models/salsanext_parts.py',
    ))]


def command(*args):
    return [sys.executable, '-u', str(SCRIPT), *map(str, args)]


def read_comparison(path):
    manifest = load_json(path/'manifest.json')
    return manifest, load_json(verify_artifact(path, manifest['protocol']))


def prepare(args):
    root = args.output
    comparison = args.comparison.resolve()
    parent, prior = read_comparison(comparison)
    if prior['seed'] != 42 or prior['updates'] != 300 or prior['smoke']:
        raise ValueError('Expected the completed Seed-42 comparison at 300 updates')
    archive_path = Path(prior['archive'])
    cfg, plan, train_clips, val_clips, archived = load_archive(archive_path)
    if plan != load_json(verify_artifact(comparison, parent['batch_plan'])):
        raise ValueError('The two archival batch plans differ')
    for arm in VARIANTS:
        if model_config(cfg, arm) != prior['effective_config'][arm]:
            raise ValueError(f'Saved configuration differs for {arm}')
    reader = SequenceInputs(args.dataset_root, cfg, archived)
    fixed = freeze_frame_manifest(reader, original_frames(comparison, parent))
    write_json(root/'frame_donor_manifest.json', fixed)
    write_rows(root/'frame_donor_manifest.csv', fixed['rows'])
    write_rows(root/'uebersprungene_frames.csv', fixed['skipped_frames'])
    write_json(root/'batch_plan.json', plan)
    replay = root/'replay'
    commands = {
        'run': shlex.join(command('run', '--output', root, '--comparison', comparison,
                                  '--dataset-root', args.dataset_root.resolve(), '--device', args.device, '--detach',
                                  *(['--smoke'] if args.smoke else []))),
        'evaluate42': shlex.join(command('evaluate', '--output', root, '--seed', 42, '--results', replay/'seed_42')),
        'train43_coarse': shlex.join(command('train43', '--output', root, '--variant', VARIANTS[0])),
        'train43_fine': shlex.join(command('train43', '--output', root, '--variant', VARIANTS[1])),
        'evaluate43': shlex.join(command('evaluate', '--output', root, '--seed', 43, '--results', replay/'seed_43')),
        'summarize_replay': shlex.join(command('summarize', '--output', root, '--results', replay)),
    }
    meta = dict(comparison=str(comparison), comparison_manifest_sha256=file_sha256(comparison/'manifest.json'),
                archive=str(archive_path), dataset_root=str(args.dataset_root.resolve()), device=args.device,
                seed_42_source_checkpoints={k: v['checkpoint'] for k, v in parent['variants'].items()},
                updates=1 if args.smoke else 300, batch_size=4, smoke=args.smoke, seeds=SEEDS, training_rng_seed_43=10043,
                train_clips=train_clips, val_clips=val_clips, effective_configs=prior['effective_config'],
                optimizer=prior['optimizer'], reference_point_metrics_sha256=file_sha256(comparison/'frame_metriken.csv'),
                frame_manifest_sha256=file_sha256(root/'frame_donor_manifest.json'),
                batch_plan_sha256=file_sha256(root/'batch_plan.json'),
                code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                code_sha256={str(p.relative_to(ROOT)): file_sha256(p) for p in relevant_sources()},
                torch=str(torch.__version__), numpy=np.__version__, classes=CLASSES, modes=MODES,
                evaluation_batch_size=1, commands=commands)
    write_json(root/'protocol.json', meta)
    print(f'[manifest] {len(fixed["rows"])} eligible, {len(fixed["skipped_frames"])} skipped · '
          f'{len({r["block"] for r in fixed["rows"]})} blocks', flush=True)


def context(root):
    meta = load_json(root/'protocol.json')
    for source, digest in meta['code_sha256'].items():
        if file_sha256(ROOT/source) != digest:
            raise ValueError(f'Validation source changed after job preparation: {source}')
    comparison = Path(meta['comparison'])
    if (file_sha256(comparison/'manifest.json') != meta['comparison_manifest_sha256']
            or file_sha256(root/'frame_donor_manifest.json') != meta['frame_manifest_sha256']
            or file_sha256(root/'batch_plan.json') != meta['batch_plan_sha256']):
        raise ValueError('A source manifest or the frozen batch order changed')
    old, _ = read_comparison(comparison)
    cfg, _, train_clips, val_clips, archived = load_archive(Path(meta['archive']))
    fixed = load_json(root/'frame_donor_manifest.json')
    torch.set_num_threads(2)
    device = torch.device(meta['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    return meta, comparison, old, cfg, train_clips, val_clips, archived, fixed, device


def seed43_cfg(base, variant):
    cfg = model_config(base, variant)
    cfg['mos_train_params']['seed'] = 43
    return cfg


def train43(root, variant):
    meta, _, _, base, train_clips, val_clips, archived, _, device = context(root)
    output = root/'seed_43_training'/variant
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output/'checkpoint_final.pt'
    if checkpoint.exists():
        entry = load_json(output/'checkpoint_manifest.json')
        verify_artifact(root, entry['checkpoint'])
        verify_artifact(root, entry['pre_save_logits'])
        print(f'[train] reusing the completed Seed 43 checkpoint {variant}', flush=True)
        return
    cfg = seed43_cfg(base, variant)
    ab = model_config(base, VARIANTS[0])
    initial = build_variant(ab, 'A', 43).state_dict()
    coarse = make_model(seed43_cfg(base, VARIANTS[0]), VARIANTS[0], initial, seed=43)
    model = coarse if variant == VARIANTS[0] else make_model(cfg, variant, initial, seed=43)
    common = model.state_dict()
    coarse_state = coarse.state_dict()
    if set(common) - set(coarse_state) or any(not torch.equal(p, coarse_state[name]) for name, p in common.items()):
        raise ValueError('Initial common tensors differ under Seed 43')
    init = dict(coarse_initial_state_sha256=state_hash(coarse_state),
                common_initial_state_sha256=state_hash(common),
                omitted_state_keys=sorted(coarse_state.keys()-common.keys()),
                omitted_parameter_elements=sum(p.numel() for name, p in coarse.named_parameters() if name not in common),
                newly_dimensioned_parameters=[], model_seed=43, training_rng_seed=10043,
                rng_note='Fine truncates encoder after block 3; removed dropout draws can change later masks for common layers.')
    write_json(output/'initialization.json', init)
    model.to(device)
    dataset = Path(meta['dataset_root'])
    tensors, _ = load_real(cfg, dataset, train_clips, val_clips, device)
    archived_reader = ValidationInputs(dataset, cfg, archived)
    plan = load_json(root/'batch_plan.json')[:meta['updates']]
    training.seed_all(10043, True)
    print(f'[train] Seed 43 {variant} · {len(plan)} archived batches', flush=True)
    trace_rows = []

    def measure(step, _trace, info):
        if step == len(plan):
            model.eval()
            frames, probe = diagnostic_batch(archived_reader, device)
            native, full = logits(model, probe, variant_options(variant)['grid'])
            probe_file = output/'pre_save_logits.npz'
            write_npz(probe_file, frames=np.asarray(frames), modes=np.asarray(MODES), native=native, full=full)
            temporary = output/'checkpoint.tmp'
            torch.save(dict(model_state_dict=model.state_dict(), config=cfg, variant=variant,
                            variant_parameters=variant_options(variant), seed=43, updates=step, code_version=meta['code_commit'],
                            code_sha256=meta['code_sha256'], initial_state=init, training_pid=os.getpid(),
                            batch_plan_sha256=meta['batch_plan_sha256'], class_order=list(CLASSES),
                            effective_training=dict(batch_size=meta['batch_size'], optimizer=meta['optimizer'])), temporary)
            temporary.replace(checkpoint)
            entry = dict(variant=variant, seed=43, updates=step, training_pid=os.getpid(),
                         initialization=init, checkpoint=artifact(checkpoint, root), pre_save_logits=artifact(probe_file, root))
            write_json(output/'checkpoint_manifest.json', entry)
            print(f'[checkpoint] Seed 43 {variant} SHA-256 {entry["checkpoint"]["sha256"]}', flush=True)
        trace_rows.append(dict(seed=43, variant=variant, step=step, **info))
        write_rows(output/'train_trace.csv', trace_rows)
        print(f'  {variant} step {step}/{len(plan)} loss={info.get("training_loss", "initial")}', flush=True)

    train_updates(model, cfg, device, plan, lambda ids: tuple(t[ids] for t in tensors), measure)


def open_arm(root, variant, seed, meta, comparison, old, base, archived, device):
    if seed == 42:
        directory, entry = comparison, old['variants'][variant]
        expected_cfg, updates = model_config(base, variant), 300
    else:
        directory = root
        entry = load_json(root/'seed_43_training'/variant/'checkpoint_manifest.json')
        expected_cfg, updates = seed43_cfg(base, variant), meta['updates']
    checkpoint = verify_artifact(directory, entry['checkpoint'])
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (payload['seed'], payload['updates'], payload['variant'], payload['config'], payload['variant_parameters'],
            payload['class_order'], payload['batch_plan_sha256']) != (
            seed, updates, variant, expected_cfg, variant_options(variant), list(CLASSES), meta['batch_plan_sha256']):
        raise ValueError(f'Checkpoint provenance inconsistent for Seed {seed} {variant}')
    if payload['training_pid'] == os.getpid():
        raise ValueError('Evaluation must take place in a fresh process')
    model = make_model(expected_cfg, variant, seed=seed).to(device)
    model.load_state_dict(payload['model_state_dict'], strict=True)
    model.eval()
    points = ValidationInputs(Path(meta['dataset_root']), expected_cfg, archived)
    frames, batch = diagnostic_batch(points, device)
    check = check_neighborhood(variant)
    native, full = logits(model, batch, check['grid'])
    probe_file = verify_artifact(directory, entry['pre_save_logits'])
    with np.load(probe_file, allow_pickle=False) as probe:
        if probe['frames'].tolist() != frames or probe['modes'].tolist() != list(MODES):
            raise ValueError('Saved probe identity changed')
        difference = dict(native=float(np.max(np.abs(native-probe['native']))),
                          full=float(np.max(np.abs(full-probe['full']))))
    if any(v > ATOL for v in difference.values()):
        raise ValueError(f'Seed {seed} probe mismatch for {variant}: {difference}')
    check_meta = dict(checkpoint=str(checkpoint), sha256=entry['checkpoint']['sha256'], seed=seed,
                      strict_load=True, eval_pid=os.getpid(), training_pid=payload['training_pid'],
                      diag_frames=frames, atol=ATOL, rtol=0., max_abs_difference=difference, attention=check,
                      initialization=payload['initial_state'])
    return model, check_meta


def read_reference_counts(comparison, meta):
    path = comparison/'frame_metriken.csv'
    if file_sha256(path) != meta['reference_point_metrics_sha256']:
        raise ValueError('Original comparison counters changed')
    with path.open() as handle:
        return {(r['variant'], int(r['frame']), r['mode']): {k: int(r[k]) for k in COUNT_KEYS}
                for r in csv.DictReader(handle)}


def scored_rows(fixed, smoke):
    rows = fixed['rows']
    if not smoke:
        return rows
    return [r for r in rows if (r['subset'] == 'diagnostic' and r['current_frame'] % 12 in (0, 1))
            or r['current_frame'] in {8, 9, 510, 511, 2016, 3890, 4004, 4070}]


def prefetch(reader, rows):
    """Keep row order with two bounded CPU preparation workers."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = []
        iterator = iter(rows)
        for row in iterator:
            pending.append((row, pool.submit(reader.read_row, row)))
            if len(pending) >= 5:
                previous, job = pending.pop(0)
                yield previous, job.result()
        for row, job in pending:
            yield row, job.result()


@torch.inference_mode()
def evaluate(root, output, seed):
    meta, comparison, old, base, _, _, archived, fixed, device = context(root)
    output.mkdir(parents=True, exist_ok=False)
    models, reloads = {}, {}
    for variant in VARIANTS:
        models[variant], reloads[variant] = open_arm(root, variant, seed, meta, comparison, old, base, archived, device)
        print(f'[reload] Seed {seed} {variant} {reloads[variant]["max_abs_difference"]}', flush=True)
    initialization_key = 'reference_state_sha256' if seed == 42 else 'coarse_initial_state_sha256'
    if len({record['initialization'][initialization_key] for record in reloads.values()}) != 1:
        raise ValueError('The two variants did not verify against the same initialization')
    reader = SequenceInputs(Path(meta['dataset_root']), base, archived, fixed)
    reference = read_reference_counts(comparison, meta) if seed == 42 else None
    selected = scored_rows(fixed, meta['smoke'])
    diag = [r for r in selected if r['subset'] == 'diagnostic']
    other = [r for r in selected if r['subset'] == 'other']
    frame_results, instances, exports = [], [], []
    matched = 0
    keys = [(variant, mode) for variant in VARIANTS for mode in MODES]
    with tempfile.TemporaryDirectory(prefix=f'mos_seq08_{seed}_ranks_') as temporary:
        spools = {(v, m): ExactAPSpool(Path(temporary)/f'{v}_{m}') for v, m in keys}
        try:
            for subset, rows in (('diagnostic', diag), ('other', other)):
                for i, (row, (cases, positive, negative, basis)) in enumerate(prefetch(reader, rows), 1):
                    frame = row['current_frame']
                    basis_ref = None
                    if seed == 43 and basis is not None:
                        directory = output/'diagnostic_export'/'point_basis'
                        directory.mkdir(parents=True, exist_ok=True)
                        basis_path = directory/f'{frame:06d}.npz'
                        write_npz(basis_path, **basis)
                        basis_ref = artifact(basis_path, output)
                    for variant, model in models.items():
                        native_by_mode, range_by_mode, witness = [], [], {}
                        for mode, inputs in cases.items():
                            args = tuple(value.to(device) for value in inputs)
                            if seed == 43 and basis is not None:
                                native, full = logits(model, args, variant_options(variant)['grid'])
                                native_by_mode.append(native[0])
                                values = full[0]
                                range_by_mode.append(values)
                            else:
                                values = model(*args)[0].cpu().numpy()
                            if values.dtype != np.float32 or not np.isfinite(values).all():
                                raise ValueError(f'Invalid FP32 output for {seed}/{variant}/{frame}/{mode}')
                            moving = values.argmax(0).reshape(-1) == 1
                            counts = weighted_counts(moving, positive, negative)
                            if reference is not None and subset == 'diagnostic':
                                if counts != reference[variant, frame, mode]:
                                    raise ValueError(f'Seed 42 diagnostic counts differ for {variant}/{frame}/{mode}: '
                                                     f'{counts} vs {reference[variant, frame, mode]}')
                                matched += 1
                            score = (values[1]-values[0]).reshape(-1)
                            spools[variant, mode].append(subset, score, positive, negative)
                            past, overlap = coverage(inputs)
                            frame_results.append(dict(seed=seed, variant=variant, sequence='08', frame=frame, subset=subset,
                                                      block=row['block'], mode=mode, donor_history_frame=row['donor_history_frame'],
                                                      history_occupancy=past, history_current_overlap=overlap,
                                                      **counts, **point_metrics(counts)))
                            if basis is not None:
                                witness[mode] = counts
                                decision = moving.reshape(64, 512)[basis['rows'], basis['cols']]
                                for clip, instance in DIAGNOSTICS:
                                    if row['diagnostic_clip'] == clip:
                                        obj = (basis['target'] == 1) & (basis['instance'] == instance)
                                        if obj.any():
                                            n, tp = int(obj.sum()), int((decision & obj).sum())
                                            instances.append(dict(seed=seed, variant=variant, clip=clip, frame=frame, mode=mode,
                                                                  instance=instance, points=n, tp=tp, recall=tp/n))
                        if basis_ref is not None:
                            directory = output/'diagnostic_export'/variant
                            directory.mkdir(parents=True, exist_ok=True)
                            logit_file = directory/f'{frame:06d}.npz'
                            write_npz(logit_file, seed=np.asarray(seed), variant=np.asarray(variant), sequence=np.asarray('08'),
                                      current_frame=np.asarray(frame, dtype=np.int32), modes=np.asarray(MODES),
                                      class_order=np.asarray(CLASSES),
                                      history_frames=np.asarray([row['history_frame'], -1, row['donor_history_frame']]),
                                      donor_current_frame=np.asarray(row['donor_current_frame']),
                                      logits_native=np.stack(native_by_mode), logits_range=np.stack(range_by_mode),
                                      current_valid=cases['full'][1][0, -1].numpy(),
                                      history_valid=np.stack([case[1][0, 0].numpy() for case in cases.values()]))
                            with np.load(logit_file, allow_pickle=False) as saved:
                                for mode, values in zip(MODES, saved['logits_range']):
                                    back = values.argmax(0)[basis['rows'], basis['cols']]
                                    if point_counts(back, basis['target']) != witness[mode]:
                                        raise ValueError(f'Diagnostic export differs for {variant}/{frame}/{mode}')
                            exports.append(dict(variant=variant, seed=seed, sequence='08', current_frame=frame,
                                                history_frames=[row['history_frame'], None, row['donor_history_frame']],
                                                class_order=CLASSES, modes=MODES, point_basis=basis_ref,
                                                forward_point_counts=witness, **artifact(logit_file, output)))
                    if i % 100 == 0 or i == len(rows):
                        print(f'[frames] Seed {seed} {subset} {i}/{len(rows)} · last {frame:06d}', flush=True)
                if subset == 'diagnostic' and reference is not None:
                    if matched != len(rows)*len(keys):
                        raise ValueError('Diagnostic reproduction was incomplete')
                    write_json(output/'diagnostic_reproduction.json', dict(seed=42, frames=len(rows), exact_point_count_conditions=matched))
                    print(f'[reproduction] Seed 42 all {matched} diagnostic conditions match the new comparison', flush=True)
            write_rows(output/'frame_metriken.csv', frame_results)
            write_rows(output/'instanz_metriken.csv', instances)
            if seed == 43:
                write_json(output/'diagnostic_export_manifest.json', dict(entries=exports))
            pooled = {v: {} for v in VARIANTS}
            for v, m in keys:
                pooled[v][m] = spools[v, m].finish()
                print(f'[AP] Seed {seed} {v} {m} pooled AP complete', flush=True)
        finally:
            for spool in spools.values():
                spool.close()
    write_json(output/'evaluation.json', dict(seed=seed, reload=reloads, pooled_ap=pooled,
                                              evaluated_frames=[r['current_frame'] for r in selected],
                                              diagnostic_count_checks=matched, n_diagnostic_frames=len(diag),
                                              exact_ap='weighted Float32 margin ranks, exact score ties',
                                              stored_full_logits='diagnostic frames Seed 43 only'))


def orchestration(args):
    root = args.output
    status_path = root/'status.json'
    start = dict(job_id=os.environ.get('SLURM_JOB_ID') or f'local-{os.getpid()}', pid=os.getpid(),
                 started_at=stamp(), state='RUNNING')
    stage = 'prepare frozen manifest'
    try:
        write_json(status_path, dict(start, stage=stage))
        prepare(args)
        stage = 'step 1: Seed 42 diagnostic reproduction and sequence inference'
        write_json(status_path, dict(start, stage=stage))
        work42 = root/'seed_42'
        subprocess.run(command('evaluate', '--output', root, '--seed', 42), check=True, cwd=ROOT)
        evaluate_summaries(root, work42, [work42], final=False)
        print(f'[step 1 complete] {work42 / "Zwischenauswertung_Seed42.md"}', flush=True)
        for variant in VARIANTS:
            stage = f'step 2: train Seed 43 {variant}'
            write_json(status_path, dict(start, stage=stage))
            subprocess.run(command('train43', '--output', root, '--variant', variant), check=True, cwd=ROOT)
        stage = 'step 2: strict reload and Seed 43 sequence inference'
        write_json(status_path, dict(start, stage=stage))
        subprocess.run(command('evaluate', '--output', root, '--seed', 43), check=True, cwd=ROOT)
        stage = 'joint analysis'
        write_json(status_path, dict(start, stage=stage))
        evaluate_summaries(root, root, [work42, root/'seed_43'], final=True)
        write_json(root/'ergebnis_manifest.json', dict(
            frame_donor_manifest=artifact(root/'frame_donor_manifest.json', root),
            protocol=artifact(root/'protocol.json', root), archived_batches=artifact(root/'batch_plan.json', root),
            seed42_evaluation=artifact(work42/'evaluation.json', root),
            seed43_evaluation=artifact(root/'seed_43/evaluation.json', root),
            seed43_checkpoints={variant: load_json(root/'seed_43_training'/variant/'checkpoint_manifest.json')
                                for variant in VARIANTS},
            seed43_diagnostic_exports=artifact(root/'seed_43/diagnostic_export_manifest.json', root),
            summary=artifact(root/'Validierung_C_4x32_8x64_Sequenz08.md', root)))
    except BaseException as exc:
        write_json(status_path, dict(start, state='FAILED', stage=stage, finished_at=stamp(), error=f'{type(exc).__name__}: {exc}'))
        raise
    write_json(status_path, dict(start, state='COMPLETED', stage='joint analysis', finished_at=stamp()))
    print(f'[COMPLETED] {start["job_id"]} {root}', flush=True)


def detach(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    log = root/'run.log'
    cli = [a for a in sys.argv[1:] if a != '--detach']
    with log.open('x') as stream:
        child = subprocess.Popen(command(*cli, '--worker'), cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    job = dict(job_id=f'local-{child.pid}', pid=child.pid, process_start_ticks=proc_stat(child.pid)[1],
               launched_at=stamp(), run_dir=str(root), log=str(log),
               launch_command=shlex.join(command(*sys.argv[1:])),
               manifest=str(root/'frame_donor_manifest.json'),
               intermediate=str(root/'seed_42/Zwischenauswertung_Seed42.md'),
               report=str(root/'Validierung_C_4x32_8x64_Sequenz08.md'))
    write_json(root/'job.json', job)
    write_json(root.parent/'latest.json', job)
    print(load_json(root/'job.json'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'status', 'evaluate', 'train43', 'summarize'))
    parser.add_argument('--output', type=Path, required=True, help='Root of the validation study')
    parser.add_argument('--comparison', type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument('--dataset-root', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--results', type=Path, help='Fresh evaluation directory, or completed replay root for summarize')
    parser.add_argument('--smoke', action='store_true', help='Technical preflight on a subset and one update')
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.stage == 'status':
        inspect(args.output)
    elif args.stage == 'evaluate':
        if args.seed is None:
            parser.error('evaluate requires --seed')
        evaluate(args.output, (args.results or args.output/f'seed_{args.seed}').resolve(), args.seed)
    elif args.stage == 'train43':
        if args.variant is None:
            parser.error('train43 requires --variant')
        # A partial or failed Seed-42 evaluation cannot trigger the second step.
        if not (args.output/'seed_42/Zwischenauswertung_Seed42.md').is_file():
            raise ValueError('Step 1 must finish and produce its report before Seed 43 training')
        train43(args.output, args.variant)
    elif args.stage == 'summarize':
        results = (args.results or args.output).resolve()
        evaluate_summaries(args.output, results, [results/f'seed_{s}' for s in SEEDS], final=True)
    elif args.detach:
        detach(args)
    else:
        if not args.worker:
            args.output.mkdir(parents=True, exist_ok=False)
        orchestration(args)


if __name__ == '__main__':
    main()
