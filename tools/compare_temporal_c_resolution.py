#!/usr/bin/env python3
"""Reproduce the real C pilot, compare native resolutions, and export a replayable audit."""

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from helper.history_testbed import file_sha256, write_json
from helper.mos_benchmark_eval import point_counts
from run_temporal_mos_short_training import inspect, proc_stat, stamp
from temporal_c_resolution import (
    ATOL, CLASSES, MODES, ROOT, SEED, VARIANTS, ValidationInputs, check_neighborhood, frame_ids,
    load_archive, logits, make_model, model_config, variant_options, write_npz,
)
from temporal_mos_short_core import build_variant, train_updates, training, write_rows
from temporal_mos_short_pilot import load_real
from train_history_testbed import state_hash


def artifact(path, root):
    return dict(path=str(path.relative_to(root)), sha256=file_sha256(path), bytes=path.stat().st_size)


def context(args):
    cfg, plan, train_clips, val_clips, archive = load_archive(args.archive)
    if args.smoke:
        plan = plan[:1]
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.set_num_threads(2)
    return cfg, plan, train_clips, val_clips, archive, device


def diagnostic_batch(reader, device):
    frames = [212, 2005]
    cases = [case for frame in frames for case in reader.inputs(frame).values()]
    return frames, tuple(torch.cat(tensors).to(device) for tensors in zip(*cases))


def train(args):
    base, plan, train_clips, val_clips, archive, device = context(args)
    cfg = model_config(base, args.variant)
    output = args.output / args.variant
    output.mkdir()
    initial = build_variant(base, 'A', SEED).state_dict()
    paired_reference = make_model(base, VARIANTS[0], initial)
    model = paired_reference if args.variant == VARIANTS[0] else make_model(cfg, args.variant, initial)
    reference, state = paired_reference.state_dict(), model.state_dict()
    if state.keys() - reference.keys() or any(not torch.equal(state[key], reference[key]) for key in state):
        raise ValueError('Common initialization is not bitwise identical')
    init = dict(shared_state_sha256=state_hash(state), reference_state_sha256=state_hash(reference),
                omitted_state_keys=sorted(reference.keys() - state.keys()),
                omitted_parameter_elements=sum(p.numel() for name, p in paired_reference.named_parameters() if name not in state),
                new_or_resized_state_keys=[], seed=SEED, training_rng_seed=SEED+10000)
    write_json(output / 'initialization.json', init)
    model.to(device)
    tensors, _ = load_real(cfg, args.dataset_root, train_clips, val_clips, device)
    reader = ValidationInputs(args.dataset_root, cfg, archive)
    training.seed_all(SEED + 10000, True)
    meta = json.loads((args.output / 'protocol.json').read_text())
    traces = []
    grid = variant_options(args.variant)['grid']
    print(f'[train] {args.variant} · seed {SEED} · {len(plan)} updates', flush=True)

    def measure(step, _trace, info):
        if step == len(plan):
            model.eval()
            frames, probe = diagnostic_batch(reader, device)
            native, full = logits(model, probe, grid)
            temporary = output / 'checkpoint.tmp'
            torch.save(dict(model_state_dict=model.state_dict(), config=cfg, variant=args.variant,
                            variant_parameters=variant_options(args.variant), seed=SEED, updates=step,
                            code_version=meta['commit'], code_sha256=meta['source_sha256'], initial_state=init,
                            train_frame_order=meta['train_frames'], batch_plan_sha256=meta['batch_plan_sha256'],
                            effective_training=dict(batch_size=meta['batch_size'], optimizer=meta['optimizer']),
                            class_order=list(CLASSES), training_pid=os.getpid()), temporary)
            checkpoint = output / 'checkpoint_final.pt'
            temporary.replace(checkpoint)
            write_npz(output / 'pre_save_logits.npz', frames=np.asarray(frames), modes=np.asarray(MODES),
                      native=native, full=full)
            print(f'[checkpoint] {args.variant} step={step} sha256={file_sha256(checkpoint)}', flush=True)
        traces.append(dict(variant=args.variant, step=step, **info))
        write_rows(output / 'train_trace.csv', traces)
        print(f'  {args.variant} step {step}/{len(plan)} loss={info.get("training_loss", "initial")}', flush=True)

    train_updates(model, cfg, device, plan, lambda ids: tuple(t[ids] for t in tensors), measure)


def export(args):
    base, plan, _, val_clips, archive, device = context(args)
    output = args.output / args.variant
    checkpoint = output / 'checkpoint_final.pt'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    cfg = payload['config']
    if (payload['variant'], payload['updates'], payload['seed'], cfg, payload['variant_parameters']) != (
            args.variant, len(plan), SEED, model_config(base, args.variant), variant_options(args.variant)):
        raise ValueError('Checkpoint provenance or configuration differs from the protocol')
    if payload['training_pid'] == os.getpid():
        raise ValueError('Checkpoint must reload in a fresh process')
    model = make_model(cfg, args.variant).to(device).eval()
    model.load_state_dict(payload['model_state_dict'], strict=True)
    check = check_neighborhood(args.variant)
    grid = check['grid']
    reader = ValidationInputs(args.dataset_root, cfg, archive)
    frames, probe = diagnostic_batch(reader, device)
    native, full = logits(model, probe, grid)
    with np.load(output / 'pre_save_logits.npz', allow_pickle=False) as previous:
        if previous['frames'].tolist() != frames or previous['modes'].tolist() != list(MODES):
            raise ValueError('Saved diagnostic batch does not match')
        difference = {name: float(np.max(np.abs(previous[name] - replayed))) for name, replayed in
                      (('native', native), ('full', full))}
    if any(value > ATOL for value in difference.values()):
        raise ValueError(f'Checkpoint replay exceeded atol={ATOL}: {difference}')
    record = dict(variant=args.variant, checkpoint=artifact(checkpoint, args.output), seed=SEED, updates=len(plan),
                  strict_load=True, eval_pid=os.getpid(), training_pid=payload['training_pid'], rtol=0.,
                  atol=ATOL, max_abs_difference=difference, diag_frames=frames,
                  pre_save_logits=artifact(output / 'pre_save_logits.npz', args.output),
                  training_trace=artifact(output / 'train_trace.csv', args.output),
                  attention=check, logit_files=[])
    shared = args.output / 'point_basis'
    shared.mkdir(exist_ok=True)
    logit_dir = output / 'logits'
    logit_dir.mkdir()
    print(f'[reload] {args.variant} · {grid} · radius={check["radius"]} · max diff={difference}', flush=True)
    for frame in frame_ids(val_clips, args.smoke):
        cases = reader.inputs(frame)
        basis, sources = reader.point_basis(frame, cases['full'])
        basis_path = shared / f'{frame:06d}.npz'
        if args.variant == VARIANTS[0]:
            write_npz(basis_path, **basis)
        else:
            with np.load(basis_path, allow_pickle=False) as previous:
                if set(previous.files) != set(basis) or any(not np.array_equal(previous[k], v) for k, v in basis.items()):
                    raise ValueError(f'Point basis differs between variants at {frame}')
        features, upscaled = [], []
        for case in cases.values():
            native, full = logits(model, tuple(value.to(device) for value in case), grid)
            features.append(native[0])
            upscaled.append(full[0])
        path = logit_dir / f'{frame:06d}.npz'
        info = reader.metadata(frame)
        ids = [-1 if value is None else value for value in info['history_frames']]
        write_npz(path, variant=np.asarray(args.variant), sequence=np.asarray('08'),
                  current_frame=np.asarray(frame, dtype=np.int32), modes=np.asarray(MODES), class_order=np.asarray(CLASSES),
                  history_frames=np.asarray(ids, np.int32), donor_current_frame=np.asarray(info['donor_current_frame'], np.int32),
                  logits_native=np.stack(features), logits_range=np.stack(upscaled),
                  current_valid=cases['full'][1][0, -1].numpy(),
                  history_valid=np.stack([case[1][0, 0].numpy() for case in cases.values()]))
        witness = {mode: point_counts(torch.from_numpy(values).argmax(0).numpy()[basis['rows'], basis['cols']], basis['target'])
                   for mode, values in zip(MODES, upscaled)}
        record['logit_files'].append(dict(**info, **artifact(path, args.output), raw_sources=sources,
                                          point_basis=artifact(basis_path, args.output), forward_point_counts=witness))
        if len(record['logit_files']) % 12 == 0:
            print(f'[export] {args.variant}: {len(record["logit_files"])} frames', flush=True)
    write_json(output / 'export_manifest.json', record)


def protocol(args):
    cfg, plan, train_clips, val_clips, _ = load_archive(args.archive)
    with (args.archive / 'train_trace.csv').open() as handle:
        old_trace = [r for r in csv.DictReader(handle) if
                     (r['task'], r['variant'], r['seed']) == ('real', 'C', '42')]
    file_list = [Path(__file__).resolve(), ROOT / 'tools/temporal_c_resolution.py',
                 ROOT / 'tools/temporal_c_resolution_analysis.py', ROOT / 'src/models/range_view_local_temporal_attention.py',
                 ROOT / 'tools/temporal_mos_short_core.py', ROOT / 'tools/temporal_mos_short_pilot.py',
                 ROOT / 'src/mos_models/salsanext_parts.py', ROOT / 'tools/analyze_c_failure_geometry.py']
    write_json(args.output / 'batch_plan.json', plan[:1] if args.smoke else plan)
    write_rows(args.output / 'archived_C_train_trace.csv', old_trace)
    cfg_archived = json.loads((args.archive / 'protocol.json').read_text())
    print('[protocol] verified archived sources, C config and the 300-batch order', flush=True)
    return dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                source_sha256={str(p.relative_to(ROOT)): file_sha256(p) for p in file_list},
                archive=str(args.archive.resolve()), archive_commit=cfg_archived['commit'],
                archive_files={path: file_sha256(args.archive / path) for path in
                               ('protocol.json', 'batch_plan.json', 'config.yaml', 'real_pilot.csv', 'train_trace.csv')},
                train_frames=[(seq, frame) for seq, lo, hi in train_clips for frame in range(lo, hi)],
                val_frames=frame_ids(val_clips, args.smoke), val_clips=val_clips, seed=SEED,
                updates=1 if args.smoke else len(plan), batch_size=4, smoke=args.smoke,
                batch_plan_sha256=file_sha256(args.output / 'batch_plan.json'),
                device=args.device, torch=str(torch.__version__), numpy=np.__version__,
                effective_config={v: model_config(cfg, v) for v in VARIANTS},
                optimizer=dict(name='SGD', peak_lr=.01, momentum=.9, weight_decay=.0001,
                               warmup_updates=1 if args.smoke else 10, decay_factor_per_budget=.99),
                commands=dict(run=shlex.join([sys.executable, *sys.argv]).replace(' --worker', ''),
                              evaluate=shlex.join([sys.executable, str(Path(__file__).resolve()), 'evaluate', '--output',
                                                   str(args.output.resolve()), '--analysis-output',
                                                   str(args.output.resolve() / 'analysis_replay')])))


def worker(args):
    out = args.output
    status_file = out / 'status.json'
    status = dict(job_id=os.environ.get('SLURM_JOB_ID') or f'local-{os.getpid()}', pid=os.getpid(),
                  state='RUNNING', started_at=stamp())
    write_json(status_file, status)
    try:
        write_json(out / 'protocol.json', protocol(args))
        common = ['--archive', str(args.archive.resolve()), '--dataset-root', str(args.dataset_root.resolve()),
                  '--output', str(out.resolve()), '--device', args.device]
        if args.smoke:
            common.append('--smoke')
        prefix = [sys.executable, '-u', str(Path(__file__).resolve())]
        for variant in VARIANTS:
            for step in ('train', 'export'):
                write_json(status_file, dict(status, stage=f'{step} {variant}'))
                subprocess.run([*prefix, step, *common, '--variant', variant], cwd=ROOT, check=True)
        with (args.archive / 'real_pilot.csv').open() as handle:
            old = [r for r in csv.DictReader(handle) if (r['variant'], r['seed'], r['step']) == ('C', '42', '300')]
        write_rows(out / 'archived_C_point_counts.csv', old)
        manifest = dict(protocol=artifact(out / 'protocol.json', out), point_archive=artifact(out / 'archived_C_point_counts.csv', out),
                        trace_archive=artifact(out / 'archived_C_train_trace.csv', out),
                        batch_plan=artifact(out / 'batch_plan.json', out),
                        variants={variant: json.loads((out / variant / 'export_manifest.json').read_text()) for variant in VARIANTS})
        write_json(out / 'manifest.json', manifest)
        write_json(status_file, dict(status, stage='offline evaluation'))
        subprocess.run([*prefix, 'evaluate', '--output', str(out.resolve())], cwd=ROOT, check=True)
    except BaseException as exc:
        write_json(status_file, dict(status, state='FAILED', finished_at=stamp(), error=f'{type(exc).__name__}: {exc}'))
        raise
    write_json(status_file, dict(status, state='COMPLETED', finished_at=stamp()))
    print(f'[COMPLETED] {status["job_id"]} {out}', flush=True)


def detach(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    log = output / 'run.log'
    with log.open('x') as stream:
        command = [sys.executable, '-u', str(Path(__file__).resolve()),
                   *[arg for arg in sys.argv[1:] if arg != '--detach'], '--worker']
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    job = dict(job_id=f'local-{child.pid}', pid=child.pid, process_start_ticks=proc_stat(child.pid)[1],
               launched_at=stamp(), run_dir=str(output), log=str(log),
               launch_command=shlex.join([sys.executable, *sys.argv]), result_manifest=str(output / 'manifest.json'),
               report=str(output / 'Vergleich_C_4x32_8x64.md'))
    write_json(output / 'job.json', job)
    write_json(output.parent / 'latest.json', job)
    print(json.dumps(job, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'train', 'export', 'evaluate', 'status'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--smoke', action='store_true', help='One update and eight frames in a separate directory')
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--analysis-output', type=Path, help='Choose a fresh directory for an offline replay')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.stage == 'status':
        inspect(args.output)
        return
    if args.stage == 'evaluate':
        from temporal_c_resolution_analysis import evaluate
        evaluate(args.output, args.analysis_output or args.output)
        return
    if args.archive is None or args.dataset_root is None:
        parser.error('Training and export require --archive and --dataset-root')
    if args.stage in ('train', 'export'):
        if args.variant is None:
            parser.error('Train and export require --variant')
        (train if args.stage == 'train' else export)(args)
    elif args.detach:
        detach(args)
    else:
        if not args.worker:
            args.output.mkdir(parents=True, exist_ok=False)
        worker(args)


if __name__ == '__main__':
    main()
