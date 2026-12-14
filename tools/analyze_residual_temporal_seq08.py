#!/usr/bin/env python3
"""Reproduce the three fixed Sequence 08 history/residual tests."""

import argparse
from contextlib import closing
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys

import numpy as np
import scipy
import torch
import yaml

from analyze_residual_temporal_mos import ROOT, analyze_pair, load_models, read_csv, save_csv
from evaluate_mos_benchmark import index_sequences, load_poses, sequence_root
from helper.history_testbed import file_sha256
from helper.mos_benchmark_eval import point_counts
from residual_temporal_seq08_counts import check_equal, frame_counts
from train_temporal_mos_e2e import seed_all


DEFAULT_CONFIG = ROOT/'src/configs/analysis_residual_temporal_seq08_step2.yaml'
EXPECTED = {('A', 'full'): (1040485, 649933, 612488),
            ('A', 'mask_history'): (568371, 1830586, 1084602),
            ('C', 'full'): (794351, 315364, 858622),
            ('C', 'mask_history'): (458336, 368015, 1194637)}
POINT_KEYS = ('tp_moving', 'fp_moving', 'fn_moving', 'tn_static', 'n_gt_valid')
N_POINTS = 485238686
THRESHOLDS = dict(low=0.004103800747543573, high=0.21650098264217377)


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def get_inputs(cfg):
    if str(cfg['sequence']) != '08' or cfg['history_offset'] != 8 or cfg['residual_thresholds'] != THRESHOLDS:
        raise ValueError('Sequenz, Offset oder eingefrorene Pilotgrenzen weichen vom Protokoll ab')
    indexed = list(range(cfg['first_frame'], cfg['last_frame'] + 1))
    if indexed != list(range(8, 4071)):
        raise ValueError('Der festgelegte Framebereich lautet 000008–004070')
    base = sequence_root(ROOT/cfg['dataset_path'])
    sequence = base/'08'
    scans = index_sequences(base, ['08'])['08']
    if [int(scan.stem) for scan in scans] != list(range(4071)):
        raise ValueError('Scan-IDs unvollständig, doppelt oder außerhalb von 000000–004070')
    poses = load_poses(sequence, len(scans))
    sources = {name: file_sha256(sequence/name) for name in ('poses.txt', 'calib.txt')}
    archive_path = ROOT/cfg['reference_run']/'frame_donor_manifest.json'
    archive = json.loads(archive_path.read_text()) if archive_path.is_file() else None
    expected = [(i, i-8) for i in indexed]
    if archive and (archive['sequence'] != '08' or archive['history_offset'] != 8
                    or expected != [(r['current_frame'], r['history_frame']) for r in archive['rows']]
                    or any(archive['source'][key.replace('.txt', '_sha256')] != val
                           for key, val in sources.items())):
        raise ValueError('Archiviertes Frame-Manifest oder Posen/Kalibrierung weichen ab')
    entries = []
    for i, past in expected:
        label = sequence/'labels'/f'{i:06d}.label'
        files = [scans[i], scans[past], label]
        stats = [path.stat() for path in files]
        entries.append(dict(current=i, history=past, paths=[str(p) for p in files],
                            bytes=[s.st_size for s in stats], mtime_ns=[s.st_mtime_ns for s in stats]))
    manifest = dict(sequence='08', source_hashes=sources, frames=entries,
                    archive=str(archive_path) if archive else None,
                    archive_sha256=file_sha256(archive_path) if archive else None,
                    archive_agrees=bool(archive))
    return scans, poses, sequence/'labels', indexed, manifest


def code_version():
    paths = [Path(__file__), ROOT/'tools/residual_temporal_seq08_counts.py',
             ROOT/'tools/residual_temporal_seq08_selftest.py',
             ROOT/'tools/analyze_residual_temporal_mos.py', ROOT/'tools/evaluate_mos_benchmark.py',
             ROOT/'src/helper/residual_helper.py', ROOT/'src/helper/mos_projection.py',
             ROOT/'src/helper/mos_input.py', ROOT/'src/helper/mos_label_helper.py',
             ROOT/'src/helper/mos_benchmark_eval.py', ROOT/'src/mos_models/salsanext_temporal_delta.py',
             ROOT/'src/mos_models/salsanext_temporal_delta_decoders.py']
    # Track other imports through the repository revision, and analysis-specific working-tree content by hash.
    return dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                source_sha256={str(path.relative_to(ROOT)): file_sha256(path) for path in paths if path.is_file()})


def pilot_regression(records, arms):
    moving = sum((np.array(row['coverage'])[:, 1] for row in records.values()), start=np.zeros(11, dtype=np.int64))
    obtained = dict(pilot_frames=len(records), moving_pixels=int(moving[0]), moving_low=int(moving[2]),
                    moving_middle=int(moving[3]), moving_high=int(moving[4]), moving_missing=int(moving[5]),
                    frame_001644_moving_missing=records[1644]['coverage'][5][1])
    expected = dict(pilot_frames=35, moving_pixels=76803, moving_low=483, moving_middle=6735,
                    moving_high=31830, moving_missing=37755, frame_001644_moving_missing=2865)
    if 'A' in arms:
        obtained.update(A_moving_tp_missing=sum(row['paired']['A'][5][5]+row['paired']['A'][5][7]
                                                for row in records.values()),
                        A_frame_001644_tp_missing=sum(records[1644]['paired']['A'][5][i] for i in (5, 7)),
                        A_frame_002530_fp=sum(records[2530]['paired']['A'][0][i] for i in (1, 3)),
                        A_frame_002530_fp_raw_history_missing=sum(records[2530]['paired']['A'][8][i]
                                                                  for i in (1, 3)))
        expected.update(A_moving_tp_missing=22810, A_frame_001644_tp_missing=2851,
                        A_frame_002530_fp=1380, A_frame_002530_fp_raw_history_missing=1082)
    # These are the only two anchors affected by a verified near-tie in the first GPU run.
    fp_anchors = ('A_frame_002530_fp', 'A_frame_002530_fp_raw_history_missing')
    full_a_probe = records[2530]['pilot_archive'].get('A_full', {})
    checks = [dict(check=key, expected=value, actual=obtained[key], difference=obtained[key]-value,
                   tolerance=min(1, full_a_probe.get('labeled_flips', 0)) if key in fp_anchors else 0)
              for key, value in expected.items()]
    return checks


def read_records(connection):
    return {i: json.loads(payload) for i, payload in
            connection.execute('SELECT frame, data FROM frames ORDER BY frame')}


def compare_pilot_archive(data, path, arms):
    results = {}
    with np.load(path, allow_pickle=False) as archived:
        for key in ('frame', 'history_frame', 'gt', 'current_valid', 'history_valid', 'current_winner',
                    'history_winner', 'mfmos_residual', 'residual_support'):
            check_equal(data[key], archived[key], f'Pilotprojektion {path.parent.name}, {key}')
        for arm in arms:
            for mode in ('full', 'mask_history'):
                key = f'{arm}_{mode}'
                flipped = (archived[key+'_prediction'] != data[key+'_prediction']) & (data['gt'] >= 0)
                previous = archived[key+'_margin'][flipped]
                current = data[key+'_margin'][flipped]
                max_margin = float(np.max(np.abs(np.r_[previous, current]), initial=0))
                if flipped.sum() > 5 or max_margin > .02:
                    raise ValueError(f'Abweichende Pilotprediktion: {path.parent.name} {key}')
                results[key] = dict(labeled_flips=int(flipped.sum()), max_abs_margin_at_flip=max_margin,
                                    changed_pixels=[dict(row=int(y), column=int(x), gt=int(data['gt'][y, x]),
                                                         mask_margin_archive=float(p), mask_margin_replay=float(q))
                                                    for y, x, p, q in zip(*np.where(flipped), previous, current)])
    return results


def analyze_frame(frame, scans, poses, labels, cfg, models, device, compare_before, pilot_archive=None):
    data, repeat = analyze_pair(scans, poses, frame, labels, cfg, models, device, compare_before)
    predictions = {arm: (data[f'{arm}_mask_history_prediction'], data[f'{arm}_full_prediction'])
                   for arm in models}
    tally = frame_counts(data, **THRESHOLDS, predictions=predictions)
    y, x, gt = (data[key] for key in ('point_rows', 'point_cols', 'point_gt'))
    tally['points'] = {arm: {condition: point_counts(prediction[y, x], gt)
                            for condition, prediction in zip(('mask_history', 'full'), pair)}
                       for arm, pair in predictions.items()}
    if pilot_archive is not None:
        tally['pilot_archive'] = compare_pilot_archive(data, pilot_archive, models)
    return tally, repeat


def benchmark(records, cfg, arms):
    path = ROOT/cfg['reference_run']/'frame_metriken.csv'
    archive = {}
    if path.is_file():
        for row in read_csv(path):
            key = row['arm'], row['mode'], int(row['frame'])
            if key[:2] in EXPECTED:
                if key in archive or int(row['checkpoint_epoch']) != 50:
                    raise ValueError(f'Ungültige Archivzeile: {key}')
                archive[key] = row
    if archive and set(archive) != {(*key, i) for key in EXPECTED for i in records}:
        raise ValueError('Archivierte Punktmetriken haben abweichende Frames oder Bedingungen')
    rows = []
    for (arm, condition), expected in EXPECTED.items():
        if arm not in arms:
            continue
        arrays = np.array([[row['points'][arm][condition][k] for k in POINT_KEYS] for row in records.values()])
        ref = (np.array([[int(archive[arm, condition, frame][k]) for k in POINT_KEYS] for frame in records])
               if archive else None)
        ref_totals = (*expected, N_POINTS-sum(expected), N_POINTS)
        if ref is not None:
            check_equal(ref.sum(axis=0), ref_totals, f'Archivsummen {arm}/{condition}')
        for j, (metric, total, target) in enumerate(zip(POINT_KEYS, arrays.sum(axis=0), ref_totals)):
            delta = arrays[:, j]-ref[:, j] if ref is not None else None
            rows.append(dict(model=arm, condition=condition, metric=metric, expected=target,
                             actual=int(total), difference=int(total-target),
                             frames_with_difference=int(np.count_nonzero(delta)) if delta is not None else 'NA',
                             max_absolute_frame_difference=int(np.abs(delta).max()) if delta is not None else 'NA',
                             sum_absolute_frame_difference=int(np.abs(delta).sum()) if delta is not None else 'NA'))
    return rows


def run(output, cfg, pilot_only=False, lock=None):
    if lock is None:
        with (output/'.run.lock').open('a') as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run(output, cfg, pilot_only, owner)
    from residual_temporal_seq08_selftest import selftest
    selftest()
    torch.set_num_threads(2)
    seed_all(42, False)
    device = torch.device(cfg['device'])
    models, checkpoints = load_models(cfg, device)
    pilot = ROOT/cfg['pilot_run']
    pilot_checkpoints = json.loads((pilot/'checkpoint_manifest.json').read_text())
    for arm, (_, saved) in models.items():
        check_equal(checkpoints[arm]['sha256'], pilot_checkpoints[arm]['sha256'], f'Pilot-SHA {arm}')
        check_equal([saved['model_params']['FOV_DOWN'], saved['model_params']['FOV_UP']],
                    [-25., 3.], f'FoV {arm}')
    scans, poses, labels, frame_ids, frames = get_inputs(cfg)
    pilot_ids = sorted({i+d for i in cfg['pilot_centers'] for d in range(-3, 4)})
    if not set(pilot_ids) <= set(frame_ids):
        raise ValueError('Pilotframes fehlen im Gesamtlauf')
    manifest_path = output/'run_manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if previous and previous.get('result', {}).get('state') in ('COMPLETED', 'INCOMPLETE_ARMS'):
        print(f'Ergebnis existiert bereits: {output}', flush=True)
        return
    frames_path = output/'frame_manifest.json'
    if not frames_path.exists():
        atomic_json(frames_path, frames)
    elif json.loads(frames_path.read_text()) != frames:
        raise ValueError('Frame-Manifest weicht bei Wiederaufnahme ab')
    identity = dict(config=cfg, checkpoints=checkpoints, code=code_version(),
                    frame_manifest_sha256=file_sha256(frames_path))
    # JSON-normalize tuples in the loaded checkpoint signatures before comparing.
    identity = json.loads(json.dumps(identity))
    if previous and previous['identity'] != identity:
        raise ValueError('Konfiguration, Checkpoints, Frames oder Code weichen bei Wiederaufnahme ab')
    manifest = dict(identity=identity, environment=dict(python=sys.version.split()[0], torch=str(torch.__version__),
                    numpy=np.__version__, scipy=scipy.__version__, cuda_runtime=torch.version.cuda,
                    device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                    platform=platform.platform()), job_id=os.environ.get('SLURM_JOB_ID') or f'local-{os.getpid()}')
    manifest['result'] = dict(state='VALIDATING', frame_count=0, expected_frames=len(frame_ids))
    atomic_json(manifest_path, manifest)
    with closing(sqlite3.connect(output/'frame_counts.sqlite')) as connection:
        connection.execute('CREATE TABLE IF NOT EXISTS frames (frame INTEGER PRIMARY KEY, data TEXT NOT NULL)')
        try:
            present = {row[0] for row in connection.execute('SELECT frame FROM frames')}
            if not present <= set(frame_ids):
                raise ValueError('Gespeicherte Frames liegen außerhalb des Manifests')
            probe_path = output/'pilot_logit_check.json'
            probe = json.loads(probe_path.read_text()) if probe_path.is_file() else {}
            for position, frame in enumerate([*pilot_ids, *(i for i in frame_ids if i not in set(pilot_ids))], 1):
                if position == len(pilot_ids)+1:
                    pilot_records = {i: row for i, row in read_records(connection).items() if i in pilot_ids}
                    checks = pilot_regression(pilot_records, models)
                    save_csv(output/'pilot_regression.csv', checks)
                    atomic_json(output/'pilot_archive_comparison.json',
                                {i: r['pilot_archive'] for i, r in pilot_records.items()})
                    if any(abs(row['difference']) > row['tolerance'] for row in checks):
                        raise ValueError('Pilotregression fehlgeschlagen. Siehe pilot_regression.csv')
                    print(f'[Pilot] {sum(not r["difference"] for r in checks)}/{len(checks)} Sollzähler exakt. '
                          'Pixel- und Logit-Abgleich bestanden.', flush=True)
                    manifest['result'].update(state='RUNNING', frame_count=len(present))
                    atomic_json(manifest_path, manifest)
                    if pilot_only:
                        manifest['result'].update(state='PILOT_VALIDATED')
                        atomic_json(manifest_path, manifest)
                        return
                if frame in present:
                    continue
                archive = pilot/f'frame_{frame:06d}/data.npz' if frame in pilot_ids else None
                tally, repeated = analyze_frame(frame, scans, poses, labels, cfg, models, device,
                                                frame in cfg['pilot_centers'], archive)
                if repeated:
                    probe[str(frame)] = repeated
                    atomic_json(probe_path, probe)
                with connection:
                    connection.execute('INSERT INTO frames VALUES (?, ?)', (frame, json.dumps(tally)))
                present.add(frame)
                if len(present) % 25 == 0:
                    manifest['result'].update(frame_count=len(present), last_current=frame)
                    atomic_json(manifest_path, manifest)
                    print(f'[Frames] {len(present)}/{len(frame_ids)} · Current {frame:06d}', flush=True)
            records = read_records(connection)
            check_equal(list(records), frame_ids, '4.063 eindeutige Frames')
            point_checks = benchmark(records, cfg, models)
            save_csv(output/'benchmark_validation.csv', point_checks)
            from residual_temporal_seq08_report import render_results
            anomalous = [r for r in point_checks
                         if (r['difference'] != 0 if r['metric'] == 'n_gt_valid'
                             else abs(r['difference']) > max(10, .0001 * r['expected']))
                         or (r['max_absolute_frame_difference'] != 'NA'
                             and r['max_absolute_frame_difference'] > 15)]
            state = ('VALIDATION_ISSUES' if anomalous else 'COMPLETED' if len(models) == 2 else 'INCOMPLETE_ARMS')
            manifest['result'].update(state=state, frame_count=len(records), point_validation_issues=anomalous)
            atomic_json(manifest_path, manifest)
            render_results(output, records, manifest, point_checks)
            print(f'[{state}] {output}', flush=True)
        except Exception as error:
            manifest['result'].update(state='FAILED', frame_count=len(present), error=str(error))
            atomic_json(manifest_path, manifest)
            raise


def launch(output, pilot_only):
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args = [sys.executable, '-u', str(Path(__file__).resolve()), '--resume', str(output),
                '--worker-lock', str(lock.fileno())]
        if pilot_only:
            args.append('--pilot-only')
        with (output/'run.log').open('a') as log:
            process = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                       start_new_session=True, pass_fds=(lock.fileno(),))
        atomic_json(output/'job.json', dict(id=f'local-{process.pid}', pid=process.pid, log='run.log'))
        print(f'Job local-{process.pid}\nErgebnisse: {output}\nLog: {output/"run.log"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--pilot-only', action='store_true')
    parser.add_argument('--status', type=Path, help='Read the status of an existing run.')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--worker-lock', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.self_test:
        from residual_temporal_seq08_selftest import selftest
        selftest()
        return
    if args.status:
        for name in ('job.json', 'run_manifest.json'):
            path = args.status/name
            if path.is_file():
                data = json.loads(path.read_text())
                print(json.dumps(data.get('result', data), indent=2, ensure_ascii=False))
        return
    if args.resume and args.output:
        parser.error('--resume and --output are mutually exclusive')
    if args.resume:
        output = args.resume.resolve()
        cfg = yaml.safe_load((output/'config.yaml').read_text())
    else:
        cfg = yaml.safe_load(args.config.read_text())
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        output = (args.output or ROOT/cfg['output_root']/f'residual_temporal_seq08_step2_{stamp}').resolve()
        output.mkdir(parents=True, exist_ok=False)
        (output/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    if args.worker_lock is not None:
        with os.fdopen(args.worker_lock, 'a') as lock:
            run(output, cfg, args.pilot_only, lock)
    elif args.background:
        launch(output, args.pilot_only)
    else:
        run(output, cfg, args.pilot_only)


if __name__ == '__main__':
    main()
