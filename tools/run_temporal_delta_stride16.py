#!/usr/bin/env python3
"""Launch the three ten-epoch stride-16 MOS runs sequentially on local CUDA."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CHAIN_ROOT = ROOT/'experiments/temporal_delta_stride16/ten_epochs_seed42'
FAMILIES = ('temporal_delta', 'temporal_delta_decoder_current_skips', 'temporal_delta_decoder_temporal_skip')
MODELS = tuple(f'salsanext_{family}_stride16' for family in FAMILIES)
CONFIGS = {model: ROOT/f'src/configs/mos_semanticKitti_{family}_stride16.yaml'
           for model, family in zip(MODELS, FAMILIES)}
EPOCHS = 10
UPDATES_PER_EPOCH = 9525


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def save_summary(path, summary):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(summary, indent=2)+'\n')
    temporary.replace(path)


def completed_run(record):
    """Validate a finished trainer attempt, even if the worker stopped before publishing it."""
    from evaluate_mos_benchmark import load_adapter
    from helper.history_testbed import file_sha256
    import torch

    log = Path(record['log'])
    if not log.is_file():
        return None
    config_files = list((log.parent/'training').glob('*/config.yaml'))
    if len(config_files) != 1:
        return None
    run = config_files[0].parent
    name = record['model']
    checkpoint = run/'checkpoints'/f'{name}_epoch_{EPOCHS:03d}.pt'
    with log.open('rb') as stream:
        stream.seek(max(0, log.stat().st_size-4096))
        finished = b'\nBest checkpoint:' in stream.read()
    if not checkpoint.is_file() or not finished:
        return None
    _, cfg, payload = load_adapter(checkpoint, torch.device('cpu'))
    digest = file_sha256(checkpoint)
    if (payload.get('model_name') != name or cfg['mos_model_params']['name'] != name
            or payload['epoch'] != EPOCHS or payload['optimizer_updates'] != EPOCHS*UPDATES_PER_EPOCH
            or cfg['run_metadata']['updates_per_epoch'] != UPDATES_PER_EPOCH
            or (record.get('checkpoint_sha256') and record['checkpoint_sha256'] != digest)):
        raise ValueError(f'Unexpected checkpoint metadata or hash: {checkpoint}')
    return dict(status='COMPLETED', run_dir=str(run), checkpoint=str(checkpoint),
                checkpoint_sha256=digest, epoch=payload['epoch'], optimizer_updates=payload['optimizer_updates'])


def run_chain(root, lock_fd):
    from train_temporal_mos_e2e import read_config

    summary_path = root/'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    summary.update(job_id=f'local-{os.getpid()}', state='RUNNING', chain_log=str(root/'chain.log'))
    summary.pop('error', None)
    records = summary.setdefault('models', [
        dict(model=name, config=str(CONFIGS[name]), status='PLANNED', run_dir=None, log=None, checkpoint=None)
        for name in MODELS])
    save_summary(summary_path, summary)
    for record in records:
        name = record['model']
        try:
            if record.get('log'):
                saved = completed_run(record)
                if saved is not None:
                    record.update(saved, reused=True)
                    save_summary(summary_path, summary)
                    print(f'[reuse] {name} {record["checkpoint"]}', flush=True)
                    continue
            config = CONFIGS[name]
            _, cfg = read_config(config)
            if cfg['mos_model_params']['name'] != name or cfg['mos_train_params']['epochs'] != EPOCHS:
                raise ValueError(f'The YAML must select {name} and {EPOCHS} epochs')
            attempt = root/name/stamp()
            attempt.mkdir(parents=True)
            log = attempt/'train.log'
            record.update(status='RUNNING', log=str(log), training_root=str(attempt/'training'), run_dir=None, checkpoint=None,
                          checkpoint_sha256=None, reused=False)
            record.pop('error', None)
            save_summary(summary_path, summary)
            command = [sys.executable, '-u', str(ROOT/'tools/train_temporal_mos_e2e.py'),
                       '--cfg_path', str(config), '--device', 'cuda', '--log_root', str(attempt/'training')]
            print(f'[start] {name} {log}', flush=True)
            with log.open('x') as stream:
                subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                               stderr=subprocess.STDOUT, check=True, pass_fds=(lock_fd,))
            saved = completed_run(record)
            if saved is None:
                raise RuntimeError(f'Finished trainer did not produce the complete epoch-{EPOCHS} checkpoint')
            record.update(saved)
            save_summary(summary_path, summary)
            print(f'[done] {name} {record["checkpoint"]}', flush=True)
        except Exception as exc:
            if record.get('training_root'):
                available = list(Path(record['training_root']).glob('*/config.yaml'))
                if len(available) == 1:
                    record['run_dir'] = str(available[0].parent)
            record.update(status='FAILED', error=str(exc))
            summary.update(state='FAILED', error=f'{name}: {exc}')
            save_summary(summary_path, summary)
            raise
    summary['state'] = 'COMPLETED'
    save_summary(summary_path, summary)


def launch(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.chain.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'The chain is already active. Status: {root/"summary.json"}')
            return
        environment = os.environ.copy()
        environment.setdefault('OMP_NUM_THREADS', '2')
        # A local chain always uses one process and one GPU.
        for key in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK'):
            environment.pop(key, None)
        with (root/'chain.log').open('a') as log:
            process = subprocess.Popen(
                [sys.executable, '-u', str(Path(__file__).resolve()), '--run-root', str(root),
                 '--worker-lock', str(lock.fileno())],
                cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=(lock.fileno(),))
        print(f'Job local-{process.pid}\nStatus: {root/"summary.json"}\nLog: {root/"chain.log"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=CHAIN_ROOT)
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--worker-lock', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.run_root.resolve()
    if args.worker_lock is not None:
        with os.fdopen(args.worker_lock, 'a'):
            run_chain(root, args.worker_lock)
    elif args.status:
        path = root/'summary.json'
        print(path.read_text() if path.is_file() else f'No chain summary yet at {path}')
    else:
        launch(root)


if __name__ == '__main__':
    main()
