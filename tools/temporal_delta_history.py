"""Point-level History validation for the SalsaNext delta models."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from evaluate_mos_benchmark import load_adapter
from helper.history_testbed import file_sha256, write_json
from helper.mos_benchmark_eval import add_counts, point_metrics
from mos_models.salsanext_temporal_delta import DECODER_MODELS, STRIDE16_MODELS, SalsaNextTemporalDelta, TemporalDeltaCore
from run_temporal_mos_short_training import inspect, proc_stat, stamp
from temporal_c_resolution import MODES, write_npz
from temporal_c_seq08_data import ExactAPSpool, SequenceInputs, weighted_counts
from temporal_mos_short_core import write_rows
from temporal_mos_short_pilot import coverage
from validate_temporal_c_seq08 import prefetch


PROBE_FRAMES = (212, 1640, 2005, 3238)
COUNTS = ('tp_moving', 'fp_moving', 'fn_moving', 'tn_static', 'n_gt_valid')


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def subgroup(fixed, counts_path):
    """Three adjacent Currents per original block, including static-only blocks."""
    truth = {int(row['frame']): int(row['tp_moving']) + int(row['fn_moving'])
             for row in read_csv(counts_path)
             if (row['seed'], row['variant'], row['mode']) == ('42', 'C_8x64', 'full')}
    by_block = {}
    for row in fixed['rows']:
        by_block.setdefault(row['block'], []).append(row)
    if set(truth) != {row['current_frame'] for row in fixed['rows']}:
        raise ValueError('Frozen donor manifest and original point basis differ')
    chosen = []
    for rows in by_block.values():
        middle = (rows[0]['current_frame']+rows[-1]['current_frame'])/2
        windows = [rows[i:i+3] for i in range(len(rows)-2)
                   if rows[i+2]['current_frame'] == rows[i]['current_frame']+2]
        if not windows:
            windows = [rows]
        with_movers = [w for w in windows if any(truth[r['current_frame']] for r in w)]
        chosen.extend(min(with_movers or windows, key=lambda w: (
            abs(w[len(w)//2]['current_frame']-middle), w[0]['current_frame'])))
    if not any(truth[r['current_frame']] for r in chosen) or not any(not truth[r['current_frame']] for r in chosen):
        raise ValueError('Fixed monitoring requires frames with and without moving GT')
    return chosen, truth


@contextmanager
def eval_state(model, device):
    """Preserve caller mode and all RNGs, and check that eval leaves buffers intact."""
    modes = [(piece, piece.training) for piece in model.modules()]
    buffers = [(value, value.detach().clone()) for value in model.buffers()]
    python, numpy = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == 'cuda' else []):
            with torch.inference_mode():
                model.eval()
                yield
    finally:
        for piece, training in modes:
            piece.training = training
        random.setstate(python)
        np.random.set_state(numpy)
    if any(not torch.equal(current, before) for current, before in buffers):
        raise RuntimeError('History evaluation changed a model buffer')


def measure(model, cfg, device, fixed, rows, capture=()):
    if not isinstance(model, TemporalDeltaCore):
        raise TypeError('History measurement requires a SalsaNext delta model')
    direct_head = isinstance(model, SalsaNextTemporalDelta)
    # This route uses the frozen donor IDs, but recomputes all point and occupancy
    # data at the run's resolution, including for the old 64×512 diagnostic IDs.
    reader = SequenceInputs(Path(cfg['dataset_path']), cfg, {}, fixed)
    selected = {row['current_frame']: row for row in rows}
    probes = {row['current_frame']: row for row in fixed['rows'] if row['current_frame'] in capture}
    measured = {**selected, **probes}
    totals = {mode: dict.fromkeys(COUNTS, 0) for mode in MODES}
    frame_rows = []
    native_rows = []
    observed = []
    capture_layer = model.spatial_head if direct_head else model.temporal
    hook = capture_layer.register_forward_hook(lambda _m, _a, value: observed.append(value))
    with tempfile.TemporaryDirectory(prefix='mos_delta_ap_') as scratch:
        spools = {mode: ExactAPSpool(Path(scratch)/mode) for mode in MODES}
        try:
            ordered = [dict(measured[i], subset='other') for i in sorted(measured)]
            with eval_state(model, device):
                for i, (row, (cases, positive, negative, _)) in enumerate(prefetch(reader, ordered), 1):
                    frame = row['current_frame']
                    native_by_mode = []
                    for mode, inputs in cases.items():
                        output = model(*(value.to(device) for value in inputs))
                        native = observed.pop()
                        h, w = inputs[0].shape[-2:]
                        stride = model.central_stride
                        if output.shape != (1, 2, h, w) or native.shape != (1, 2 if direct_head else 256, h//stride, w//stride):
                            raise ValueError('Unexpected native or output shape')
                        values = output[0].float().cpu().numpy()
                        if not np.isfinite(values).all():
                            raise FloatingPointError(f'Non-finite {mode} logit at 08/{frame:06d}')
                        if frame in probes:
                            native_by_mode.append(native[0].float().cpu().numpy())
                        if frame in selected:
                            counts = weighted_counts(values.argmax(0).reshape(-1) == 1, positive, negative)
                            score = (values[1]-values[0]).reshape(-1)
                            spools[mode].append('other', score, positive, negative)
                            add_counts(totals[mode], counts)
                            past, overlap = coverage(inputs)
                            frame_rows.append(dict(frame=frame, mode=mode, donor_history_frame=row['donor_history_frame'],
                                                   history_occupancy=past, history_current_overlap=overlap, **counts))
                    if native_by_mode:
                        native_rows.append((frame, np.stack(native_by_mode)))
                    if i % 200 == 0:
                        print(f'[history-validation] {i}/{len(ordered)} frames', flush=True)
            metrics = [dict(mode=mode, frames=len(selected), **counts, **point_metrics(counts),
                            average_precision=spools[mode].finish()['all']) for mode, counts in totals.items()]
        finally:
            hook.remove()
            for spool in spools.values():
                spool.close()
    return metrics, frame_rows, native_rows


def paired(metrics):
    m = {r['mode']: r for r in metrics}
    correct = m['full']
    row = dict(correct_iou=correct['point_moving_iou'], correct_ap=correct['average_precision'])
    for other in ('alternate_history', 'mask_history'):
        key = 'correct_minus_'+other
        row[key+'_iou_pp'] = 100*(correct['point_moving_iou']-m[other]['point_moving_iou'])
        row[key+'_tp'] = correct['tp_moving']-m[other]['tp_moving']
        row[key+'_fp'] = correct['fp_moving']-m[other]['fp_moving']
    return row


class HistoryMonitor:
    def __init__(self, cfg, run_dir, device, smoke=False):
        self.cfg, self.device = cfg, device
        self.output = run_dir/'history_validation'
        self.output.mkdir()
        source = Path(cfg['mos_history_validation']['frame_manifest'])
        self.fixed = read_json(source)
        if self.fixed['history_offset'] != cfg['mos_data_params']['previous_offsets'][0]:
            raise ValueError('The frozen manifest has a different History offset')
        counts_path = source.parent/'frame_metriken.csv'
        self.rows, truth = subgroup(self.fixed, counts_path)
        if archived := cfg['mos_history_validation'].get('monitor_manifest'):
            monitor = read_json(Path(archived))
            archived_rows = [{k: v for k, v in row.items() if k != 'moving_gt_points'} for row in monitor['rows']]
            if monitor.get('smoke') or self.rows != archived_rows or any(
                    truth[row['current_frame']] != row['moving_gt_points'] for row in monitor['rows']):
                raise ValueError('The declared monitoring subset differs from the archived A treatment')
            self.rows = archived_rows
        if smoke:
            self.rows = [row for row in self.fixed['rows'] if row['current_frame'] in PROBE_FRAMES]
        self.capture = PROBE_FRAMES if smoke or cfg['mos_model_params']['name'] not in DECODER_MODELS else ()
        write_json(self.output/'frame_donor_full.json', self.fixed)
        write_json(self.output/'fixed_monitor.json', dict(
            rule='Three consecutive frames nearest each block midpoint, prefer at least one moving-GT frame where available.',
            source_manifest_sha256=file_sha256(source), source_counts_sha256=file_sha256(counts_path),
            rows=[dict(row, moving_gt_points=truth[row['current_frame']]) for row in self.rows],
            frames_with_moving=sum(truth[r['current_frame']]>0 for r in self.rows),
            frames_without_moving=sum(truth[r['current_frame']]==0 for r in self.rows),
            native_probe_frames=self.capture, smoke=smoke))
        self.metrics, self.curves, self.frames = [], [], []

    def record(self, model, event, epoch, updates):
        print(f'[history-validation] {event} epoch={epoch} updates={updates} frames={len(self.rows)}', flush=True)
        metrics, frames, native = measure(model, self.cfg, self.device, self.fixed, self.rows, self.capture)
        stamp = dict(event=event, epoch=epoch, optimizer_updates=updates)
        if self.cfg['mos_model_params']['name'] in (*DECODER_MODELS, *STRIDE16_MODELS):
            stamp['model'] = self.cfg['mos_model_params']['name']
        self.metrics.extend(dict(stamp, **row) for row in metrics)
        self.frames.extend(dict(stamp, **row) for row in frames)
        result = dict(stamp, **paired(metrics))
        self.curves.append(result)
        write_rows(self.output/'metrics.csv', self.metrics)
        write_rows(self.output/'curves.csv', self.curves)
        write_rows(self.output/'frame_metrics.csv', self.frames)
        if native:
            field = 'logits_native' if isinstance(model, SalsaNextTemporalDelta) else 'features_delta'
            write_npz(self.output/f'native_{event}_{updates:07d}.npz',
                      frames=np.asarray([frame for frame, _ in native]), modes=np.asarray(MODES),
                      **{field: np.stack([values for _, values in native])})
            print(f'[history-validation] native probe shape {native[0][1].shape}', flush=True)
        print('[history-validation] '+json.dumps(result), flush=True)


def shared_decoder_initialization(model):
    digest = hashlib.sha256()
    common = [(key, value) for key, value in model.state_dict().items() if not key.startswith('skip_')]
    for key, value in common:
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return dict(sha256=digest.hexdigest(), state_tensors=len(common))


class StepDiagnostics:
    """One real trainer step, measured at the regular optimizer boundary."""
    def __init__(self, model):
        self.direct_head = isinstance(model, SalsaNextTemporalDelta)
        self.parameter = model.spatial_head[0].weight if self.direct_head else model.mos_head.weight
        self.gradient_names = ['temporal.query.weight', 'temporal.change.0.weight',
                               'spatial_head.0.weight' if self.direct_head else 'mos_head.weight']
        self.shapes = {}
        layers = [('delta', model.temporal), ('final', model)]
        if self.direct_head:
            layers.append(('native', model.spatial_head))
        else:
            layers.extend((f'up_{stage}', layer) for stage, layer in enumerate(model.ups, 1))
        if hasattr(model, 'skip_attention'):
            layers.append(('skip_delta', model.skip_attention))
            self.gradient_names.extend(('skip_attention.query.weight', 'skip_attention.change.0.weight',
                                        'skip_fusion.weight'))
        self.handles = [layer.register_forward_hook(self.capture(name)) for name, layer in layers]
        self.result = None

    def capture(self, name):
        def hook(_module, _args, tensor):
            self.shapes[name] = list(tensor.shape)
        return hook

    def before(self, model, loss):
        if self.result is not None:
            return
        params = dict(model.named_parameters())
        grads = {}
        for name in self.gradient_names:
            grad = params[name].grad
            if grad is None or not bool(torch.isfinite(grad).all()) or not bool(grad.ne(0).any()):
                raise FloatingPointError(f'Missing, zero or non-finite gradient at {name}')
            grads[name] = float(grad.detach().float().square().mean().sqrt())
        self.before_step = self.parameter.detach().clone()
        b, _, h, w = self.shapes['final']
        stride = model.central_stride
        expected = {'delta': [b, 256, h//stride, w//stride], 'final': [b, 2, h, w]}
        if self.direct_head:
            expected['native'] = [b, 2, h//stride, w//stride]
        else:
            for stage, channels in enumerate(model.decoder_channels, 1):
                scale = stride//2**stage
                expected[f'up_{stage}'] = [b, channels, h//scale, w//scale]
        if hasattr(model, 'skip_attention'):
            expected['skip_delta'] = [b, 64, h//4, w//4]
        if self.shapes != expected or not torch.isfinite(loss):
            raise ValueError(f'Unexpected delta training shapes or loss: {self.shapes}, {loss}')
        self.result = dict(shapes=self.shapes.copy(), central_radius=model.temporal.radius,
                           loss=float(loss.detach()), gradient_rms=grads)

    def after(self, output, update):
        if self.result is None or 'optimizer_updates' in self.result:
            return
        if torch.equal(self.before_step, self.parameter):
            raise RuntimeError('Head weights did not change at the optimizer step')
        self.result.update(optimizer_updates=update, head_weight_changed=True)
        if self.parameter.is_cuda:
            self.result['peak_vram_bytes'] = torch.cuda.max_memory_allocated(self.parameter.device)
            self.result['peak_reserved_vram_bytes'] = torch.cuda.max_memory_reserved(self.parameter.device)
        write_json(output/'delta_training_smoke.json', self.result)
        for handle in self.handles:
            handle.remove()
        print('[delta-smoke] '+json.dumps(self.result), flush=True)


def report(run, checkpoint):
    out = run/'history_validation'
    curves = read_csv(out/'curves.csv')
    whole = read_json(out/'final_full_sequence.json')
    positive = [r for r in curves if float(r['correct_minus_alternate_history_iou_pp']) > 0]
    endpoints = [r for r in curves if r['event'] == 'epoch_end']
    if positive:
        first = curves.index(positive[0])
        persistent = all(float(r['correct_minus_alternate_history_iou_pp']) > 0 for r in curves[first:])
        persistence = ('Der Vorsprung bleibt an allen folgenden Messpunkten positiv.'
                       if persistent else 'Der Vorsprung fällt an späteren Messpunkten auf null oder darunter.')
    else:
        persistence = 'Bis zur letzten Epoche ist im Ausschnitt kein positiver Messpunkt zu sehen.'
    last = endpoints[-1]
    eighth = whole['paired']
    lines = ['# History-Nutzung im 64×2048-Volltraining', '',
             f'Finaler Checkpoint `{checkpoint.name}`, Epoche {whole["epoch"]}, SHA-256 `{whole["checkpoint_sha256"]}`.', '',
             ('Erster positiver Messpunkt bei '+positive[0]['optimizer_updates']+' Updates.'
              if positive else 'Der feste Ausschnitt zeigt an keinem Messpunkt einen positiven IoU-Effekt der passenden History.'),
             f'{persistence} Am Ende von Epoche {last["epoch"]} beträgt korrekt minus fremd '
             f'{float(last["correct_minus_alternate_history_iou_pp"]):+.4f} Prozentpunkte im festen Ausschnitt, '
             f'ΔTP {int(last["correct_minus_alternate_history_tp"]):+,}, ΔFP {int(last["correct_minus_alternate_history_fp"]):+,}.', '',
             f'Auf der gesamten auswertbaren Sequenz 08 beträgt korrekt minus fremd '
             f'{eighth["correct_minus_alternate_history_iou_pp"]:+.4f} Prozentpunkte, '
             f'ΔTP {eighth["correct_minus_alternate_history_tp"]:+,}, ΔFP {eighth["correct_minus_alternate_history_fp"]:+,}. '
             f'Korrekt minus maskiert ergibt {eighth["correct_minus_mask_history_iou_pp"]:+.4f} Prozentpunkte.', '',
             '| Messpunkt | Updates | IoU korrekt | Korrekt − fremd, pp | ΔTP | ΔFP | Korrekt − maskiert, pp |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in curves:
        lines.append(f'| {r["event"]} · Epoche {r["epoch"]} | {r["optimizer_updates"]} | {100*float(r["correct_iou"]):.4f} % | '
                     f'{float(r["correct_minus_alternate_history_iou_pp"]):+.4f} | {r["correct_minus_alternate_history_tp"]} | '
                     f'{r["correct_minus_alternate_history_fp"]} | {float(r["correct_minus_mask_history_iou_pp"]):+.4f} |')
    lines += ['', '## Gesamte Sequenz 08', '',
              '| History | Frames | TP / FP / FN | IoU | Precision | Recall | AP |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in whole['metrics']:
        fields = ' | '.join(f'{100*r[k]:.4f} %' for k in ('point_moving_iou', 'point_moving_precision',
                                                       'point_moving_recall', 'average_precision'))
        lines.append(f'| {r["mode"]} | {r["frames"]} | {r["tp_moving"]:,} / {r["fp_moving"]:,} / {r["fn_moving"]:,} | {fields} |')
    lines += ['', 'Die Vorsprünge gelten für die feste Schwelle und das eingefrorene Paarprotokoll. '
              'Ein isolierter Auflösungsvergleich benötigt einen gleich trainierten 64×512-Lauf.', '',
              '[Lernkurven](history_validation/curves.png) · [Messwerte](history_validation/metrics.csv) · '
              '[Feste Frames](history_validation/fixed_monitor.json) · [Gesamtauswertung](history_validation/final_metrics.csv)']
    (run/'History_Nutzung_Volltraining.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6), layout='constrained')
    updates = [int(r['optimizer_updates']) for r in curves]
    axes[0].plot(updates, [100*float(r['correct_iou']) for r in curves], 'o-', color='#166c89')
    axes[0].set_ylabel('IoU korrekt (%)')
    for condition, color in (('alternate_history', '#166c89'), ('mask_history', '#996622')):
        axes[1].plot(updates, [float(r['correct_minus_'+condition+'_iou_pp']) for r in curves], 'o-',
                     label='korrekt − fremd' if condition == 'alternate_history' else 'korrekt − maskiert', color=color)
    axes[1].axhline(0, color='0.5', linewidth=.8)
    axes[1].set(xlabel='Tatsächliche Optimizer-Updates', ylabel='IoU-Differenz (pp)')
    axes[1].legend()
    fig.savefig(out/'curves.png', dpi=150)
    plt.close(fig)


def final_evaluation(checkpoint, device):
    model, cfg, payload = load_adapter(checkpoint, device)
    from train_temporal_mos_e2e import seed_all
    settings = cfg['mos_train_params']
    seed_all(int(settings['seed']), bool(settings.get('deterministic', False)))
    run = checkpoint.parent.parent
    output = run/'history_validation'
    fixed = read_json(output/'frame_donor_full.json')
    metrics, frames, _ = measure(model, cfg, device, fixed, fixed['rows'])
    write_rows(output/'final_metrics.csv', metrics)
    write_rows(output/'final_frame_metrics.csv', frames)
    write_json(output/'final_full_sequence.json', dict(epoch=payload['epoch'], optimizer_updates=payload['optimizer_updates'],
               checkpoint_sha256=file_sha256(checkpoint), metrics=metrics, paired=paired(metrics)))
    report(run, checkpoint)


def train_command(job, cfg, device):
    return [sys.executable, '-u', str(ROOT/'tools/train_temporal_mos_e2e.py'),
            '--cfg_path', str(cfg), '--device', device, '--log_root', str(job/'training')]


def run_job(job, cfg, device):
    status_path = job/'status.json'
    base = dict(job_id=f'local-{os.getpid()}', pid=os.getpid(), started_at=stamp())
    stage = 'regular trainer · five epochs'
    try:
        write_json(status_path, dict(base, state='RUNNING', stage=stage))
        subprocess.run(train_command(job, cfg, device), cwd=ROOT, check=True)
        runs = list((job/'training').glob('*/config.yaml'))
        if len(runs) != 1:
            raise ValueError('Expected exactly one completed trainer run directory')
        run = runs[0].parent
        checkpoint = run/'checkpoints/epoch_005.pt'
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        stage = 'full Sequence 08 evaluation from the epoch-5 checkpoint'
        write_json(status_path, dict(base, state='RUNNING', stage=stage, trainer_run=str(run)))
        subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--checkpoint', str(checkpoint),
                        '--device', device], cwd=ROOT, check=True)
    except BaseException as exc:
        write_json(status_path, dict(base, state='FAILED', stage=stage, finished_at=stamp(),
                                    error=f'{type(exc).__name__}: {exc}'))
        raise
    write_json(status_path, dict(base, state='COMPLETED', stage=stage, finished_at=stamp(),
                                trainer_run=str(run), report=str(run/'History_Nutzung_Volltraining.md')))
    print(f'[COMPLETED] {base["job_id"]} {run}', flush=True)


def launch_job(job, cfg, device, integration):
    job.mkdir(parents=True, exist_ok=False)
    logfile = job/'run.log'
    with logfile.open('x') as stream:
        worker = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(job),
                                   '--cfg', str(cfg), '--device', device], cwd=ROOT, stdin=subprocess.DEVNULL,
                                  stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    record = dict(job_id=f'local-{worker.pid}', pid=worker.pid, process_start_ticks=proc_stat(worker.pid)[1],
                  launched_at=stamp(), run_dir=str(job), log=str(logfile), training_root=str(job/'training'),
                  cfg=str(cfg), cfg_sha256=file_sha256(cfg), integration=str(integration) if integration else None,
                  train_command=shlex.join(train_command(job, cfg, device)),
                  omp_num_threads=os.environ.get('OMP_NUM_THREADS'))
    write_json(job/'job.json', record)
    write_json(job.parent/'latest.json', record)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument('--checkpoint', type=Path)
    commands.add_argument('--launch', type=Path, help='Run the regular trainer followed by full validation')
    commands.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    commands.add_argument('--status', type=Path)
    parser.add_argument('--cfg', type=Path, default=ROOT/'src/configs/mos_semanticKitti_temporal_delta_fullres.yaml')
    parser.add_argument('--integration', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.checkpoint:
        final_evaluation(args.checkpoint.resolve(), torch.device(args.device))
    elif args.status:
        inspect(args.status)
    elif args.launch:
        launch_job(args.launch.resolve(), args.cfg.resolve(), args.device, args.integration)
    else:
        run_job(args.worker.resolve(), args.cfg.resolve(), args.device)
