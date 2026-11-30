#!/usr/bin/env python3
"""Prepare the shared MF-MOS residual/validity cache on CPU or CUDA before training."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from helper import mfmos_residual as protocol
from helper.residual_helper import load_scan_xyzi, compute_residual_image, project_range_for_residual


def verify_cuda(cfg, seq, targets, offsets, computer, load):
    """Check complete-history targets against NumPy before creating any cache.

    Includes early, middle and late complete-history targets. Timings include
    transfers and boundary correction but exclude file reads and cache writes.
    """
    complete = [i for i in targets if i >= max(offsets)]
    candidates = complete or list(targets)
    probes = sorted(set(candidates[i] for i in (0, len(candidates)//2, len(candidates)-1))) if candidates else []
    cpu_seconds = cuda_seconds = maximum_error = 0.
    import torch
    if computer.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(computer.device)
    for index in probes:
        available = [off for off in offsets if off <= index]
        current = load(index)
        past = [load(index-off) for off in available]
        poses = [seq['poses'][index-off] for off in available]
        # Warm up outside timing; CUDA context and allocator startup are not throughput.
        computer.compute(current, past, seq['poses'][index], poses)
        start = perf_counter()
        actual, actual_valid = computer.compute(current, past, seq['poses'][index], poses)
        cuda_seconds += perf_counter()-start
        start = perf_counter()
        current_range = project_range_for_residual(current, cfg)
        reference = [compute_residual_image(current, past[slot], seq['poses'][index],
            poses[slot], cfg, off, return_valid=True, current_range=current_range)
            for slot, off in enumerate(available)]
        cpu_seconds += perf_counter()-start
        for slot, (off, (expected, valid)) in enumerate(zip(available, reference)):
            if not np.array_equal(actual_valid[slot], valid):
                raise RuntimeError(f'CUDA/NumPy validity mismatch: sequence={seq["seq_id"]} frame={index} offset={off}')
            np.testing.assert_allclose(actual[slot], expected, rtol=1e-5, atol=2e-6,
                err_msg=f'CUDA/NumPy residual mismatch: sequence={seq["seq_id"]} frame={index} offset={off}')
            maximum_error = max(maximum_error, float(np.max(np.abs(actual[slot]-expected))))
    report = dict(sequence=seq['seq_id'], verified_frames=probes, max_absolute_error=maximum_error,
                  cpu_compute_seconds=cpu_seconds, cuda_compute_seconds=cuda_seconds,
                  compute_speedup=cpu_seconds/max(cuda_seconds, 1e-9),
                  boundary_corrected_points=computer.corrected_points)
    if computer.device.type == 'cuda':
        report.update(gpu=torch.cuda.get_device_name(computer.device),
            peak_allocated_MiB=torch.cuda.max_memory_allocated(computer.device)/2**20)
    print('[cuda-reference-check] '+json.dumps(report), flush=True)
    return report


def prepare_sequence(job):
    cfg, seq, targets, offsets, overwrite = job[:5]
    device, verify_only = job[5:] if len(job) > 5 else ('cpu', False)
    @lru_cache(maxsize=64)
    def load(index):
        return load_scan_xyzi(seq['paths'][index][0])
    computer = None
    verification = None
    if device == 'cuda':
        from helper.mfmos_residual_torch import TorchResidualComputer
        computer = TorchResidualComputer(cfg)
        verification = verify_cuda(cfg, seq, targets, offsets, computer, load)
    if verify_only:
        return verification
    spec = protocol.settings(cfg)
    seq_dir = Path(seq['paths'][0][0]).parent.parent
    directories = {off: protocol.check_cache(cfg, seq_dir, spec, off, create=True) for off in offsets}
    shape = (int(cfg['model_params']['grid_height']), int(cfg['model_params']['grid_width']))
    written = skipped = valid_count = pixels = 0
    value_sum = value_max = 0.
    for position, index in enumerate(targets):
        stem = Path(seq['paths'][index][0]).stem
        missing = []
        for off in offsets:
            path = directories[off]/(stem+'.npz')
            if path.exists() and not overwrite:
                # Resume validates existing frames; corrupt files fail loudly.
                protocol.load_residual(path, shape)
                skipped += 1
            else:
                missing.append(off)
        if not missing:
            continue
        current = load(index)
        available = [off for off in missing if index >= off]
        if computer:
            residuals, masks = computer.compute(current, [load(index-off) for off in available],
                seq['poses'][index], [seq['poses'][index-off] for off in available])
            computed = {off: (residuals[slot], masks[slot]) for slot, off in enumerate(available)}
        else:
            current_range = project_range_for_residual(current, cfg)
        for off in missing:
            if index < off:
                residual = np.zeros(shape, np.float32)
                valid = np.zeros(shape, bool)
            elif computer:
                residual, valid = computed[off]
            else:
                past = load(index-off)
                residual, valid = compute_residual_image(current, past, seq['poses'][index],
                    seq['poses'][index-off], cfg, off, return_valid=True, current_range=current_range)
            protocol.save_residual(directories[off]/(stem+'.npz'), residual, valid)
            written += 1
            valid_count += int(valid.sum())
            pixels += valid.size
            value_sum += float(residual[valid].sum(dtype=np.float64))
            value_max = max(value_max, float(residual.max()))
        if position % 100 == 0:
            print(f'[prepare] sequence={seq["seq_id"]} target={position+1}/{len(targets)} written={written} skipped={skipped}', flush=True)
    return dict(sequence=seq['seq_id'], targets=len(targets), written=written, skipped=skipped,
                new_valid_pixels=valid_count, new_pixels=pixels,
                new_valid_ratio=valid_count/max(pixels, 1),
                new_valid_mean=value_sum/max(valid_count, 1), new_max=value_max)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_path', required=True, type=Path)
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--splits', nargs='+', choices=['train', 'val', 'test'], default=['train', 'val'])
    parser.add_argument('--seq-id', '--seq_id', dest='seq_id')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--verify-only', action='store_true', help='CUDA/NumPy parity and compute timing only; no cache writes')
    parser.add_argument('--max-frames', type=int, help='Maximum TARGET frames per sequence; smoke preparation only')
    parser.add_argument('--dry-run', action='store_true', help='List targets and size without creating caches')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    if args.workers < 1 or (args.max_frames is not None and args.max_frames < 1):
        parser.error('workers and max-frames must be positive')
    if args.device == 'cuda' and args.workers != 1:
        parser.error('CUDA uses one process with batched offsets; set --workers 1')
    if args.verify_only and args.device != 'cuda':
        parser.error('--verify-only requires --device cuda')
    cfg = yaml.safe_load(protocol.resolve_path(args.cfg_path).read_text())
    if args.dataset_root:
        cfg['dataset_path'] = str(args.dataset_root)
    protocol.validate_config(cfg)
    spec = protocol.settings(cfg)
    requested = {str(s).zfill(2): split for split in args.splits
                 for s in cfg['mos_data_params'][split+'_sequences']}
    if args.seq_id:
        seq_id = args.seq_id.zfill(2)
        requested = {k: v for k, v in requested.items() if k == seq_id}
        if not requested:
            parser.error('Requested sequence is not part of the requested splits')
    sequences = protocol.load_sequences(cfg['dataset_path'], requested)
    allowed = protocol.train_frames(spec, cfg['mos_data_params']['train_sequences']) if 'train' in args.splits else {}
    jobs, reports = [], []
    for seq in sequences:
        split = requested[seq['seq_id']]
        targets = [i for i, p in enumerate(seq['paths']) if split != 'train' or Path(p[0]).stem in allowed[seq['seq_id']]]
        if split == 'train' and len(targets) != len(allowed[seq['seq_id']]):
            raise FileNotFoundError(f'MF-MOS target scans missing in sequence {seq["seq_id"]}')
        if args.max_frames:
            targets = targets[:args.max_frames]
        offsets = protocol.ALL_OFFSETS if split == 'train' else protocol.offset_group(spec['eval_stride'])
        count = len(targets)*len(offsets)
        report = dict(sequence=seq['seq_id'], split=split, target_frames=len(targets), offsets=list(offsets),
                      files=count, uncompressed_GiB=count*int(cfg['model_params']['grid_height'])*int(cfg['model_params']['grid_width'])*5/2**30)
        reports.append(report)
        jobs.append((copy.deepcopy(cfg), seq, targets, offsets, args.overwrite, args.device, args.verify_only))
    print(json.dumps(dict(reference_commit=protocol.REFERENCE_COMMIT,
                         cache_root=spec.get('cache_root'),
                         device=args.device, verify_only=args.verify_only,
                         train_manifest_sha256=spec['train_manifest_sha256'], dry_run=args.dry_run,
                         sequences=reports), indent=2), flush=True)
    if args.dry_run:
        return reports
    if args.workers == 1:
        results = [prepare_sequence(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            results = list(pool.map(prepare_sequence, jobs))
    print(json.dumps(results, indent=2), flush=True)
    return results


if __name__ == '__main__':
    main()
