#!/usr/bin/env python3
"""Freeze a small target-only SemanticKITTI experiment, without changing data."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]
from helper.history_testbed import file_sha256, write_json
from helper.mfmos_residual import load_sequences
from train_temporal_mos_e2e import read_config, check_splits


def select_targets(sequences, count, offset, seed):
    """Sequence quotas proportional to length, time-stratified candidate pool.

    Select both moving-rich and moving-poor frames within each sequence. This
    is a deliberately diagnostic distribution, not the full benchmark estimate.
    """
    lengths = np.array([len(s['paths'])-offset for s in sequences])
    if count < len(sequences) or count > lengths.sum() or (lengths < 1).any():
        raise ValueError('Target count incompatible with available sequences/history')
    quotas = np.ones(len(sequences), dtype=int)
    for _ in range(count-len(sequences)):
        j = np.argmax(lengths/lengths.sum()*count-quotas)
        if quotas[j] >= lengths[j]:
            raise ValueError('Not enough candidates')
        quotas[j] += 1
    rng = np.random.default_rng(seed)
    selected = []
    for seq, quota, available in zip(sequences, quotas, lengths):
        pool_size = min(int(available), int(quota)*3)
        edges = np.linspace(offset, len(seq['paths']), pool_size+1).astype(int)
        pool = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            index = int(rng.integers(lo, hi))
            scan, label = map(Path, seq['paths'][index])
            labels = np.fromfile(label,dtype=np.uint32) & 0xffff
            if len(labels)*16 != scan.stat().st_size:
                raise ValueError(f'Scan/label size mismatch: {scan}')
            pool.append(dict(sequence=seq['seq_id'], frame=scan.stem, frame_index=index,
                history_frame=f'{index-offset:06d}', offset=offset,
                moving_points=int(((labels>=252)&(labels<=259)).sum()),
                nonmoving_vehicle_points=int(np.isin(labels,[10,13,16,18,20]).sum()),
                points=len(labels), scan_bytes=scan.stat().st_size, label_sha256=file_sha256(label)))
        # Alternating extremes retains moving examples and difficult static cases.
        pool.sort(key=lambda r:(r['moving_points'], -r['nonmoving_vehicle_points'], r['frame']))
        for i in range(int(quota)):
            selected.append(pool.pop(-1 if i%2 == 0 else 0))
        print(f"[select] {seq['seq_id']}: {quota} targets from {pool_size} candidates",flush=True)
    return sorted(selected,key=lambda r:(r['sequence'],r['frame']))


def prepare(config, dataset_path, output, train_count=512, val_count=256, seed=20261123):
    path,cfg = read_config(config)
    check_splits(cfg['mos_data_params'])
    if cfg['mos_data_params']['previous_offsets'] != [8]:
        raise ValueError('First testbed fixes the history offset to 8')
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    splits = {}
    for split,count in [('train',train_count),('val',val_count)]:
        sequences = load_sequences(dataset_path,cfg['mos_data_params'][split+'_sequences'])
        rows = select_targets(sequences,count,8,seed+(split=='val'))
        splits[split] = rows
        write_json(output/f'{split}.json',rows)
    manifest = dict(schema_version=1, selection_seed=seed, base_config=cfg,
        base_config_sha256=file_sha256(path), previous_offsets=[8],
        selection='proportional sequence quotas; time-stratified candidates; alternate high/low moving-point counts',
        history_policy='only targets filtered; all original scans and poses retained',
        splits={split:dict(file=split+'.json',sha256=file_sha256(output/f'{split}.json'),
            count=len(rows), sequences=dict(Counter(r['sequence'] for r in rows)),
            targets_with_moving=sum(r['moving_points']>0 for r in rows),
            targets_with_static_vehicles=sum(r['nonmoving_vehicle_points']>0 for r in rows))
            for split,rows in splits.items()})
    write_json(output/'manifest.json',manifest)
    print(f'[ready] {output}/manifest.json',flush=True)
    return manifest


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/mos_semanticKitti_temporal_e2e_mfmos_motion.yaml')
    parser.add_argument('--dataset-path',default='/hpc/SemanticKitti/dataset/sequences')
    parser.add_argument('--output',default='experiments/history_usage/data_v1')
    parser.add_argument('--train-count',type=int,default=512)
    parser.add_argument('--val-count',type=int,default=256)
    parser.add_argument('--seed',type=int,default=20261123)
    args=parser.parse_args()
    prepare(args.config,args.dataset_path,args.output,args.train_count,args.val_count,args.seed)
