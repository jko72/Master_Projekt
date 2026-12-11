#!/usr/bin/env python3
"""Compare matched stride-8 and stride-16 checkpoints on the frozen Sequence 08."""

import argparse
from pathlib import Path

import torch
import yaml

from compare_temporal_delta_decoders import (A_RUN, aggregate, evaluate_condition, native_signature,
                                             paired, read_json, file_sha256, write_rows)
from run_temporal_delta_stride16 import CHAIN_ROOT, FAMILIES, MODELS, ROOT, UPDATES_PER_EPOCH
from temporal_delta_history import MODES, SequenceInputs, load_adapter, write_json
from train_temporal_mos_e2e import seed_all


STRIDE8_MODELS = tuple(f'salsanext_{family}' for family in FAMILIES)
STRIDE8_RUNS = (A_RUN, *(ROOT/'experiments/temporal_delta_fulltrain/decoder_training'/name for name in (
    'salsanext_temporal_delta_decoder_current_skips_20261207_102125',
    'salsanext_temporal_delta_decoder_temporal_skip_20261208_195249')))


def epoch_checkpoint(run, model, epoch):
    prefix = '' if model == STRIDE8_MODELS[0] else f'{model}_'
    return run/'checkpoints'/f'{prefix}epoch_{epoch:03d}.pt'


def checkpoints(chain, epoch):
    deep = read_json(chain/'summary.json')
    if deep['state'] != 'COMPLETED':
        raise ValueError(f'The stride-16 chain is not complete: {chain}')
    runs = {r['model']: Path(r['run_dir']) for r in deep['models'] if r['status'] == 'COMPLETED'}
    for arm, shallow, deeper, old_run in zip('ABC', STRIDE8_MODELS, MODELS, STRIDE8_RUNS):
        yield arm, 8, shallow, epoch_checkpoint(old_run, shallow, epoch)
        yield arm, 16, deeper, epoch_checkpoint(runs[deeper], deeper, epoch)


def stride_differences(metrics):
    lookup = {(r['arm'], r['stride'], r['mode']): r for r in metrics}
    for (arm, stride, mode), deep in lookup.items():
        if stride != 16 or (arm, 8, mode) not in lookup:
            continue
        shallow = lookup[arm, 8, mode]
        row = dict(arm=arm, mode=mode)
        for key in ('point_moving_iou', 'point_moving_precision', 'point_moving_recall', 'average_precision'):
            if deep.get(key) is not None and shallow.get(key) is not None:
                row[key+'_pp'] = 100*(deep[key]-shallow[key])
        for key in ('tp_moving', 'fp_moving', 'fn_moving', 'ring_fp', 'background_fp'):
            if key in deep:
                row['delta_'+key] = deep[key]-shallow[key]
        yield row


@torch.inference_mode()
def evaluate(chain, epoch, device, output):
    fixed_path = A_RUN/'history_validation/frame_donor_full.json'
    fixed = read_json(fixed_path)
    if fixed['history_offset'] != 8 or len(fixed['rows']) != 4063:
        raise ValueError('Expected the archived full Sequence 08 protocol')
    cfg_a = yaml.safe_load((A_RUN/'config.yaml').read_text())
    signature = native_signature(cfg_a)
    reader = SequenceInputs(Path(cfg_a['dataset_path']), cfg_a, {}, fixed)
    source = [dict(row, subset='other') for row in fixed['rows']]
    records, blocks, totals, contrasts, inventory, basis = [], [], [], [], [], {}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'frame_donor_manifest.json', fixed)
    seed_all(cfg_a['mos_train_params']['seed'], cfg_a['mos_train_params']['deterministic'])
    for arm, stride, name, checkpoint in checkpoints(chain, epoch):
        identity = dict(arm=arm, stride=stride, model=name, epoch=epoch)
        entry = dict(identity, checkpoint=str(checkpoint.resolve()), available=checkpoint.is_file())
        inventory.append(entry)
        if not checkpoint.is_file():
            if stride == 16:
                raise FileNotFoundError(checkpoint)
            print(f'[missing reference] {checkpoint}', flush=True)
            continue
        model, cfg, payload = load_adapter(checkpoint, device)
        if (payload['epoch'] != epoch or payload['optimizer_updates'] != epoch*UPDATES_PER_EPOCH
                or cfg['mos_model_params']['name'] != name or model.central_stride != stride
                or native_signature(cfg) != signature):
            raise ValueError(f'Checkpoint does not match the paired protocol: {checkpoint}')
        entry['sha256'] = file_sha256(checkpoint)
        print(f'[strict-load] {name} epoch={epoch} {entry["sha256"]}', flush=True)
        modes = (*MODES, 'donor_at_skip_only') if arm == 'C' else MODES
        model_totals = []
        key = ('arm', 'stride', 'model', 'checkpoint_epoch', 'mode')
        for mode in modes:
            values, _, ap = evaluate_condition(output, arm, name, model, mode, reader, source, device)
            for value in values:
                value.update(stride=stride, checkpoint_epoch=epoch)
                frame_fingerprint = (value['n_gt_valid'], value['tp_moving']+value['fn_moving'])
                if basis.setdefault(value['frame'], frame_fingerprint) != frame_fingerprint:
                    raise ValueError(f"Different point basis on frame {value['frame']}")
            [total] = aggregate(values, key)
            model_totals.append(dict(total, average_precision=ap))
            records.extend(values)
            blocks.extend(aggregate(values, (*key, 'block')))
        totals.extend(model_totals)
        contrasts.append(dict(identity, **paired(model_totals)))
        if arm == 'C':
            normal, donor = (next(r for r in model_totals if r['mode'] == mode)
                             for mode in ('full', 'donor_at_skip_only'))
            contrasts[-1].update(skip_only_iou_pp=100*(normal['point_moving_iou']-donor['point_moving_iou']),
                                 skip_only_tp=normal['tp_moving']-donor['tp_moving'],
                                 skip_only_fp=normal['fp_moving']-donor['fp_moving'],
                                 skip_only_ring_fp=normal['ring_fp']-donor['ring_fp'],
                                 central_delta_identical=True)
        del model
        write_rows(output/'frame_metriken.csv', records)
        write_rows(output/'block_metriken.csv', blocks)
        write_rows(output/'gesamtmetriken.csv', totals)
    write_rows(output/'history_vergleiche.csv', contrasts)
    write_rows(output/'stride16_minus_stride8.csv', list(stride_differences(totals)))
    write_json(output/'inventar.json', dict(epoch=epoch, frame_manifest_sha256=file_sha256(fixed_path), models=inventory))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chain', type=Path, default=CHAIN_ROOT)
    parser.add_argument('--epoch', type=int, default=10, choices=range(1, 11))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.chain, args.epoch, torch.device(args.device), args.output)


if __name__ == '__main__':
    main()
