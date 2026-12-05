#!/usr/bin/env python3
"""Verify the production direct delta model against the recorded C-8×64 pilot."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

import train_temporal_mos_e2e as trainer
from evaluate_mos_benchmark import index_sequences, load_poses, sequence_root, temporal_input
from helper.history_testbed import file_sha256, write_json
from helper.mos_augmentation import TemporalMOSAugmentation, augmentation_settings
from helper.mos_benchmark_eval import add_counts, point_counts
from mos_models import build_mos_model
from mos_models.salsanext_temporal_delta import MODEL_NAME, SalsaNextTemporalDelta
from mos_models.salsanext_temporal_e2e import SalsaNextTemporalE2E
from temporal_c_resolution import MODES, ValidationInputs, logits
from temporal_c_resolution_analysis import verify_artifact
from temporal_c_seq08_data import load_json
from temporal_mos_short_core import write_rows


@torch.inference_mode()
def parity(pilot, dataset, device, output):
    manifest = load_json(pilot/'manifest.json')
    entry = manifest['variants']['C_8x64']
    checkpoint = verify_artifact(pilot, entry['checkpoint'])
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (payload['variant'], payload['seed'], payload['updates']) != ('C_8x64', 42, 300):
        raise ValueError('Expected the saved pilot at Seed 42 and update 300')
    cfg = deepcopy(payload['config'])
    cfg['mos_model_params']['name'] = MODEL_NAME
    for key in ('gamma_init', 'temporal_skip2'):
        cfg['mos_model_params'].pop(key, None)
    trainer.seed_all(payload['seed'], True)
    model = build_mos_model(cfg).to(device).eval()
    if not isinstance(model, SalsaNextTemporalDelta):
        raise TypeError('Factory did not select the direct delta model')
    model.load_state_dict(payload['model_state_dict'], strict=True)
    import csv
    with verify_artifact(pilot, manifest['point_archive']).open() as handle:
        archive = {(int(r['frame']), r['mode']): r for r in csv.DictReader(handle)}
    reader = ValidationInputs(dataset, cfg, archive)
    rows = []
    totals = {mode: {} for mode in MODES}
    for info in entry['logit_files']:
        frame = info['current_frame']
        cases = reader.inputs(frame)
        with (np.load(verify_artifact(pilot, info['point_basis']), allow_pickle=False) as basis,
              np.load(verify_artifact(pilot, info), allow_pickle=False) as saved):
            for idx, (mode, case) in enumerate(cases.items()):
                native, full = logits(model, tuple(value.to(device) for value in case), [8, 64])
                diffs = dict(native_max_abs=float(np.max(np.abs(native[0]-saved['logits_native'][idx]))),
                             range_max_abs=float(np.max(np.abs(full[0]-saved['logits_range'][idx]))))
                counts = point_counts(full[0].argmax(0)[basis['rows'], basis['cols']], basis['target'])
                if max(diffs.values()) > 1e-6 or counts != info['forward_point_counts'][mode]:
                    raise ValueError(f'Pilot parity mismatch at {frame:06d}/{mode}: {diffs}, {counts}')
                add_counts(totals[mode], counts)
                rows.append(dict(frame=frame, mode=mode, **diffs, **counts))
    write_rows(output/'pilot_parity.csv', rows)
    return dict(model=MODEL_NAME, checkpoint=str(checkpoint), sha256=file_sha256(checkpoint),
                state_dict='strict; identical keys', cases=len(rows),
                native_max_abs=max(r['native_max_abs'] for r in rows),
                range_max_abs=max(r['range_max_abs'] for r in rows), point_counts=totals, atol=1e-6)


@torch.inference_mode()
def legacy(config, checkpoint, dataset, device):
    _, cfg = trainer.read_config(config)
    model = build_mos_model(cfg).to(device).eval()
    if type(model) is not SalsaNextTemporalE2E:
        raise TypeError('The old YAML no longer selects SalsaNextTemporalE2E')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(payload['model_state_dict'], strict=True)
    root = sequence_root(dataset)
    scans = index_sequences(root, ['08'])['08']
    poses = load_poses(root/'08', len(scans))
    inputs, missing = temporal_input(scans, 212, poses, cfg, 'strict', True)
    output = model(*(value.to(device) for value in inputs))
    if missing or list(output.shape) != [1, 2, 64, 2048] or not bool(torch.isfinite(output).all()):
        raise ValueError('Old checkpoint normal Forward failed')
    return dict(model=type(model).__name__, checkpoint=str(checkpoint), sha256=file_sha256(checkpoint),
                config=str(config), shape=list(output.shape), frame='08/000212', strict=True)


def augmentation():
    aug = TemporalMOSAugmentation(augmentation_settings({'mode': 'lmnet'}, 'range_xyz_intensity'), 'train')
    labels = np.asarray([0, 1, 0])
    current = np.asarray([[1, 2, 0, .2], [4, 5, 0, .3], [7, 8, 0, .4]], np.float32)
    translation = np.asarray([.25, 2., -.5], np.float32)
    history = current.copy()
    history[:, 0] += 3
    actual, target = aug.raw_scans([history, current], labels,
                                   parameters=dict(flip=True, translation=translation, drop_indices=[0]))
    def transform(points):
        expected = points.copy()
        expected[:, 1] *= -1
        expected[:, :3] += translation
        return expected
    assert np.array_equal(actual[0], transform(history))
    assert np.array_equal(actual[1], transform(current)[1:]) and np.array_equal(target, labels[1:])
    return 'Identical raw flip/translation for History and Current, Current deletion applied to labels before projection'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--legacy-config', type=Path, required=True)
    parser.add_argument('--legacy-checkpoint', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(parity=parity(args.pilot, args.dataset_root, device, args.output),
                  legacy=legacy(args.legacy_config, args.legacy_checkpoint, args.dataset_root, device),
                  augmentation=augmentation())
    write_json(args.output/'verification.json', result)
    print(result, flush=True)
