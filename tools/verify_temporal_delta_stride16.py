#!/usr/bin/env python3
"""Verify three regular-trainer smoke runs and the archived stride-8 protocol."""

import argparse
import csv
import itertools
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import torch
import yaml

import run_temporal_delta_stride16 as launcher
from evaluate_temporal_delta_stride16 import STRIDE8_MODELS, STRIDE8_RUNS, epoch_checkpoint
from helper.mos_optimization import make_optimizer, make_scheduler
from temporal_delta_history import (PROBE_FRAMES, SequenceInputs, file_sha256, load_adapter,
                                    read_json, shared_decoder_initialization, write_json)
from train_temporal_mos_e2e import build_mos_model, make_loader, read_config, seed_all
from verify_temporal_delta_decoders import verify_forward


def verify_schedule(run, cfg, updates, epochs):
    optimizer = make_optimizer([torch.nn.Parameter(torch.zeros(1))], cfg)
    schedule = make_scheduler(optimizer, cfg, updates)
    with (run/'csv/lr_updates.csv').open() as stream:
        traces = csv.DictReader(stream)
        lr_first = schedule.get_last_lr()[0]
        for update in range(1, updates*epochs+1):
            row = next(traces)
            used = schedule.get_last_lr()[0]
            schedule.step()
            if (int(row['optimizer_update']) != update or int(row['epoch']) != (update-1)//updates+1
                    or float(row['lr_used']) != used or float(row['next_lr']) != schedule.get_last_lr()[0]):
                raise ValueError(f'LR differs from {run} at update {update}')
    with (run/'csv/epochs.csv').open() as stream:
        if any(int(r['train_optimizer_updates']) != updates or int(r['train_samples']) != 2*updates
               for r in itertools.islice(csv.DictReader(stream), epochs)):
            raise ValueError(f'Archived update or sample count differs: {run}')
    return dict(updates=updates*epochs, warmup_steps=schedule.warmup_steps,
                first_lr=lr_first, lr_after_last_update=schedule.get_last_lr()[0])


def first_training_batch(cfg):
    train = cfg['mos_train_params']
    seed_all(train['seed'], train['deterministic'])
    loader = make_loader(cfg, 'train', train['batch_size'], train['num_workers'], torch.device('cpu'))
    assert len(loader.dataset) == 19050 and len(loader) == launcher.UPDATES_PER_EPOCH
    if hasattr(loader.dataset, 'set_epoch'):
        loader.dataset.set_epoch(1)
    return next(iter(loader))[:4]


def verify_protocol():
    initial, rngs, entries = {}, {}, {}
    for shallow, deep, run in zip(STRIDE8_MODELS, launcher.MODELS, STRIDE8_RUNS):
        source = run/'config_source.yaml'
        _, archived = read_config(source)
        effective = yaml.safe_load((run/'config.yaml').read_text())
        _, new = read_config(launcher.CONFIGS[deep])
        assert effective['mos_train_params']['epochs'] == 50
        assert {k: v for k, v in archived['mos_train_params'].items() if k != 'epochs'} == {
            k: v for k, v in effective['mos_train_params'].items() if k != 'epochs'}
        for key in ('model_params', 'mos_data_params', 'mos_augmentation', 'mos_auxiliary', 'dataset_path'):
            assert new[key] == effective[key], (deep, key)
        assert new['mos_train_params'] == dict(effective['mos_train_params'], epochs=10)
        assert new['mos_model_params'] == dict(effective['mos_model_params'], name=deep, radius=1)
        assert new['mos_history_validation']['frame_manifest'] == effective['mos_history_validation']['frame_manifest']
        assert read_json(Path(new['mos_history_validation']['monitor_manifest']))['rows'] == read_json(
            run/'history_validation/fixed_monitor.json')['rows']

        old_batch, new_batch = first_training_batch(effective), first_training_batch(new)
        assert all(torch.equal(a, b) for a, b in zip(old_batch, new_batch))
        seed_all(42)
        old_model = build_mos_model(archived)
        seed_all(42)
        deep_model = build_mos_model(new)
        assert type(old_model) is type(deep_model) and old_model.central_stride == 8 and deep_model.central_stride == 16
        prefix = {k: v for k, v in old_model.state_dict().items() if k.startswith('encoder.')}
        for key, tensor in prefix.items():
            assert torch.equal(tensor, deep_model.state_dict()[key]), key
        initial[deep] = deep_model.state_dict()
        rngs[deep] = torch.get_rng_state()
        cp = epoch_checkpoint(run, shallow, 10)
        reference = dict(path=str(cp), available=cp.is_file())
        if cp.is_file():
            strict, _, payload = load_adapter(cp, torch.device('cpu'))
            assert type(strict) is type(old_model) and payload['optimizer_updates'] == 95250 and payload['epoch'] == 10
            reference.update(sha256=file_sha256(cp), strict_reload=True)
        entries[deep] = dict(source_yaml=str(source), config=str(launcher.CONFIGS[deep]),
                             stride8_epoch10=reference, same_first_augmented_batch=True,
                             shared_encoder_prefix_tensors=len(prefix),
                             lr=verify_schedule(run, new['mos_train_params'], launcher.UPDATES_PER_EPOCH, 10))
    a, b, c = launcher.MODELS
    names = {name for name in initial[a] if name.startswith(('encoder.', 'temporal.'))}
    for name in names:
        assert torch.equal(initial[a][name], initial[b][name]) and torch.equal(initial[b][name], initial[c][name])
    assert set(initial[b]) == {k for k in initial[c] if not k.startswith('skip_')}
    assert all(torch.equal(tensor, initial[c][key]) for key, tensor in initial[b].items())
    assert torch.equal(rngs[b], rngs[c])
    return dict(models=entries, shared_encoder_and_attention_tensors=len(names),
                shared_decoder_tensors=len(initial[b]), identical_rng_B_C=True)


@torch.inference_mode()
def verify_full_encoder(model, cfg, device):
    fixed_path = cfg['mos_history_validation']['frame_manifest']
    fixed = read_json(Path(fixed_path))
    reader = SequenceInputs(Path(cfg['dataset_path']), cfg, {}, fixed)
    row = next(r for r in fixed['rows'] if r['current_frame'] == PROBE_FRAMES[0])
    cases, _, _, _ = reader.read_row(dict(row, subset='other'))
    observed = {}

    def store(name):
        return lambda _m, _a, value: observed.__setitem__(name, value)

    handles = [
        model.encoder.res_block4.register_forward_hook(store('fourth_pool')),
        model.encoder.res_block5.register_forward_hook(store('bottleneck')),
        model.temporal.register_forward_pre_hook(lambda _m, args: observed.update(query=args[0], history=args[1])),
        model.temporal.register_forward_hook(store('delta')),
    ]
    if hasattr(model, 'spatial_head'):
        handles.extend((model.spatial_head.register_forward_pre_hook(
            lambda _m, args: observed.update(head_input=args[0])),
            model.spatial_head.register_forward_hook(store('native'))))
    try:
        logits = model(*(v.to(device) for v in cases['full']))
        actual = observed['bottleneck']
        assert observed['fourth_pool'][0].shape == actual.shape == (2, 256, 4, 128)
        assert observed['fourth_pool'][1].shape == (2, 256, 8, 256)
        assert torch.equal(observed['query'], actual[1:]) and torch.equal(observed['history'][0], actual[:1])
        assert logits.shape == (1, 2, 64, 2048) and model.temporal.radius == 1
        if hasattr(model, 'spatial_head'):
            assert observed['native'].shape == (1, 2, 4, 128)
            assert torch.equal(observed['head_input'], observed['delta'])
    finally:
        for handle in handles:
            handle.remove()
    return dict(fourth_pool=list(observed['fourth_pool'][0].shape), bottleneck=list(actual.shape),
                attention_uses_actual_bottleneck=True, final_shape=list(logits.shape))


def verify_launcher():
    """Simulate a B failure without starting any regular trainer process."""
    starts = []

    def fake_train(command, *, stdout, **kwargs):
        name = next(name for name, cfg in launcher.CONFIGS.items() if str(cfg) in command)
        starts.append(name)
        if name == launcher.MODELS[1] and starts.count(name) == 1:
            raise subprocess.CalledProcessError(1, command)
        stdout.write('completed\n')

    def fake_completed(record):
        if Path(record['log']).read_text() == 'completed\n':
            return dict(status='COMPLETED', checkpoint='verified_epoch_010.pt')
        return None

    a, b, c = launcher.MODELS
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        with patch.object(launcher.subprocess, 'run', side_effect=fake_train), patch.object(
                launcher, 'completed_run', side_effect=fake_completed):
            try:
                launcher.run_chain(root, 0)
            except subprocess.CalledProcessError:
                assert starts == [a, b]
                assert [r['status'] for r in read_json(root/'summary.json')['models']] == [
                    'COMPLETED', 'FAILED', 'PLANNED']
            else:
                raise AssertionError('The launcher ignored a failed model')
            launcher.run_chain(root, 0)
            assert starts == [a, b, b, c]
            launcher.run_chain(root, 0)
            assert starts == [a, b, b, c] and read_json(root/'summary.json')['state'] == 'COMPLETED'
    return dict(order='A → B → C', stops_on_failure=True, reuses_completed_runs=True, simulated=True)


def verify_smokes(root, protocol, device):
    for name in launcher.MODELS:
        [checkpoint] = (root/name).glob(f'*/checkpoints/{name}_epoch_001.pt')
        model, cfg, payload = load_adapter(checkpoint, device)
        assert payload['epoch'] == 1 and payload.get('model_name') == name and payload['optimizer_updates'] == 1
        evidence = read_json(checkpoint.parent.parent/'delta_training_smoke.json')
        assert evidence['optimizer_updates'] == 1 and evidence['central_radius'] == 1
        assert evidence['shapes']['delta'] == [2, 256, 4, 128]
        assert evidence['shapes']['final'] == [2, 2, 64, 2048]
        hook_check = verify_full_encoder(model, cfg, device)
        count = dict(total_parameters=sum(p.numel() for p in model.parameters()),
                     trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        metadata = cfg['run_metadata']
        assert count['total_parameters'] == metadata['total_parameters']
        result = dict(checkpoint=str(checkpoint), sha256=file_sha256(checkpoint),
                      strict_reload=True, training=evidence, hooks=hook_check, **count)
        del model
        if name in launcher.MODELS[1:]:
            seed_all(42)
            fresh = build_mos_model(read_config(launcher.CONFIGS[name])[1])
            initialization = shared_decoder_initialization(fresh)
            assert metadata['decoder_initialization'] == initialization
            result['decoder_hooks'] = verify_forward(checkpoint, device, initialization)
            if name == launcher.MODELS[2]:
                hooks = result['decoder_hooks']
                assert hooks['current_skip_stages'] == [1, 3, 4]
                assert hooks['temporal_skip_stage'] == 2 and hooks['temporal_skip_feature_shape'] == [1, 64, 16, 512]
                assert hooks['skip_only_central_delta_identical']
                assert hooks['logits_max_difference']['skip_only'] > 0
        protocol['models'][name]['smoke'] = result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    protocol = verify_protocol()
    protocol['launcher'] = verify_launcher()
    verify_smokes(args.integration, protocol, torch.device('cuda'))
    path = args.integration/'verification.json'
    write_json(path, protocol)
    print(f'Verified all three real smoke runs, schedules, references and launcher. {path}', flush=True)


if __name__ == '__main__':
    main()
