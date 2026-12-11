#!/usr/bin/env python3
"""Verify experiment configuration, shared initialization and reloaded decoder smoke checkpoints."""

import argparse
from pathlib import Path

import torch
import yaml

from compare_temporal_delta_decoders import A_RUN, ROOT, validate_training_protocol
from temporal_delta_history import (SequenceInputs, load_adapter, read_json, shared_decoder_initialization,
                                    write_json, file_sha256)
from train_temporal_mos_e2e import build_mos_model, make_loader, read_config, seed_all


YAMLS = tuple(ROOT/f'src/configs/mos_semanticKitti_temporal_delta_decoder_{suffix}.yaml'
              for suffix in ('current_skips', 'temporal_skip'))


def verify_training_setup():
    a = yaml.safe_load((A_RUN/'config.yaml').read_text())
    configs = [read_config(path)[1] for path in YAMLS]
    b, c = configs
    for cfg in configs:
        validate_training_protocol(cfg, a)
    if b['mos_train_params'] != c['mos_train_params']:
        raise ValueError('B and C must use the same training protocol')
    states, hashes, rngs = [], [], []
    for cfg in configs:
        train = cfg['mos_train_params']
        seed_all(train['seed'], train['deterministic'])
        model = build_mos_model(cfg)
        states.append(model.state_dict())
        hashes.append(shared_decoder_initialization(model))
        rngs.append(torch.get_rng_state())
    left, right = states
    if (hashes[0] != hashes[1] or set(left) != {key for key in right if not key.startswith('skip_')}
            or any(not torch.equal(tensor, right[key]) for key, tensor in left.items())
            or not torch.equal(*rngs)):
        raise ValueError('Common initialization is not bitwise identical')

    batches = []
    for cfg in (a, b, c):
        train = cfg['mos_train_params']
        seed_all(train['seed'], train['deterministic'])
        loader = make_loader(cfg, 'train', train['batch_size'], train['num_workers'], torch.device('cpu'))
        if hasattr(loader.dataset, 'set_epoch'):
            loader.dataset.set_epoch(1)
        batches.append(next(iter(loader))[:4])
        assert len(loader.dataset) == 19050
    if any(not torch.equal(t[:1], ref[:1]) for batch in batches[1:] for t, ref in zip(batch, batches[0])):
        raise ValueError('First augmented sample differs across arms')
    if any(not torch.equal(x, y) for x, y in zip(*batches[1:])):
        raise ValueError('First augmented batch differs between B and C')
    return hashes[0]


@torch.inference_mode()
def verify_forward(checkpoint, device, initialization):
    model, cfg, payload = load_adapter(checkpoint, device)
    if payload['epoch'] != 1 or payload['optimizer_updates'] != 1:
        raise ValueError('Expected the one-update integration checkpoint')
    name = cfg['mos_model_params']['name']
    if cfg['run_metadata']['decoder_initialization'] != initialization:
        raise ValueError(f'Smoke trainer initialized common weights differently for {name}')
    fixed = read_json(A_RUN/'history_validation/frame_donor_full.json')
    reader = SequenceInputs(Path(cfg['dataset_path']), cfg, {}, fixed)
    row = next(r for r in fixed['rows'] if r['current_frame'] == 212)
    cases, _, _, _ = reader.read_row(dict(row, subset='other'))
    cases = {mode: tuple(t.to(device) for t in values) for mode, values in cases.items()}
    snapshots = {}
    seen = {}

    def store(key, tensor):
        seen[key] = tensor.detach().cpu()

    def attention_inputs(key):
        def capture(_layer, args):
            store(key+'_current', args[0])
            store(key+'_history', args[1])
            store(key+'_history_valid', args[3])
        return capture

    handles = [
        model.temporal.register_forward_pre_hook(attention_inputs('central')),
        model.temporal.register_forward_hook(lambda _m, _a, value: store('central_delta', value))]
    for i, stage in enumerate(model.ups, 1):
        def capture(_stage, args, index=i):
            if index == 1:
                store('decoder_input', args[0])
            store(f'skip_{index}', args[1])
        handles.append(stage.register_forward_pre_hook(capture))
    temporal = hasattr(model, 'skip_attention')
    if temporal:
        handles.append(model.skip_attention.register_forward_pre_hook(attention_inputs('skip')))
    try:
        for mode, values in cases.items():
            seen = {}
            store('logits', model(*values))
            snapshots[mode] = seen
        if temporal:
            donor = cases['alternate_history']
            seen = {}
            store('logits', model(*cases['full'], skip_history=(donor[0][:, :-1], donor[1][:, :-1])))
            snapshots['skip_only'] = seen
    finally:
        for handle in handles:
            handle.remove()
    full, foreign, mask = (snapshots[mode] for mode in ('full', 'alternate_history', 'mask_history'))
    temporal_stage = model.temporal_skip_index+1 if temporal else None
    current_indices = tuple(i for i in range(1, len(model.ups)+1) if i != temporal_stage)
    for mode, record in snapshots.items():
        if (record['logits'].shape != (1, 2, 64, 2048) or not record['logits'].isfinite().all()
                or not torch.equal(record['central_delta'], record['decoder_input'])):
            raise ValueError(f'{name} {mode} did not decode an unscaled finite delta')
        if any(not torch.equal(record[f'skip_{i}'], full[f'skip_{i}']) for i in current_indices):
            raise ValueError('A Current-only skip received historical information')
    paths = ('central', 'skip') if temporal else ('central',)
    for path in paths:
        if (mask[path+'_history_valid'].any() or not full[path+'_history_valid'].any()
                or not foreign[path+'_history_valid'].any()
                or torch.equal(foreign[path+'_history'], full[path+'_history'])):
            raise ValueError(f'History intervention failed on {path}')
    central_identical = None
    if temporal:
        skip_only = snapshots['skip_only']
        central_identical = torch.equal(skip_only['central_delta'], full['central_delta'])
        skip_key = f'skip_{temporal_stage}'
        if (not central_identical or not torch.equal(skip_only['skip_history_valid'], foreign['skip_history_valid'])
                or not torch.equal(skip_only['central_history'], full['central_history'])
                or torch.equal(skip_only[skip_key], full[skip_key])
                or torch.equal(mask[skip_key], full[skip_key])):
            raise ValueError('The targeted donor must affect only the temporal skip input upstream of decoding')
    smoke = read_json(checkpoint.parent.parent/'delta_training_smoke.json')
    return dict(model=name, checkpoint=str(checkpoint.resolve()), sha256=file_sha256(checkpoint), strict_reload=True,
                parameters=cfg['run_metadata']['total_parameters'], training=smoke,
                compared_frame=row['current_frame'], current_skip_stages=list(current_indices),
                central_feature_shape=list(full['central_current'].shape), central_radius=model.temporal.radius,
                temporal_skip_stage=temporal_stage,
                temporal_skip_feature_shape=list(full['skip_current'].shape) if temporal else None,
                history_intervention_paths=list(paths), skip_only_central_delta_identical=central_identical,
                logits_max_difference={mode: float((record['logits']-full['logits']).abs().max())
                                       for mode, record in snapshots.items() if mode != 'full'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--b', type=Path)
    parser.add_argument('--c', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    initialization = verify_training_setup()
    result = dict(common_initialization=initialization, same_first_augmented_sample_as_A=True,
                  identical_first_augmented_batch_B_C=True)
    device = torch.device('cuda')
    for arm, path in (('B', args.b), ('C', args.c)):
        if path:
            result[arm] = verify_forward(path, device, initialization)
    write_json(args.output, result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
