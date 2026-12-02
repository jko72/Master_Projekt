#!/usr/bin/env python3
"""Fit the existing MOS paths on controlled, held-out History pairs."""

import argparse
import copy
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from train_history_testbed import CurrentOnlyReference, loader, training
from helper.history_testbed import (
    FixedUpdateSampler, ObjectSupervision, RangeComparisonHead,
    SyntheticHistoryPairs, configure_loss_protocol,
)
from helper.mos_optimization import LMNetWarmup, make_optimizer
from mos_models import build_mos_model


VARIANTS = ('current_only', 'range_mlp', 'concat_mlp', 'cross_attention')


def build_variant(cfg, variant):
    if variant == 'range_mlp':
        return RangeComparisonHead()
    options = copy.deepcopy(cfg)
    if variant == 'concat_mlp':
        options['mos_model_params']['temporal_fusion'] = 'concat_mlp'
    model = build_mos_model(options)
    if variant != 'current_only':
        return model
    return CurrentOnlyReference(model)


def verify_pairs(dataset):
    for k in range(0, len(dataset), 2):
        x0, valid0, dt0, y0, meta0 = dataset[k]
        x1, valid1, dt1, y1, meta1 = dataset[k + 1]
        mask = meta0['object_mask']
        if not (torch.equal(x0[-1], x1[-1]) and torch.equal(mask, meta1['object_mask'])
                and torch.equal(valid0, valid1) and torch.equal(dt0, dt1)
                and torch.equal(y0.ne(y1), mask) and not torch.equal(x0[0], x1[0])):
            raise ValueError(f'Invalid controlled pair {k // 2}')


@torch.no_grad()
def collect(model, dataset, device, capture_delta=False):
    model.eval()
    records, pooled = [], []
    handle = None
    captured = []
    if capture_delta:
        handle = model.temporal.change.register_forward_hook(
            lambda _module, _args, output: captured.append(output.detach()))
    try:
        for x, valid, dt, _, meta in loader(dataset, 4, 0, device):
            mask = meta['object_mask'].to(device)
            out = model(x.to(device), valid.to(device), dt.to(device))
            if isinstance(model, CurrentOnlyReference) and not torch.equal(out[::2], out[1::2]):
                raise ValueError('Current-only logits differed on identical Current')
            margin = (out[:, 1] - out[:, 0]).double()
            areas = mask.sum((1, 2))
            mean_margin = (margin * mask).sum((1, 2)) / areas
            prob = (out.double().softmax(1)[:, 1] * mask).sum((1, 2)) / areas
            records.extend(zip(meta['frame_stem'], mean_margin.tolist(), prob.tolist(),
                               areas.tolist()))
            if capture_delta:
                delta = captured.pop()
                weights = F.adaptive_avg_pool2d(mask[:, None].float(), delta.shape[-2:])
                pooled.append(((delta * weights).sum((2, 3)) / weights.sum((2, 3))).cpu())
    finally:
        if handle is not None:
            handle.remove()
    return records, torch.cat(pooled) if pooled else None


def evaluate_pairs(records, variant, output, seed, updates):
    rows = []
    for static, moving in zip(records[::2], records[1::2]):
        static_id, static_margin, static_prob, n = static
        moving_id, moving_margin, moving_prob, moving_n = moving
        if static_id != moving_id or n != moving_n:
            raise ValueError('Pair ordering mismatch')
        if variant == 'current_only' and static_margin != moving_margin:
            raise ValueError('Current-only model differed on identical Current')
        rows.append(dict(variant=variant, output=output, seed=seed, updates=updates,
                         scene=static_id, n_object_pixels=n, static_mean_margin=static_margin,
                         moving_mean_margin=moving_margin, margin_gap=moving_margin - static_margin,
                         moving_margin_higher=int(moving_margin > static_margin),
                         static_mean_probability=static_prob, moving_mean_probability=moving_prob,
                         both_correct=int(static_prob <= .5 < moving_prob),
                         both_correct_mean_margin=int(static_margin <= 0 < moving_margin)))
    return rows


def fit_delta_probe(train_delta, val_delta):
    """Linear readout of frozen, object-weighted pre-gamma features."""
    mean = train_delta.mean(0)
    std = train_delta.std(0).clamp_min(1e-6)
    features = (train_delta - mean) / std
    labels = torch.arange(len(features)) % 2
    probe = torch.nn.Linear(features.shape[1], 2)
    optimizer = torch.optim.LBFGS(probe.parameters(), max_iter=100, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(probe(features), labels) + .01 * probe.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        logits = probe((val_delta - mean) / std).double()
        return (logits[:, 1] - logits[:, 0]).tolist(), logits.softmax(1)[:, 1].tolist()


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg = yaml.safe_load(args.train_config.read_text())
    cfg['model_params'].update(grid_height=args.height, grid_width=args.width)
    cfg['mos_train_params'].update(num_workers=0, amp=False)
    configure_loss_protocol(cfg, 'balanced_object', 'synthetic')
    train_data = SyntheticHistoryPairs(cfg, args.train_pairs, seed=700)
    val_data = SyntheticHistoryPairs(cfg, args.val_pairs, seed=100700)
    verify_pairs(train_data)
    verify_pairs(val_data)
    device = torch.device(args.device)
    torch.set_num_threads(2)
    training.seed_all(args.seed, True)
    initial = build_variant(cfg, 'cross_attention')
    rows = []
    for variant in VARIANTS:
        training.seed_all(args.seed, True)
        model = build_variant(cfg, variant)
        if variant != 'range_mlp':
            backbone = model.model if variant == 'current_only' else model
            for name in ('encoder', 'decoder', 'semantic_adapter', 'semantic_gate'):
                if hasattr(initial, name):
                    getattr(backbone, name).load_state_dict(getattr(initial, name).state_dict())
        model.to(device)
        optimizer = make_optimizer((p for p in model.parameters() if p.requires_grad),
                                   cfg['mos_train_params'])
        scheduler = LMNetWarmup(optimizer, args.updates, min(10, args.updates) / args.updates, .99)
        criterion = training.make_criterion(cfg, device)
        sampler = FixedUpdateSampler(len(train_data), args.updates * args.batch_size, args.seed)
        batches = loader(ObjectSupervision(train_data), args.batch_size, 0, device, sampler, args.seed)
        model.train()
        for x, valid, dt, y, _ in batches:
            optimizer.zero_grad(set_to_none=True)
            out = model(x.to(device), valid.to(device), dt.to(device))
            loss = criterion(out, y.to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
        records, val_delta = collect(model, val_data, device, variant == 'cross_attention')
        result = evaluate_pairs(records, variant, 'mos', args.seed, args.updates)
        rows.extend(result)
        print(f'{variant}: {sum(r["both_correct"] for r in result)}/{len(result)} pairs', flush=True)
        if val_delta is not None:
            _, train_delta = collect(model, train_data, device, capture_delta=True)
            torch.manual_seed(args.seed)
            margins, probabilities = fit_delta_probe(train_delta, val_delta)
            probe_records = [(row[0], margin, probability, row[3])
                             for row, margin, probability in zip(records, margins, probabilities)]
            probe_rows = evaluate_pairs(probe_records, variant, 'delta_probe', args.seed, args.updates)
            rows.extend(probe_rows)
            print(f'delta probe: {sum(r["both_correct"] for r in probe_rows)}/{len(probe_rows)} pairs',
                  flush=True)
    with args.output.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--updates', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--height', type=int, default=32)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--train-pairs', type=int, default=64)
    parser.add_argument('--val-pairs', type=int, default=32)
    run(parser.parse_args())
