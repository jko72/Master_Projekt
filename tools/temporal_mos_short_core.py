"""Model, matched minibatches and MOS-only measurements for the short History study."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_history_testbed import CurrentOnlyReference
import train_temporal_mos_e2e as training
from evaluate_mos_benchmark import apply_temporal_ablation
from helper.history_testbed import RangeComparisonHead, SyntheticHistoryPairs
from helper.mos_optimization import LMNetWarmup, make_optimizer
from mos_models import build_mos_model


VARIANTS = ('A', 'B', 'C', 'current_only', 'range_mlp')
MEASUREMENT_STEPS = (0, 1, 10, 25, 50, 100, 200)


class DeltaSpatialMOS(nn.Module):
    """Spatial MOS logits from pre-addition change features at one encoder scale."""

    def __init__(self, backbone, variant):
        super().__init__()
        self.encoder = backbone.encoder
        self.temporal = backbone.temporal
        self.earlier = variant == 'C_high'
        self.scaled = variant == 'C_scaled'
        self.temporal.gamma.requires_grad_(self.scaled)
        self.spatial_head = nn.Sequential(
            nn.Conv2d(self.temporal.channels, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 2, 1),
        )

    def forward(self, x, valid, dt):
        b, t, c, h, w = x.shape
        encoded, skips = self.encoder(x.reshape(b * t, c, h, w))
        features = skips[2] if self.earlier else encoded
        fh, fw = features.shape[-2:]
        features = features.reshape(b, t, -1, fh, fw)
        occupancy = F.adaptive_max_pool2d(valid.reshape(b * t, 1, h, w).float(), (fh, fw))
        occupancy = occupancy.reshape(b, t, 1, fh, fw).bool()
        delta = self.temporal(features[:, -1], features[:, :-1], occupancy[:, -1],
                              occupancy[:, :-1], dt[:, :-1], delta_only=True)
        if self.scaled:
            delta = self.temporal.gamma * delta
        return F.interpolate(self.spatial_head(delta), size=(h, w), mode='bilinear', align_corners=False)


def build_variant(cfg, variant, seed, initial_state=None):
    training.seed_all(seed, True)
    if variant == 'range_mlp':
        return RangeComparisonHead()
    model = build_mos_model(cfg)
    if initial_state is not None:
        model.load_state_dict(initial_state, strict=True)
    if variant == 'current_only':
        return CurrentOnlyReference(model)
    if variant in {'B', 'B_fixed'}:
        # Post-construction fill leaves every shared initialization and RNG draw matched.
        with torch.no_grad():
            model.temporal.gamma.fill_(.1)
        model.temporal.gamma.requires_grad_(variant == 'B')
    if variant.startswith('C'):
        return DeltaSpatialMOS(model, variant)
    return model


def rms(value):
    return None if value is None or value.numel() == 0 else float(value.detach().float().square().mean().sqrt())


def parameter_rms(parameters, values):
    squares = [value.detach().float().square().sum() for value in values if value is not None]
    return float((torch.stack(squares).sum() / sum(p.numel() for p in parameters)).sqrt()) if squares else None


class AttentionTrace:
    """Capture the actual operands and outputs of the attention in the MOS graph."""

    def __init__(self, model):
        self.temporal = getattr(model, 'temporal', None)
        self.fused = self.temporal is not None and not isinstance(model, DeltaSpatialMOS)
        self.scaled = self.fused or (isinstance(model, DeltaSpatialMOS) and model.scaled)
        self.active = None
        self.handles = []
        if self.temporal is not None:
            self.initial_gamma = self.temporal.gamma.detach().clone()
            self.groups = {name: list(getattr(self.temporal, name).parameters())
                           for name in ('change', 'key', 'value')}
            self.groups['gamma'] = [self.temporal.gamma]
            self.handles = [
                self.temporal.register_forward_pre_hook(self.operands),
                self.temporal.change.register_forward_hook(self.save_delta),
                self.temporal.register_forward_hook(self.save_fused),
            ]

    def close(self):
        self.active = None
        for handle in self.handles:
            handle.remove()

    def operands(self, _module, args):
        if self.active is None:
            return
        _, history, current_valid, history_valid, _ = args[:5]
        self.active.update(history=history, history_valid=history_valid, current_valid=current_valid)
        if history.requires_grad:
            history.retain_grad()

    def save_delta(self, _module, _args, output):
        if self.active is not None:
            self.active['delta'] = output
            if output.requires_grad:
                output.retain_grad()

    def save_fused(self, _module, _args, output):
        if self.active is not None and self.fused:
            self.active['fused'] = output
            if output.requires_grad:
                output.retain_grad()

    def __enter__(self):
        self.active = {}
        return self.active

    def __exit__(self, *_exc):
        self.active = None

    def gamma_stats(self, optimizer):
        if self.temporal is None:
            return {}
        gamma = self.temporal.gamma.detach()
        in_optimizer = any(p is self.temporal.gamma for g in optimizer.param_groups for p in g['params'])
        if in_optimizer != self.temporal.gamma.requires_grad:
            raise RuntimeError('Unexpected gamma optimizer membership')
        return dict(gamma_initial=float(self.initial_gamma.abs().mean()),
                    gamma_used=self.scaled, gamma_in_optimizer=in_optimizer,
                    gamma_abs_mean=float(gamma.abs().mean()), gamma_abs_max=float(gamma.abs().max()),
                    gamma_change_from_start_rms=rms(gamma - self.initial_gamma))

    def gradients(self, graph):
        result = {f'{name}_grad_rms': rms(graph[name].grad)
                  for name in ('delta', 'fused', 'history') if name in graph}
        if self.temporal is not None:
            result.update({f'{name}_grad_rms': parameter_rms(params, [p.grad for p in params])
                           for name, params in self.groups.items()})
            if self.fused and graph['fused'].grad is not None and graph['delta'].grad is not None:
                expected = graph['fused'].grad * self.temporal.gamma.detach() * graph['current_valid']
                result['delta_chain_rule_error_rms'] = rms(graph['delta'].grad - expected)
        return result

    def snapshot(self):
        return {name: [p.detach().clone() for p in params] for name, params in self.groups.items()} if self.temporal is not None else {}

    def optimizer_changes(self, before):
        return {f'{name}_step_change_rms': parameter_rms(self.groups[name], [
            p.detach() - old for p, old in zip(self.groups[name], values)])
                for name, values in before.items()}


def materialize_pairs(cfg, n, seed, device):
    dataset = SyntheticHistoryPairs(cfg, n, seed)
    samples = [dataset[i] for i in range(len(dataset))]
    inputs = tuple(torch.stack([sample[i] for sample in samples]).to(device) for i in range(4))
    x, valid, dt, labels = inputs
    mask = torch.stack([sample[-1]['object_mask'] for sample in samples]).to(device)
    if not (torch.equal(x[::2, -1], x[1::2, -1]) and torch.equal(mask[::2], mask[1::2])
            and torch.equal(valid[::2], valid[1::2]) and torch.equal(dt[::2], dt[1::2])
            and bool((labels[::2] == 0).all()) and torch.equal(labels[1::2], mask[1::2].long())
            and bool((x[::2, 0] != x[1::2, 0]).flatten(1).any(1).all())):
        raise ValueError('Controlled pair invariants failed')
    return (*inputs[:3], labels.masked_fill(~mask, -1), mask)


def batches_for_groups(groups, batch_groups, updates, seed):
    """Precompute IDs for each optimizer step, keeping both cases in a batch."""
    rng = np.random.default_rng(seed)
    count = updates * batch_groups
    order = np.concatenate([rng.permutation(groups) for _ in range((count + groups - 1) // groups)])
    return order[:count].reshape(updates, batch_groups).tolist()


def sample_indices(groups):
    return [i for group in groups for i in (2 * group, 2 * group + 1)]


def pair_records(output, mask, scenes, mode):
    work = output.double()
    pixels = mask.sum((1, 2))
    p = (work.softmax(1)[:, 1] * mask).sum((1, 2)) / pixels
    margin = ((work[:, 1] - work[:, 0]) * mask).sum((1, 2)) / pixels
    probabilities, margins = p.tolist(), margin.tolist()
    return [
        dict(scene=scene, mode=mode, static_probability=probabilities[k], moving_probability=probabilities[k + 1],
             static_margin=margins[k], moving_margin=margins[k + 1],
             margin_gap=margins[k + 1] - margins[k], margin_ordered=int(margins[k + 1] > margins[k]),
             both_correct=int(probabilities[k] <= .5 < probabilities[k + 1]))
        for k, scene in zip(range(0, len(margin), 2), scenes)
    ]


def pair_summary(rows):
    n = len(rows)
    return dict(pairs=n, both_correct=sum(r['both_correct'] for r in rows),
                pair_rate=sum(r['both_correct'] for r in rows) / n,
                ordered_rate=sum(r['margin_ordered'] for r in rows) / n,
                median_margin_gap=float(np.median([r['margin_gap'] for r in rows])))


def relative_signal(normal, mask, trace):
    if 'delta' not in normal:
        return {}
    delta = normal['delta']
    feature_mask = F.adaptive_max_pool2d(mask.float().unsqueeze(1), delta.shape[-2:]).bool()
    both_valid = normal['current_valid'][::2] & normal['current_valid'][1::2]
    object_valid = both_valid & feature_mask[::2]
    diff = delta[1::2] - delta[::2]
    scaled = trace.temporal.gamma * diff if trace.scaled else None
    if scaled is not None and trace.fused:
        scaled = scaled * both_valid
    return dict(feature_height=delta.shape[-2], feature_width=delta.shape[-1],
                feature_current_valid_fraction=float(normal['current_valid'].float().mean()),
                feature_history_valid_fraction=float(normal['history_valid'].float().mean()),
                feature_object_cells_mean=float(object_valid.sum((1, 2, 3)).float().mean()),
                feature_object_valid_fraction=float(object_valid.sum() / feature_mask[::2].sum()),
                feature_object_history_support_fraction=float(
                    (object_valid & normal['history_valid'][::2, 0] & normal['history_valid'][1::2, 0]).sum()
                    / object_valid.sum().clamp_min(1)),
                synthetic_azimuth_shift_feature_cells=max(max(16, mask.shape[-1] // 16) * 2, mask.shape[-1] // 12)
                    * delta.shape[-1] / mask.shape[-1],
                pair_delta_rms=rms(diff[both_valid.expand_as(diff)]),
                pair_delta_object_rms=rms(diff[object_valid.expand_as(diff)]),
                pair_scaled_delta_rms=rms(scaled[both_valid.expand_as(diff)]) if scaled is not None else None,
                pair_scaled_delta_object_rms=rms(scaled[object_valid.expand_as(diff)]) if scaled is not None else None)


@torch.no_grad()
def evaluate_synthetic(model, tensors, trace, scene_seed, batch_size, fixed_batch):
    x, valid, dt, _, mask = tensors
    rows = []
    for start in range(0, len(x), batch_size):
        end = min(start + batch_size, len(x))
        scenes = list(range(scene_seed + start // 2, scene_seed + end // 2))
        inputs = (x[start:end], valid[start:end], dt[start:end])
        region = mask[start:end]
        if start == 0:
            with trace as observed:
                out = model(*inputs)
            compare = dict(relative_signal(observed, region, trace))
            repeat = model(*inputs)
            masked = model(*apply_temporal_ablation(inputs, 'mask_history'))
            repeat_rows = pair_records(repeat, region, scenes, 'repeat')
            masked_rows = pair_records(masked, region, scenes, 'mask_history')
            first = pair_records(out, region, scenes, 'full')
            fixed_batch.extend(repeat_rows + masked_rows)
            compare.update(repeat_logit_max_abs=float((out - repeat).abs().max()),
                           true_history_pixel_valid_fraction=float(inputs[1][:, :-1].float().mean()),
                           masked_history_pixel_valid_fraction=0.,
                           mask_logit_margin_rms=rms((out[:, 1] - out[:, 0] - masked[:, 1] + masked[:, 0])[region]),
                           mask_corrected_cases=sum(
                               int((a['static_probability'] <= .5) and (b['static_probability'] > .5))
                               + int((a['moving_probability'] > .5) and (b['moving_probability'] <= .5))
                               for a, b in zip(first, masked_rows)),
                           mask_new_errors_with_true_history=sum(
                               int((a['static_probability'] > .5) and (b['static_probability'] <= .5))
                               + int((a['moving_probability'] <= .5) and (b['moving_probability'] > .5))
                               for a, b in zip(first, masked_rows)),
                           fixed_full_pair_rate=pair_summary(first)['pair_rate'],
                           fixed_mask_pair_rate=pair_summary(masked_rows)['pair_rate'])
        else:
            out = model(*inputs)
        if isinstance(model, CurrentOnlyReference) and not torch.equal(out[::2], out[1::2]):
            raise RuntimeError('Current-only answers differ for identical Current')
        rows.extend(pair_records(out, region, scenes, 'full'))
    return rows, compare


def train_updates(model, cfg, device, indices, get_batch, measure):
    optimizer = make_optimizer((p for p in model.parameters() if p.requires_grad), cfg['mos_train_params'])
    updates = len(indices)
    scheduler = LMNetWarmup(optimizer, updates, min(10, updates) / updates, .99)
    criterion = training.make_criterion(cfg, device)
    selected = set(MEASUREMENT_STEPS) | {updates}
    trace = AttentionTrace(model)
    interval_losses = []
    try:
        measure(0, trace, dict(trace.gamma_stats(optimizer), learning_rate=optimizer.param_groups[0]['lr']))
        model.train()
        for step, ids in enumerate(indices, start=1):
            x, valid, dt, target = get_batch(ids)
            optimizer.zero_grad(set_to_none=True)
            lr = optimizer.param_groups[0]['lr']
            if step in selected:
                with trace as graph:
                    loss = criterion(model(x, valid, dt), target)
                    loss.backward()
                gradients = trace.gradients(graph)
                before = trace.snapshot()
                del graph
            else:
                loss = criterion(model(x, valid, dt), target)
                loss.backward()
            interval_losses.append(loss.detach())
            optimizer.step()
            scheduler.step()
            if step in selected:
                average = float(torch.stack(interval_losses).mean())
                if not np.isfinite(average):
                    raise FloatingPointError(f'Non-finite training loss at step {step}')
                info = dict(training_loss=float(loss.detach()), interval_mean_loss=average, learning_rate=lr,
                            **trace.gamma_stats(optimizer), **gradients, **trace.optimizer_changes(before))
                measure(step, trace, info)
                model.train()
                interval_losses.clear()
    finally:
        trace.close()


def write_rows(path, rows):
    path = Path(path)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
