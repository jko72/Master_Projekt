#!/usr/bin/env python3
"""Run fixed-protocol Val08 evaluations and context ablations of trained MOS runs.

Uses the existing benchmark evaluator, strict checkpoint loading and unchanged
weights. Attention hooks expose already computed diagnostics and return the exact
original fused tensor; they do not change attention or the decoder input.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import torch

import evaluate_mos_benchmark as benchmark


class AttentionSummary:
    def __init__(self, model):
        self.frames = 0
        self.sums = None
        self.gamma = model.temporal.gamma.detach().cpu().double()
        self.handles = [
            model.temporal.register_forward_pre_hook(self.before, with_kwargs=True),
            model.temporal.register_forward_hook(self.after, with_kwargs=True),
        ]

    def before(self, module, args, kwargs):
        args, kwargs = list(args), dict(kwargs)
        if len(args) > 5:
            args[5] = True
        else:
            kwargs['return_diagnostics'] = True
        kwargs['residual_offset_diagnostics'] = True
        return tuple(args), kwargs

    def after(self, module, args, kwargs, output):
        fused, diagnostic = output
        current, valid = args[0], args[2][:, 0]
        context = diagnostic['context_weight_mass']
        mass_sum = context.double().sum(1) + diagnostic['null_weight'].double()
        if not torch.allclose(mass_sum, torch.ones_like(mass_sum), atol=2e-6, rtol=0):
            raise ValueError('Attention context/null masses do not sum to one')
        selected = valid[:, None].expand_as(current)
        values = [valid.sum().double(),
                  diagnostic['null_weight'][valid].double().sum(),
                  (fused-current)[selected].double().square().sum(),
                  current[selected].double().square().sum()]
        values.extend(context[:, i][valid].double().sum() for i in range(context.shape[1]))
        values = torch.stack(values).detach()
        self.sums = values if self.sums is None else self.sums + values
        self.frames += current.shape[0]
        return fused

    def save(self, directory, cfg):
        if self.sums is None:
            raise ValueError('No attention calls observed')
        values = self.sums.cpu().tolist()
        positions, null_sum, delta_sq, query_sq, *context_sums = values
        residual = cfg['mos_model_params']['name'] == 'salsanext_residual_attention'
        if residual:
            from helper.mfmos_residual import offset_group, settings
            offsets = offset_group(settings(cfg)['eval_stride'])[1:]
        else:
            offsets = sorted(cfg['mos_data_params']['previous_offsets'], reverse=True)
        result = dict(frames=self.frames, valid_query_positions=positions,
                      query_kind='offset_1_residual' if residual else 'current_scan',
                      context_kind='current_anchored_residuals' if residual else 'historical_scans',
                      context_offsets_frames=offsets,
                      mean_null_mass=null_sum/max(positions, 1),
                      mean_context_mass=sum(context_sums)/max(positions, 1),
                      per_context_mean_mass=[s/max(positions, 1) for s in context_sums],
                      fusion_update_relative_l2=(delta_sq/max(query_sq, 1e-30))**.5,
                      gamma_mean_abs=float(self.gamma.abs().mean()),
                      gamma_max_abs=float(self.gamma.abs().max()),
                      note='Attention mass is a weight distribution, not causal importance. '
                           'Use mask-context/history and bypass ablations to assess dependence.')
        (directory/'attention_diagnostics.json').write_text(json.dumps(result, indent=2)+'\n')
        for handle in self.handles:
            handle.remove()


def first_row(path):
    return next(csv.DictReader(path.open()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--pixel-reproduction', action='store_true')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    run = json.loads(args.manifest.read_text())['runs'][args.run_id]
    checkpoint = Path(run['checkpoint_container'])
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = payload['config']
    model_name = cfg['mos_model_params']['name']
    if args.pixel_reproduction:
        from copy import deepcopy
        from evaluate_temporal_mos_e2e import evaluate
        from train_temporal_mos_e2e import make_loader, make_criterion
        from mos_models import build_mos_model
        from helper.mfmos_residual import is_residual_model
        eval_cfg = deepcopy(cfg)
        eval_cfg['mos_augmentation'] = {'enabled': False}
        eval_cfg['mos_auxiliary'] = {'enabled': False}
        if is_residual_model(cfg):
            eval_cfg['mos_data_params']['mfmos_residual']['evaluation_only'] = True
        model = build_mos_model(cfg)
        model.load_state_dict(payload['model_state_dict'], strict=True)
        model.to('cuda').eval()
        loader = make_loader(eval_cfg, 'val', args.batch_size, 2, torch.device('cuda'))
        from helper.mos_eval_utils import (empty_counts, add_counts,
                                          compute_counts_from_pred_target, metrics_from_counts)
        softmax_counts = empty_counts()
        flipped_pixels = 0
        original_criterion = make_criterion(cfg, torch.device('cuda'))
        def criterion_with_threshold_check(logits, target):
            nonlocal flipped_pixels
            pred = logits.float().softmax(1)[:, 1] > .5
            add_counts(softmax_counts, compute_counts_from_pred_target(pred, target))
            flipped_pixels += int(((pred != logits.argmax(1)) & (target != -1)).sum())
            return original_criterion(logits, target)
        result = evaluate(model, loader, criterion_with_threshold_check, torch.device('cuda'))
        result.update(softmax_threshold_metrics=metrics_from_counts(softmax_counts),
                      argmax_vs_softmax_flipped_valid_pixels=flipped_pixels)
        result.update(batch_size=args.batch_size, checkpoint=str(checkpoint), epoch=payload['epoch'])
        folder = args.output_root/'pixel_reproduction'
        folder.mkdir(parents=True, exist_ok=True)
        (folder/f'{args.run_id}_batch{args.batch_size}.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result), flush=True)
        return
    if model_name == 'salsanext_temporal_e2e':
        modes = [('normal', []), ('mask_history', ['--temporal-ablation', 'mask_history']),
                 ('bypass_temporal', ['--temporal-ablation', 'bypass_temporal'])]
    elif model_name == 'salsanext_residual_attention':
        modes = [('normal', []), ('mask_context', ['--residual-ablation', 'mask_context']),
                 ('bypass_attention', ['--residual-ablation', 'bypass_attention'])]
    elif model_name == 'salsanext_residual_stack':
        modes = [('normal', [])]
    else:
        raise ValueError(f'Unsupported run model {model_name}')
    del payload
    output_root = args.output_root / ('smoke' if args.max_frames else 'full') / args.run_id
    original_load = benchmark.load_adapter
    results = []
    for mode, extra in modes:
        directory = output_root / mode
        if directory.exists():
            raise FileExistsError(f'Refusing to overwrite {directory}')
        summaries = []
        def instrumented_load(path, device):
            model, loaded_cfg, loaded_payload = original_load(path, device)
            if mode == 'normal' and (
                    model_name == 'salsanext_residual_attention' or
                    (model_name == 'salsanext_temporal_e2e' and
                     getattr(model, 'temporal_fusion', 'cross_attention') == 'cross_attention')):
                summaries.append(AttentionSummary(model))
            return model, loaded_cfg, loaded_payload
        benchmark.load_adapter = instrumented_load
        argv = ['evaluate_mos_benchmark.py', '--checkpoint', str(checkpoint),
                '--dataset-root', '/hpc/SemanticKitti/dataset/sequences', '--sequences', '08',
                '--mode', 'both', '--postprocess', 'knn', '--knn-k', '5', '--knn-search', '5',
                '--knn-sigma', '1.0', '--knn-cutoff', '1.0', '--knn-chunk-size', '32768',
                '--moving-threshold', '0.5', '--device', 'cuda', '--output-dir', str(directory), *extra]
        if args.max_frames:
            argv += ['--max-frames', str(args.max_frames)]
        print(f'RUN={args.run_id} MODE={mode} checkpoint={checkpoint}', flush=True)
        started = time.perf_counter()
        old_argv = sys.argv
        try:
            sys.argv = argv
            benchmark.main()
        finally:
            sys.argv = old_argv
            benchmark.load_adapter = original_load
        for summary in summaries:
            summary.save(directory, cfg)
        point, pixel = first_row(directory/'point_metrics.csv'), first_row(directory/'pixel_metrics.csv')
        expected = args.max_frames or 4071
        if int(point['n_scans']) != expected or int(pixel['n_scans']) != expected:
            raise ValueError(f'Expected {expected} scans in both metrics')
        results.append(dict(mode=mode, seconds=time.perf_counter()-started,
                            point_metrics=point, pixel_metrics=pixel))
        print(json.dumps(results[-1]), flush=True)
        torch.cuda.empty_cache()
    (output_root/'suite_summary.json').write_text(json.dumps(dict(
        training_run=args.run_id, variant=run['variant'], checkpoint=str(checkpoint),
        results=results), indent=2)+'\n')


if __name__ == '__main__':
    main()
