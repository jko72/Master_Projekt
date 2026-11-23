"""Non-invasive training-feature diagnostics; attention mass is not importance."""
from contextlib import contextmanager
import random
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist

from helper.mos_eval_utils import compute_counts_from_pred_target, metrics_from_counts
from helper.mos_lovasz_loss import loss_components

MODES = ('full', 'mask_history', 'mask_current', 'bypass_temporal')
BRANCHES = ('current_bottleneck', 'history_bottleneck', 'current_skip0',
            'current_skip1', 'current_skip2', 'current_skip3', 'history_skip2')


def usage_settings(cfg):
    value = cfg.get('mos_train_params', {}).get('temporal_usage_tracking', {})
    if not isinstance(value, dict) or set(value) - {'enabled', 'every_n_batches'}:
        raise ValueError('Invalid temporal_usage_tracking settings')
    result = dict(enabled=False, every_n_batches=100) | value
    if not isinstance(result['enabled'], bool):
        raise ValueError('temporal_usage_tracking.enabled must be boolean')
    period = result['every_n_batches']
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError('temporal_usage_tracking.every_n_batches must be positive')
    if result['enabled'] and (cfg.get('mos_model_params', {}).get('name') != 'salsanext_temporal_e2e'
            or cfg.get('mos_model_params', {}).get('num_classes', 2) != 2):
        raise ValueError('Training usage tracking requires binary Current/History temporal E2E')
    return result


@contextmanager
def paired_train_state(model):
    """Restore every buffer and CPU/CUDA/Python/NumPy RNG, also on failure.

    The true training backward has already completed. Restoring BatchNorm buffers
    before backward would invalidate tensors saved by that actual forward.
    """
    buffers = [(b, b.detach().clone()) for b in model.buffers()]
    devices = sorted({p.device.index for p in model.parameters() if p.device.type == 'cuda'})
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=devices):
        cpu_state = torch.get_rng_state()
        cuda_states = {i: torch.cuda.get_rng_state(i) for i in devices}
        def reset():
            with torch.no_grad():
                for buffer, saved in buffers:
                    buffer.copy_(saved)
            torch.set_rng_state(cpu_state)
            for i, state in cuda_states.items():
                torch.cuda.set_rng_state(state, i)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        try:
            yield reset
        finally:
            reset()


class TemporalUsageStatistics:
    def __init__(self, settings, device):
        self.period = settings['every_n_batches']
        self.device = device
        names = ['observed_batches', 'observed_samples', 'history_available_samples',
                 'attention_null_sum', 'attention_positions', 'attention_delta_sq', 'current_feature_sq',
                 'probe_batches', 'probe_samples', 'probe_nonfinite_batches', 'probe_weight', 'probe_seconds',
                 'skip2_delta_sq', 'skip2_current_sq']
        for branch in BRANCHES:
            names += [branch+'_'+suffix for suffix in ('grad_sq', 'elements', 'grad_activation_abs', 'nonfinite')]
        for mode in MODES:
            names += [mode+'_'+suffix for suffix in ('ce_sum', 'lovasz_sum', 'tp_moving', 'fp_moving',
                'fn_moving', 'tn_static', 'correct', 'valid_pixels', 'prediction_flips', 'probability_change')]
        self.index = {name: i for i, name in enumerate(names)}
        self.sums = torch.zeros(len(names), dtype=torch.float64, device=device)
        self.handles = []

    def selected(self, batch_index):
        return batch_index % self.period == 0

    def add(self, name, value):
        self.sums[self.index[name]] += value

    def watch(self, bank, scale=1., group_size=1):
        """Hooks see the real optimizer objective, before clipping/optimizer.step.

        Undo AMP loss scaling and accumulation division. With auxiliary heads,
        these gradients include that supervision; the paired probes use MOS only.
        """
        encoded = bank['encoded']
        self.add('observed_batches', 1)
        self.add('observed_samples', encoded.shape[0])
        masks = bank['scaled_valid']
        self.add('history_available_samples', masks[:, :-1].flatten(1).any(1).sum())
        current = encoded[:, -1].detach().float()
        valid = masks[:, -1].expand_as(current)
        delta = bank['fused_pre_gate'].float() - current
        self.add('attention_delta_sq', delta[valid].square().sum(dtype=torch.float64))
        self.add('current_feature_sq', current[valid].square().sum(dtype=torch.float64))
        positions = masks[:, -1, 0]
        if bank.get('attention') is not None:
            self.add('attention_null_sum', bank['attention']['null_weight'][positions].double().sum())
            self.add('attention_positions', positions.sum())
        factor = group_size / scale
        def collect(branch, gradient, activation):
            gradient = gradient.detach().float() * factor
            finite = torch.isfinite(gradient).all()
            safe = torch.where(finite, gradient, 0.)
            self.add(branch+'_nonfinite', (~finite).double())
            self.add(branch+'_grad_sq', safe.square().sum(dtype=torch.float64))
            self.add(branch+'_elements', finite.double()*gradient.numel())
            self.add(branch+'_grad_activation_abs',
                     (safe*activation.detach().float()).abs().sum(dtype=torch.float64))
        def encoded_hook(gradient):
            collect('current_bottleneck', gradient[:, -1], encoded[:, -1])
            collect('history_bottleneck', gradient[:, :-1], encoded[:, :-1])
        self.handles.append(encoded.register_hook(encoded_hook))
        for i, skip in enumerate(bank['current_skips']):
            self.handles.append(skip.register_hook(
                lambda gradient, i=i, skip=skip: collect(f'current_skip{i}', gradient, skip)))
        if bank.get('skip2_valid') is not None:
            raw = bank['temporal_skips'][2]
            mask = bank['skip2_valid'][:, -1].expand_as(raw[:, -1])
            delta = bank['fused_skip2'].float()-raw[:, -1].detach().float()
            self.add('skip2_delta_sq', delta[mask].square().sum(dtype=torch.float64))
            self.add('skip2_current_sq', raw[:, -1].detach().float()[mask].square().sum(dtype=torch.float64))
            self.handles.append(raw.register_hook(
                lambda gradient: collect('history_skip2', gradient[:, :-1], raw[:, :-1])))

    def unwatch(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def probe(self, model, bank, target, criterion, amp=False, amp_dtype=torch.bfloat16):
        if not model.training:
            raise ValueError('Training usage probes must stay in model.train()')
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        try:
            with paired_train_state(model) as reset, torch.no_grad():
                outputs = {}
                for mode in MODES:
                    reset()
                    with torch.autocast(device_type=self.device.type, dtype=amp_dtype,
                                        enabled=amp and self.device.type == 'cuda'):
                        outputs[mode] = model.training_usage_probe(bank, mode)
                if any(not bool(torch.isfinite(output).all()) for output in outputs.values()):
                    self.add('probe_nonfinite_batches', 1)
                    return
                with torch.autocast(device_type=self.device.type, dtype=amp_dtype,
                                    enabled=amp and self.device.type == 'cuda'):
                    components = {mode: loss_components(criterion, output, target) for mode, output in outputs.items()}
                if any(not bool(torch.isfinite(part['loss_total'])) for part in components.values()):
                    self.add('probe_nonfinite_batches', 1)
                    return
                valid = target != -1
                weight = (criterion.weight[target[valid]].sum() if criterion.weight is not None else valid.sum())
                self.add('probe_batches', 1)
                self.add('probe_samples', target.shape[0])
                self.add('probe_weight', weight)
                normal_pred = outputs['full'].argmax(1)
                normal_prob = outputs['full'].float().softmax(1)[:, 1]
                for mode, output in outputs.items():
                    self.add(mode+'_ce_sum', components[mode]['loss_ce']*weight)
                    self.add(mode+'_lovasz_sum', components[mode]['loss_lovasz'])
                    predicted = output.argmax(1)
                    for key, value in compute_counts_from_pred_target(predicted, target).items():
                        self.add(mode+'_'+key, value)
                    self.add(mode+'_prediction_flips', ((predicted != normal_pred) & valid).sum())
                    self.add(mode+'_probability_change',
                             (output.float().softmax(1)[:, 1]-normal_prob).abs()[valid].sum(dtype=torch.float64))
        finally:
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            self.add('probe_seconds', perf_counter()-start)

    def finish(self, model, criterion):
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self.sums)
        values = dict(zip(self.index, self.sums.tolist()))
        result = {key: values[key] for key in ('observed_batches', 'observed_samples',
            'history_available_samples', 'probe_batches', 'probe_samples', 'probe_nonfinite_batches')}
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        result['probe_seconds_per_rank'] = values['probe_seconds']/world
        result['history_available_ratio'] = values['history_available_samples']/max(values['observed_samples'],1)
        result['fusion_update_relative_l2'] = (values['attention_delta_sq']/max(values['current_feature_sq'],1e-30))**.5
        if getattr(model, 'temporal_fusion', 'cross_attention') == 'cross_attention':
            result['attention_null_mass'] = values['attention_null_sum']/max(values['attention_positions'],1)
            result['attention_positions'] = values['attention_positions']
            result['attention_history_mass'] = 1-result['attention_null_mass'] if values['attention_positions'] else 0.
            result['attention_update_relative_l2'] = result['fusion_update_relative_l2']
        result['gamma_mean_abs'] = float(model.temporal.gamma.detach().float().abs().mean())
        if hasattr(model, 'temporal_skip2'):
            result['skip2_gamma_mean_abs'] = float(model.temporal_skip2.gamma.detach().float().abs().mean())
            result['skip2_fusion_update_relative_l2'] = (values['skip2_delta_sq']/max(values['skip2_current_sq'],1e-30))**.5
        for branch in BRANCHES:
            count = max(values[branch+'_elements'],1)
            result[branch+'_grad_rms'] = (values[branch+'_grad_sq']/count)**.5
            result[branch+'_grad_activation_mean_abs'] = values[branch+'_grad_activation_abs']/count
            result[branch+'_nonfinite_grad_calls'] = values[branch+'_nonfinite']
        result['history_to_current_bottleneck_grad_rms_ratio'] = (
            result['history_bottleneck_grad_rms']/max(result['current_bottleneck_grad_rms'],1e-30))
        for mode in MODES:
            result['probe_'+mode+'_loss'] = (values[mode+'_ce_sum']/max(values['probe_weight'],1e-30)
                + getattr(criterion,'lovasz_weight',0.)*values[mode+'_lovasz_sum']/max(values['probe_batches'],1))
            counts = {key: values[mode+'_'+key] for key in
                      ('tp_moving','fp_moving','fn_moving','tn_static','correct','valid_pixels')}
            metrics = metrics_from_counts(counts)
            for key in ('moving_iou','moving_precision','moving_recall'):
                result['probe_'+mode+'_'+key] = metrics[key]
            if mode != 'full':
                result['probe_'+mode+'_loss_delta'] = result['probe_'+mode+'_loss']-result['probe_full_loss']
                result['probe_'+mode+'_moving_iou_drop'] = result['probe_full_moving_iou']-result['probe_'+mode+'_moving_iou']
                result['probe_'+mode+'_prediction_flip_ratio'] = values[mode+'_prediction_flips']/max(counts['valid_pixels'],1)
                result['probe_'+mode+'_moving_probability_change'] = values[mode+'_probability_change']/max(counts['valid_pixels'],1)
        result['probe_valid_pixels'] = values['full_valid_pixels']
        result['probe_moving_target_pixels'] = values['full_tp_moving']+values['full_fn_moving']
        return {'usage_'+key: value for key,value in result.items()}
