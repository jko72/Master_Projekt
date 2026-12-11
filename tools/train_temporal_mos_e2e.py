#!/usr/bin/env python3
"""Independent supervised train/validation entry for temporal SalsaNext MOS."""

from __future__ import annotations

import argparse
import csv
import datetime
import os
import random
import shutil
import subprocess
import sys
import time
import math
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helper.dataloader_helper import make_sequences
from helper.mos_eval_utils import add_counts, compute_counts_from_pred_target, empty_counts, metrics_from_counts, select_sequences
from mos_models import build_mos_model
from temporal_mos_e2e_dataset import TemporalMOSE2EDataset
from helper.mos_input import channel_count, normalization
from helper.mos_augmentation import augmentation_settings
from helper.temporal_e2e_transfer import load_mae_weights
from helper.mos_lovasz_loss import MOSCrossEntropyLovasz, loss_components, loss_settings
from helper.mos_projection import projection_mode, REFERENCE_COMMIT
from helper.mos_auxiliary import (auxiliary_settings, validate_auxiliary_config, attach_auxiliary_criterion,
                                  corrected_task_loss, semantic_model_settings, normalized_semantic_model_params)
from helper.mos_optimization import make_optimizer, make_scheduler, LMNetWarmup
from helper.temporal_offset_sampling import validate_temporal_offset_sampling, TemporalOffsetStatistics
from helper.temporal_usage import usage_settings, TemporalUsageStatistics
from helper.temporal_fusion import temporal_fusion_settings
from helper.mfmos_residual import is_residual_model, validate_config as validate_residual_config
from mos_models.salsanext_residual import SalsaNextResidualStack, SalsaNextResidualAttention
from mos_models.salsanext_temporal_delta import DECODER_MODELS, DELTA_MODELS, STRIDE16_MODELS, validate_delta_config


def distributed():
    return dist.is_available() and dist.is_initialized()


def primary():
    return not distributed() or dist.get_rank() == 0


def setup_device(requested):
    device = torch.device(requested)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if device.type == "cuda":
        print(f"[startup] local_rank={os.environ.get('LOCAL_RANK', '0')} checking CUDA", flush=True)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if world_size > 1:
            local_rank = int(os.environ["LOCAL_RANK"])
            if local_rank >= torch.cuda.device_count():
                raise RuntimeError("torchrun requested more workers than visible CUDA devices")
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cuda", device.index if device.index is not None else 0)
        torch.cuda.set_device(device)
        # Fail before loading the dataset if the container's CUDA build cannot run on this GPU.
        try:
            torch.ones(1, device=device).add_(1)
            torch.cuda.synchronize(device)
        except RuntimeError as exc:
            raise RuntimeError("Container PyTorch/CUDA cannot execute on this GPU. "
                               "For Tesla P100 use a build supporting Pascal (sm_60).") from exc
    if world_size > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        print(f"[startup] rank={os.environ.get('RANK')} initializing {backend}, "
              f"master={os.environ.get('MASTER_ADDR')}:{os.environ.get('MASTER_PORT')}", flush=True)
        timeout = int(os.environ.get('MOS_DISTRIBUTED_TIMEOUT_SECONDS', '120'))
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=timeout))
        print(f"[startup] rank={dist.get_rank()} process group ready", flush=True)
    return device


def wrap_distributed(model, device):
    if not distributed():
        return model
    return DDP(model, device_ids=[device.index] if device.type == "cuda" else None)


def unwrap_model(model):
    return model.module if isinstance(model, DDP) else model


def sync_buffers(model):
    # Validation bypasses DDP to allow unequal, non-padded validation shards.
    # All ranks must start from the same BatchNorm running statistics.
    if distributed():
        for buffer in unwrap_model(model).buffers():
            dist.broadcast(buffer, src=0)


def nonfinite_model_state(model):
    """Return non-finite parameter and buffer names for phase diagnostics."""
    raw_model = unwrap_model(model)
    bad_parameters = [name for name, param in raw_model.named_parameters()
                      if not torch.isfinite(param).all()]
    bad_buffers = [name for name, buffer in raw_model.named_buffers()
                   if not torch.isfinite(buffer).all()]
    return bad_parameters, bad_buffers


def read_config(path):
    path = Path(path)
    if not path.exists():
        path = ROOT / path
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    from helper.mfmos_reference import is_reference, validate_reference
    if is_reference(cfg):
        validate_reference(cfg)
        return path.resolve(), cfg
    from helper.mos_backbone import backbone_settings
    backbone_settings(cfg)
    temporal_fusion_settings(cfg)
    residual_model = is_residual_model(cfg)
    model_name = cfg['mos_model_params']['name']
    if model_name not in ('salsanext_temporal_e2e', *DELTA_MODELS) and not residual_model:
        raise ValueError("This entry requires a temporal E2E or residual-only MOS model")
    if int(cfg["mos_model_params"].get("num_classes", 2)) != 2:
        raise ValueError("Supervised MOS requires num_classes=2; use the MAE entry for reconstruction")
    if cfg["mos_model_params"].get("fusion", "bottleneck_only") != "bottleneck_only":
        raise ValueError("Only bottleneck_only fusion is implemented")
    mode = cfg["mos_data_params"].get("input_mode")
    if residual_model:
        validate_residual_config(cfg)
        from helper.mfmos_residual import settings
        spec = settings(cfg)
        # Store the content fingerprint without an environment-specific absolute path.
        cfg['mos_data_params'].setdefault('mfmos_residual', {})['train_manifest_sha256'] = spec['train_manifest_sha256']
    else:
        if mode not in {"range", "range_xyz", "range_xyz_intensity"} or int(cfg["mos_data_params"].get("ignore_index", -1)) != -1:
            raise ValueError("This path requires range, range_xyz or range_xyz_intensity input and ignore_index=-1")
        expected = channel_count(mode)
        if int(cfg["mos_model_params"].get("in_channels", expected)) != expected:
            raise ValueError(f"mos_model_params.in_channels must be {expected} for {mode}")
        cfg["mos_model_params"]["in_channels"] = expected
    normalization(cfg, mode)
    cfg["mos_augmentation"] = augmentation_settings(cfg.get("mos_augmentation"), mode)
    projection_mode(cfg)
    if str(cfg["mos_train_params"].get("optimizer", "adamw")).lower() not in {'adamw', 'sgd'}:
        raise ValueError("This path supports AdamW and SGD")
    if str(cfg["mos_train_params"].get("scheduler", "cosine")).lower() not in {'cosine', 'lmnet'}:
        raise ValueError("This path supports cosine and lmnet scheduling")
    selection = cfg['mos_train_params'].get('checkpoint_metric', 'moving_iou')
    if selection not in {'moving_iou', 'mean_iou'}:
        raise ValueError('checkpoint_metric must be moving_iou or mean_iou')
    cfg["mos_train_params"]["loss"] = loss_settings(cfg["mos_train_params"].get("loss"))
    if 'mos_auxiliary' in cfg:
        cfg['mos_auxiliary'] = validate_auxiliary_config(cfg)
    semantic_model_settings(cfg)
    validate_temporal_offset_sampling(cfg)
    usage_settings(cfg)
    if model_name in DELTA_MODELS:
        validate_delta_config(cfg)
    if cfg.get('mos_history_validation') and model_name not in DELTA_MODELS:
        raise ValueError('This History validation protocol requires a delta model')
    return path.resolve(), cfg


def validate_resume_model_params(saved_cfg, cfg):
    """Missing and explicit legacy defaults are the same architecture.

    Other model fields retain their existing exact comparison; neither a
    different semantic branch nor the other ablation can be resumed silently.
    """
    semantic_model_settings(saved_cfg)
    semantic_model_settings(cfg)
    before = normalized_semantic_model_params(saved_cfg.get('mos_model_params'))
    after = normalized_semantic_model_params(cfg.get('mos_model_params'))
    before.setdefault('backbone_variant', 'legacy')
    after.setdefault('backbone_variant', 'legacy')
    before.setdefault('temporal_fusion', 'cross_attention')
    after.setdefault('temporal_fusion', 'cross_attention')
    before.setdefault('gamma_init', 1e-3)
    after.setdefault('gamma_init', 1e-3)
    before.setdefault('temporal_skip2', False)
    after.setdefault('temporal_skip2', False)
    if before != after:
        raise ValueError('Resume config mismatch: mos_model_params (including movable_branch/semantic_fusion)')


def seed_all(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not deterministic


def check_splits(data):
    splits = [{str(v).zfill(2) for v in data[f"{name}_sequences"]} for name in ("train", "val", "test")]
    if any(splits[i] & splits[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Train, val and test sequence IDs must be disjoint")


def make_loader(cfg, split, batch_size, workers, device):
    data = cfg["mos_data_params"]
    if is_residual_model(cfg):
        from helper.mfmos_residual import load_sequences
        from mfmos_residual_dataset import MFMOSResidualDataset
        sequences = load_sequences(cfg['dataset_path'], data[f'{split}_sequences'])
        dataset = MFMOSResidualDataset(sequences, cfg, split=split)
    else:
        sequences = select_sequences(make_sequences(cfg["dataset_path"]), data[f"{split}_sequences"], split)
        dataset = TemporalMOSE2EDataset(sequences, cfg, split=split)
        if cfg['mos_model_params']['name'] in DELTA_MODELS and split in ('train', 'val'):
            count = len(dataset)
            offset = data['previous_offsets'][0]
            dataset.samples = [s for s in dataset.samples if dataset._lmnet_history_path(
                dataset.sequence_map[s['seq_id']], s['frame_index']-offset) is not None]
            dataset.summary['used_frames'] = len(dataset)
            if primary():
                print(f'[delta-data] {split} eligible={len(dataset)} without_history={count-len(dataset)}', flush=True)
    if len(dataset) == 0:
        raise ValueError(f"No usable {split} samples after previous_offsets filtering")
    seed = int(cfg["mos_train_params"]["seed"])
    sampler = None
    if distributed():
        if split == "train":
            # Equal numbers of training batches on all ranks; reshuffled each epoch.
            sampler = DistributedSampler(dataset, shuffle=True, seed=seed)
        else:
            # Each validation sample is evaluated exactly once, without padding duplicates.
            dataset = Subset(dataset, range(dist.get_rank(), len(dataset), dist.get_world_size()))
    generator = torch.Generator().manual_seed(seed + (dist.get_rank() if distributed() else 0))
    return DataLoader(dataset, batch_size=batch_size, shuffle=split == "train" and sampler is None,
                      sampler=sampler, num_workers=workers,
                      pin_memory=device.type == "cuda", generator=generator,
                      collate_fn=collate_mos)


def collate_mos(batch):
    from torch.utils.data import default_collate
    if batch[0][3] is None:
        values = default_collate([item[:3] for item in batch])
        return (*values, *([None] * (len(batch[0]) - 4)), default_collate([item[-1] for item in batch]))
    return default_collate(batch)


def make_criterion(cfg, device):
    train = cfg["mos_train_params"]
    weights = torch.tensor([train["static_class_weight"], train["moving_class_weight"]],
                           dtype=torch.float32, device=device)
    settings = loss_settings(train.get("loss"))
    if settings["type"] == "ce_lovasz":
        criterion = MOSCrossEntropyLovasz(weights, settings["lovasz_weight"],
                                         settings["lovasz_classes"], settings["lovasz_per_image"])
    else:
        criterion = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=-1)
    return attach_auxiliary_criterion(criterion, cfg, device)


def amp_settings(cfg, device):
    params = cfg["mos_train_params"]
    enabled = bool(params.get("amp", True)) and device.type == "cuda"
    name = str(params.get("amp_dtype", "bfloat16")).lower()
    if name not in {"bfloat16", "float16"}:
        raise ValueError("mos_train_params.amp_dtype must be bfloat16 or float16")
    if enabled and name == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA device does not support bfloat16; set amp_dtype: float16 or amp: false")
    return enabled, (torch.bfloat16 if name == "bfloat16" else torch.float16)


def run_phase(model, loader, criterion, device, optimizer=None, scaler=None,
              accumulation=1, amp=False, amp_dtype=torch.bfloat16, clip=5.0, max_batches=None,
              diagnose_validation=False, update_scheduler=None, sample_log=None, temporal_usage=None,
              on_update=None, before_step=None):
    phase_start = time.perf_counter()
    training = optimizer is not None
    offset_stats = TemporalOffsetStatistics(loader.dataset) if training else None
    if diagnose_validation and not training:
        print(f"[val-diagnostic] rank={dist.get_rank() if distributed() else 0} "
              "entering model.eval", flush=True)
    model.train(training)
    usage_stats = (TemporalUsageStatistics(temporal_usage, device)
                   if training and temporal_usage and temporal_usage['enabled'] else None)
    if usage_stats is not None and not hasattr(unwrap_model(model), 'training_usage_probe'):
        raise ValueError('Training usage tracking requires the Current/History temporal model')
    if not training:
        if diagnose_validation:
            print(f"[val-diagnostic] rank={dist.get_rank() if distributed() else 0} "
                  "synchronizing buffers", flush=True)
        sync_buffers(model)
        if diagnose_validation:
            bad_parameters, bad_buffers = nonfinite_model_state(model)
            print(f"[val-diagnostic] rank={dist.get_rank() if distributed() else 0} "
                  f"buffers synchronized; nonfinite_parameters={bad_parameters[:10]} "
                  f"nonfinite_buffers={bad_buffers[:10]}", flush=True)
            if bad_parameters or bad_buffers:
                raise FloatingPointError("Non-finite model state before validation")
    forward_model = model if training else unwrap_model(model)
    counts = empty_counts()
    residual_input_counts = torch.zeros(3, dtype=torch.int64, device=device)
    residual_inputs = isinstance(unwrap_model(model), (SalsaNextResidualStack, SalsaNextResidualAttention))
    aux_criterion = getattr(criterion, 'movable_criterion', None)
    mfmos_movable = getattr(aux_criterion, 'author_rank_local_reduction', False)
    residual_criterion = getattr(criterion, 'residual_criterion', None)
    residual_stats = None
    if residual_criterion is not None:
        from helper.mos_residual_auxiliary import ResidualStatistics
        residual_stats = ResidualStatistics(criterion.residual_settings, device)
    pending = []
    aux_counts = empty_counts()
    if mfmos_movable:
        aux_counts['ignored_predictions_on_labeled_pixels'] = 0
    aux_ce_sum = aux_weight_sum = aux_lovasz_sum = 0.0
    total_loss = 0.0
    total_loss_weight = 0.0
    total_lovasz = 0.0
    loss_batches = 0
    samples = 0
    total_seconds = 0.0
    first_lr = optimizer.param_groups[0]['lr'] if training else None
    last_lr, successful_updates = first_lr, 0
    limit = min(len(loader), max_batches) if max_batches else len(loader)
    if training:
        optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    iterator = iter(loader)
    for index in range(limit):
        did_update = False
        if diagnose_validation and not training and index == 0:
            print(f"[val-diagnostic] rank={dist.get_rank() if distributed() else 0} "
                  "fetching first validation batch", flush=True)
        if residual_criterion is not None and training:
            if index % accumulation == 0:
                group_size = min(accumulation, limit-index)
                # Prefetch targets only; graphs are built and freed one microbatch at a time.
                pending = [next(iterator) for _ in range(group_size)]
                group_count = torch.tensor(sum(int(b[4]['valid_mask'].sum()) for b in pending),
                                           dtype=torch.int64, device=device)
                if distributed():
                    dist.all_reduce(group_count)
            batch = pending[index % accumulation]
        else:
            batch = next(iterator)
        if residual_criterion is not None:
            x, valid, dt, y, residual, _meta = batch
            residual_target = residual['target'].to(device, non_blocking=True)
            residual_valid = residual['valid_mask'].to(device, non_blocking=True)
        elif aux_criterion is not None:
            x, valid, dt, y, y_movable, _meta = batch
            y_movable = y_movable.to(device, non_blocking=True)
        else:
            x, valid, dt, y, _meta = batch
        if residual_inputs:
            stride = _meta['residual_stride'].to(device)
            residual_input_counts += torch.stack([(stride == k).sum() for k in (1, 2, 3)])
        if offset_stats is not None and offset_stats.enabled:
            offset_stats.update(_meta)
            if primary() and index == 0:
                print(f"[temporal-offset-sampling] x={tuple(x.shape)} valid={tuple(valid.shape)} "
                      f"dt={dt.tolist()} offsets={_meta['sampled_previous_offset'].tolist()} "
                      f"mos_targets={tuple(y.shape)} movable_targets={tuple(y_movable.shape) if aux_criterion is not None else None}",
                      flush=True)
        if sample_log is not None:
            for j, (seq_id, stem) in enumerate(zip(_meta['seq_id'], _meta['frame_stem'])):
                sample_log.write(json.dumps(dict(sequence=seq_id, frame=stem,
                    phase='train' if training else 'val',
                    lr_before_batch=optimizer.param_groups[0]['lr'] if training else None,
                    **({'sampled_previous_offset': int(_meta['sampled_previous_offset'][j])}
                       if 'sampled_previous_offset' in _meta else {}),
                    **({'residual_stride': int(_meta['residual_stride'][j]),
                        'residual_offsets': _meta['residual_offsets'][j].tolist()}
                       if 'residual_stride' in _meta else {}),
                    history_available=[bool(v[j]) for v in _meta.get('history_available', [])])) + '\n')
        if diagnose_validation and not training and index == 0:
            sample_ids = list(zip(_meta["seq_id"], _meta["frame_stem"]))
            print(f"[val-diagnostic] rank={dist.get_rank() if distributed() else 0} "
                  f"first validation batch loaded: samples={sample_ids}", flush=True)
        x = x.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        dt = dt.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if not (y != -1).any():
            raise ValueError("Batch contains no supervised current pixels")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        sync_step = (index + 1) % accumulation == 0 or index + 1 == limit
        sync_context = model.no_sync() if training and isinstance(model, DDP) and not sync_step else nullcontext()
        usage_bank = None
        track_usage = usage_stats is not None and usage_stats.selected(index)
        with torch.set_grad_enabled(training), sync_context:
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp and device.type == "cuda"):
                forward_kwargs = {'return_training_usage': True} if track_usage else {}
                predicted = forward_model(x, valid, dt,
                    **({'return_aux': True} if residual_criterion is not None or aux_criterion is not None else {}),
                    **forward_kwargs)
                if track_usage:
                    predicted, usage_bank = predicted
                if residual_criterion is not None:
                    logits, residual_output = predicted
                    residual_components = residual_criterion.components(residual_output, residual_target, residual_valid)
                elif aux_criterion is not None:
                    logits, movable_logits = predicted
                    aux_components = loss_components(aux_criterion, movable_logits, y_movable)
                else:
                    logits = predicted
                components = loss_components(criterion, logits, y)
                loss_ce, loss_lovasz = components["loss_ce"], components["loss_lovasz"]
                loss = components["loss_total"]
                if residual_criterion is not None:
                    loss = loss + criterion.auxiliary_loss_weight * residual_components["loss_total"]
                if aux_criterion is not None:
                    loss = loss + criterion.auxiliary_loss_weight * aux_components["loss_total"]
            if diagnose_validation and not training and index == 0:
                print(f"[val-diagnostic] rank={dist.get_rank() if distributed() else 0} "
                      f"first validation forward complete: logits_finite={bool(torch.isfinite(logits).all())} "
                    f"loss_finite={bool(torch.isfinite(loss))}", flush=True)
            if not torch.isfinite(loss):
                bad_parameters = [name for name, param in model.named_parameters()
                                  if not torch.isfinite(param).all()]
                sample_ids = list(zip(_meta["seq_id"], _meta["frame_stem"]))
                raise FloatingPointError(
                    f"Non-finite loss in batch {index}: samples={sample_ids}, "
                    f"amp={amp}, amp_dtype={amp_dtype}, "
                    f"input_finite={bool(torch.isfinite(x).all())}, "
                    f"logits_finite={bool(torch.isfinite(logits).all())}, "
                    f"nonfinite_parameters={bad_parameters[:10]}"
                )
            if training:
                backward_loss = corrected_task_loss(criterion, components, y)
                if aux_criterion is not None:
                    backward_loss = backward_loss + criterion.auxiliary_loss_weight * corrected_task_loss(
                        aux_criterion, aux_components, y_movable)
                group_size = min(accumulation, limit - (index // accumulation) * accumulation)
                backward_loss = backward_loss / group_size
                if residual_criterion is not None:
                    world_size = dist.get_world_size() if distributed() else 1
                    backward_loss = backward_loss + criterion.auxiliary_loss_weight * (
                        residual_components['loss_sum'] * world_size / group_count.clamp_min(1))
                if track_usage:
                    usage_stats.watch(usage_bank, scale=scaler.get_scale(), group_size=group_size)
                try:
                    scaler.scale(backward_loss).backward()
                finally:
                    if track_usage:
                        usage_stats.unwatch()
                # Restore BN buffers only AFTER the real backward has consumed them.
                if track_usage:
                    usage_stats.probe(unwrap_model(model), usage_bank, y, criterion, amp, amp_dtype)
                    usage_bank = None
                if sync_step:
                    scaler.unscale_(optimizer)
                    if before_step is not None:
                        before_step(model, loss)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), clip if clip > 0 else float("inf"),
                        error_if_nonfinite=not scaler.is_enabled(),
                    )
                    old_scale = scaler.get_scale()
                    used_lr = optimizer.param_groups[0]['lr']
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        last_lr, successful_updates = used_lr, successful_updates + 1
                        did_update = True
                    if update_scheduler is not None and scaler.get_scale() >= old_scale:
                        update_scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        total_seconds += time.perf_counter() - start
        if did_update and on_update is not None:
            on_update(successful_updates, used_lr, optimizer.param_groups[0]['lr'])
        n = x.shape[0]
        weight = float(criterion.weight[y[y != -1]].sum()) if criterion.weight is not None else int((y != -1).sum())
        total_loss += float(loss_ce.detach()) * weight
        total_loss_weight += weight
        total_lovasz += float(loss_lovasz.detach())
        if aux_criterion is not None:
            aux_weight = float(aux_criterion.weight[y_movable[y_movable != aux_criterion.ignore_index]].sum())
            aux_ce_sum += float(aux_components['loss_ce'].detach()) * aux_weight
            aux_weight_sum += aux_weight
            aux_lovasz_sum += float(aux_components['loss_lovasz'].detach())
            if mfmos_movable:
                from helper.mfmos_movable import movable_counts
                part = movable_counts(movable_logits.detach().argmax(1), y_movable)
                for key in aux_counts:
                    aux_counts[key] += part[key]
            else:
                add_counts(aux_counts, compute_counts_from_pred_target(movable_logits.detach().argmax(1), y_movable))
        if residual_stats is not None:
            residual_stats.update(residual_output, residual_target, residual_valid,
                                  residual_components, residual.get('stats'))
        loss_batches += 1
        samples += n
        add_counts(counts, compute_counts_from_pred_target(logits.detach().argmax(1), y))
        if primary() and (index == 0 or (index + 1) % 20 == 0 or index + 1 == limit):
            running_ce = total_loss / total_loss_weight
            running_lovasz = total_lovasz / loss_batches
            running_total = running_ce + getattr(criterion, "lovasz_weight", 0.0) * running_lovasz
            print(f"{'train' if training else 'val'} {index + 1}/{limit} "
                  f"loss={running_total:.5f} ce={running_ce:.5f} lovasz={running_lovasz:.5f}", flush=True)
            if aux_criterion is not None:
                running_aux_ce = aux_ce_sum / aux_weight_sum if aux_weight_sum else 0.0
                running_aux = running_aux_ce + aux_criterion.lovasz_weight * aux_lovasz_sum / loss_batches
                print(f"  movable_loss={running_aux:.5f} "
                      f"multitask_loss={running_total + criterion.auxiliary_loss_weight * running_aux:.5f}", flush=True)
            if residual_stats is not None:
                running_count = float(residual_stats.sums[1])
                running_aux = float(residual_stats.sums[0]) / max(running_count, 1)
                print(f"  residual_loss={running_aux:.5f} valid_pixels={int(running_count)} "
                      f"multitask_loss={running_total + criterion.auxiliary_loss_weight * running_aux:.5f}", flush=True)
    peak_vram = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    if distributed():
        keys = list(counts)
        totals = torch.tensor([total_loss, total_loss_weight, samples, total_lovasz, loss_batches, *[counts[k] for k in keys]],
                              dtype=torch.float64, device=device)
        dist.all_reduce(totals)
        total_loss, total_loss_weight, samples = totals[:3].tolist()
        total_lovasz, loss_batches = totals[3:5].tolist()
        counts = {key: int(value) for key, value in zip(keys, totals[5:].tolist())}
        maxima = torch.tensor([total_seconds, peak_vram], dtype=torch.float64, device=device)
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
        total_seconds, peak_vram = maxima.tolist()
        samples = int(samples)
    if aux_criterion is not None and distributed():
        keys = list(aux_counts)
        totals = torch.tensor([aux_ce_sum, aux_weight_sum, aux_lovasz_sum, *[aux_counts[k] for k in keys]],
                              dtype=torch.float64, device=device)
        dist.all_reduce(totals)
        aux_ce_sum, aux_weight_sum, aux_lovasz_sum = totals[:3].tolist()
        aux_counts = {k: int(v) for k, v in zip(keys, totals[3:].tolist())}
    if samples == 0:
        raise ValueError("DataLoader produced no batches")
    mean_ce = total_loss / total_loss_weight
    mean_lovasz = total_lovasz / loss_batches
    mean_total = mean_ce + getattr(criterion, "lovasz_weight", 0.0) * mean_lovasz
    result = {"loss": mean_total, "loss_ce": mean_ce, "loss_lovasz": mean_lovasz,
              "loss_total": mean_total, **metrics_from_counts(counts),
              "samples": samples,
              ("step_seconds_per_sample" if training else "inference_seconds_per_sample"): total_seconds / samples,
              "peak_vram_bytes": int(peak_vram)}
    if aux_criterion is not None:
        aux_ce = aux_ce_sum / aux_weight_sum if aux_weight_sum else 0.0
        aux_lovasz = aux_lovasz_sum / loss_batches
        aux_total = aux_ce + aux_criterion.lovasz_weight * aux_lovasz
        metrics = metrics_from_counts(aux_counts)
        result.update(movable_loss_ce=aux_ce, movable_loss_lovasz=aux_lovasz,
                      movable_loss_total=aux_total, movable_valid_pixels=aux_counts['valid_pixels'],
                      movable_iou=metrics['moving_iou'], movable_f1=metrics['moving_f1'],
                      movable_precision=metrics['moving_precision'], movable_recall=metrics['moving_recall'],
                      multitask_loss_total=mean_total + criterion.auxiliary_loss_weight * aux_total,
                      movable_non_movable_class_weight=float(aux_criterion.weight[getattr(aux_criterion, 'non_movable_index', 0)]),
                      movable_class_weight=float(aux_criterion.weight[getattr(aux_criterion, 'movable_index', 1)]),
                      mos_static_class_weight=float(criterion.weight[0]),
                      mos_moving_class_weight=float(criterion.weight[1]),
                      parameter_count=sum(p.numel() for p in model.parameters()))
        if mfmos_movable:
            result.update(movable_ignored_predictions_on_labeled_pixels=aux_counts['ignored_predictions_on_labeled_pixels'],
                          movable_labeled_pixels=aux_counts['valid_pixels'] + aux_counts['ignored_predictions_on_labeled_pixels'],
                          movable_loss_rank_local=True, movable_num_classes=3)
    if residual_stats is not None:
        result.update(residual_stats.finish(mean_total, criterion.auxiliary_loss_weight),
                      parameter_count=sum(p.numel() for p in model.parameters()))
        elapsed = torch.tensor(time.perf_counter()-phase_start, dtype=torch.float64, device=device)
        if distributed():
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        result['phase_seconds'] = float(elapsed)
    if update_scheduler is not None:
        result.update(lr_first_update=first_lr, lr_last_update=last_lr, optimizer_updates=successful_updates)
    elif on_update is not None:
        result['optimizer_updates'] = successful_updates
    if offset_stats is not None and offset_stats.enabled:
        result.update(offset_stats.finish(device))
        if primary():
            print(f"[temporal-offset-sampling] {json.dumps({k: result[k] for k in result if k.startswith('offset_') or k == 'missing_history_count'})}", flush=True)
    if residual_inputs:
        if distributed():
            dist.all_reduce(residual_input_counts)
        total = max(int(residual_input_counts.sum()), 1)
        for k, count in enumerate(residual_input_counts.tolist(), 1):
            result[f'residual_stride_{k}_count'] = count
            result[f'residual_stride_{k}_ratio'] = count/total
    if usage_stats is not None:
        result.update(usage_stats.finish(unwrap_model(model), criterion))
        if primary():
            print('[training-usage] ' + json.dumps({key: result['usage_'+key] for key in (
                'probe_batches', 'probe_mask_history_loss_delta', 'probe_mask_current_loss_delta',
                'probe_mask_history_moving_iou_drop', 'probe_mask_current_moving_iou_drop',
                'history_to_current_bottleneck_grad_rms_ratio', 'probe_seconds_per_rank')}), flush=True)
    if hasattr(unwrap_model(model), 'temporal_fusion'):
        raw_model = unwrap_model(model)
        result.update(parameter_count=sum(p.numel() for p in raw_model.parameters()),
                      temporal_parameter_count=sum(p.numel() for p in raw_model.temporal.parameters()))
    return result


def gradient_health(model):
    """Inspect unscaled gradients before clipping can turn inf gradients into NaNs."""
    missing, nonfinite = [], []
    active = set()
    for name, parameter in unwrap_model(model).named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            missing.append(name)
        elif not torch.isfinite(parameter.grad).all():
            nonfinite.append(name)
        elif (parameter.grad != 0).any():
            active.add(name.split(".")[0])
    required = {"encoder", "decoder"}
    if hasattr(unwrap_model(model), 'temporal'):
        required.add('temporal')
    if getattr(unwrap_model(model), 'movable_mode', 'none') == 'mfmos':
        required.update(('mfmos_movable', 'mfmos_guidance'))
    inactive = sorted(required - active)
    return {"missing": missing, "nonfinite": nonfinite, "inactive_modules": inactive}


def dry_run_step(model, x, valid, dt, y, criterion, optimizer, scaler, device,
                 amp_enabled, amp_dtype, max_attempts=16, clip=5.):
    for attempt in range(1, max_attempts + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            if hasattr(criterion, 'residual_criterion'):
                logits, residual_output = model(x, valid, dt, return_aux=True)
                residual_target = torch.zeros_like(y, dtype=torch.float32)
                loss = criterion(logits, y) + criterion.auxiliary_loss_weight * criterion.residual_criterion(
                    residual_output, residual_target, y != -1)
            elif hasattr(criterion, 'movable_criterion'):
                logits, movable_logits = model(x, valid, dt, return_aux=True)
                # Synthetic targets exercise the same two-head path; real data has distinct labels.
                movable_target = y + 1 if getattr(criterion.movable_criterion, 'author_rank_local_reduction', False) else y
                loss = criterion(logits, y) + criterion.auxiliary_loss_weight * criterion.movable_criterion(movable_logits, movable_target)
            else:
                logits = model(x, valid, dt)
                loss = criterion(logits, y)
        if logits.shape != y.shape[:1] + (2,) + y.shape[1:] or not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise AssertionError("Synthetic forward produced an invalid shape or non-finite logits/loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        health = gradient_health(model)
        if health["missing"]:
            raise AssertionError(f"Synthetic backward has missing gradients: {health['missing'][:8]}")
        overflow = torch.tensor(int(bool(health["nonfinite"])), device=device)
        if distributed():
            dist.all_reduce(overflow, op=dist.ReduceOp.MAX)
        if overflow.item():
            if not scaler.is_enabled():
                raise AssertionError(f"Non-finite gradients without FP16 scaling: {health['nonfinite'][:8]}")
            # unscale_ recorded inf/NaN: step skips the update; update lowers the scale.
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if primary():
                print(f"[dry-run] FP16 overflow attempt={attempt}/{max_attempts}; "
                      f"scale={old_scale:g}->{scaler.get_scale():g}; "
                      f"parameters={health['nonfinite'][:4]}; retrying", flush=True)
            continue
        if health["inactive_modules"]:
            raise AssertionError(f"No nonzero gradients in modules: {health['inactive_modules']}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip > 0 else float('inf'), error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise AssertionError("Synthetic optimizer update produced non-finite parameters")
        return logits, loss, attempt
    raise AssertionError(f"FP16 gradients remained non-finite after {max_attempts} attempts; "
                         f"last_scale={scaler.get_scale():g}; parameters={health['nonfinite'][:8]}. "
                         "Check the model numerics or compare with amp: false.")


def synthetic_dry_run(cfg, device):
    if primary():
        print("[dry-run] building temporal model", flush=True)
    model = wrap_distributed(build_mos_model(cfg).to(device), device)
    height, width = ((int(cfg['model_params']['grid_height']), int(cfg['model_params']['grid_width']))
                     if projection_mode(cfg) == 'lmnet' else (32, 64))
    if is_residual_model(cfg):
        from helper.mfmos_residual import offset_group
        t = 8
        x = torch.rand(1, 8, height, width, device=device)
        valid = torch.ones_like(x, dtype=torch.bool)
        valid[:, :, :4] = False
        dt = torch.tensor([offset_group(3)], dtype=torch.float32, device=device)
    else:
        t = len(cfg["mos_data_params"]["previous_offsets"]) + 1
        x = torch.randn(1, t, int(cfg["mos_model_params"]["in_channels"]), height, width, device=device)
        valid = torch.ones(1, t, height, width, dtype=torch.bool, device=device)
        valid[:, 0, :4] = False
        offsets = sorted(cfg["mos_data_params"]["previous_offsets"], reverse=True)
        dt = torch.tensor([[-float(v) / cfg["mos_data_params"].get("scan_rate_hz", 10.0)
                            for v in offsets] + [0.0]], device=device)
    y = torch.randint(0, 2, (1, height, width), device=device)
    y[:, :4] = -1
    criterion = make_criterion(cfg, device)
    optimizer = make_optimizer(model.parameters(), cfg['mos_train_params'])
    amp_enabled, amp_dtype = amp_settings(cfg, device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    model.train()
    if primary():
        print(f"[dry-run] forward/backward: T={t}, input={tuple(x.shape)}, "
              f"amp={amp_enabled}, dtype={amp_dtype}", flush=True)
    logits, loss, attempts = dry_run_step(model, x, valid, dt, y, criterion, optimizer, scaler,
                                         device, amp_enabled, amp_dtype,
                                         clip=float(cfg['mos_train_params'].get('clip_grad_norm', 5)))
    if primary():
        print(f"Dry run passed: T={t}, logits={tuple(logits.shape)}, loss={loss.item():.5f}, "
              f"attempts={attempts}, scale={scaler.get_scale():g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg_path", default="src/configs/mos_semanticKitti_temporal_e2e.yaml")
    parser.add_argument("--pretrained_path", help="Full Temporal E2E MAE checkpoint; replaces only the output head")
    parser.add_argument('--resume', help='Resume model, optimizer, scheduler and RNG state at an epoch boundary')
    parser.add_argument("--log_root", help="Override mos_log_params.log_root for this run")
    parser.add_argument('--dataset-root', help='Override dataset_path, e.g. for local cache smoke tests')
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int, help="Batch size per GPU/process")
    parser.add_argument("--num_workers", type=int, help="DataLoader workers per GPU/process")
    parser.add_argument("--max_batches", type=int, help="Limit train and val batches for a smoke run")
    parser.add_argument("--dry-run", action="store_true", help="One synthetic forward/backward, no dataset or logs")
    parser.add_argument('--diagnose-delta-training', action='store_true',
                        help='Verify real direct-delta gradients and the first actual optimizer update')
    parser.add_argument("--diagnose-validation", action="store_true",
                        help="Log the transition to validation and the first validation forward pass")
    args = parser.parse_args()
    print(f"[startup] torch={torch.__version__} rank={os.environ.get('RANK', '0')} "
          f"world_size={os.environ.get('WORLD_SIZE', '1')} device={args.device}", flush=True)
    device = setup_device(args.device)
    try:
        train(args, device)
    finally:
        if distributed():
            dist.destroy_process_group()


def train(args, device):
    cfg_path, cfg = read_config(args.cfg_path)
    from helper.mfmos_reference import is_reference
    if is_reference(cfg):
        from helper.mfmos_reference_training import train_reference
        return train_reference(args, cfg_path, cfg, device)
    if getattr(args, 'dataset_root', None):
        cfg['dataset_path'] = args.dataset_root
    if args.log_root is not None:
        cfg["mos_log_params"]["log_root"] = args.log_root
    if getattr(args, "pretrained_path", None) is not None:
        cfg["mos_train_params"]["pretrained_path"] = args.pretrained_path
    model_name = cfg['mos_model_params']['name']
    delta_model = model_name in DELTA_MODELS
    decoder_model = model_name in DECODER_MODELS
    deep_delta = model_name in STRIDE16_MODELS
    named_delta = decoder_model or deep_delta
    checkpoint_prefix = f'{model_name}_' if deep_delta else ''
    if deep_delta:
        cfg['mos_log_params']['run_name'] = model_name
    from helper.mos_backbone import backbone_settings, backbone_metadata
    backbone_variant = backbone_settings(cfg)
    check_splits(cfg["mos_data_params"])
    train_cfg = cfg["mos_train_params"]
    rank = dist.get_rank() if distributed() else 0
    world_size = dist.get_world_size() if distributed() else 1
    seed_all(int(train_cfg["seed"]) + rank, bool(train_cfg.get("deterministic", False)))
    if args.dry_run:
        synthetic_dry_run(cfg, device)
        return
    epochs = args.epochs if args.epochs is not None else int(train_cfg["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(train_cfg["batch_size"])
    workers = args.num_workers if args.num_workers is not None else int(train_cfg["num_workers"])
    accumulation = int(train_cfg.get("gradient_accumulation", 1))
    if min(epochs, batch_size, accumulation) <= 0:
        raise ValueError("epochs, batch_size and gradient_accumulation must be positive")
    if workers < 0:
        raise ValueError("num_workers must be nonnegative")
    train_cfg.update(epochs=epochs, batch_size=batch_size, num_workers=workers)
    cfg["run_metadata"] = {"world_size": world_size, "batch_size_per_gpu": batch_size,
                           "effective_global_batch_size": batch_size * world_size * accumulation,
                           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "cli_args": vars(args)}
    cfg['run_metadata']['model_options'] = semantic_model_settings(cfg)
    temporal_usage = usage_settings(cfg)
    if temporal_usage['enabled']:
        cfg['run_metadata']['temporal_usage_tracking'] = dict(**temporal_usage,
            intervention='train_mode_detached_encoder_features',
            gradient_objective='mos_plus_auxiliary' if cfg.get('mos_auxiliary', {}).get('enabled', False) else 'mos',
            current_mask_includes_decoder_skips=True, metric='sampled_training_pixel_iou',
            preserve_rng_and_buffers=True)
    if backbone_variant != 'legacy':
        cfg['run_metadata']['backbone'] = backbone_metadata(cfg)
        cfg['run_metadata']['geometric_augmentation_assumption'] = (
            'Paper runs assumed to omit the commented residual flip; not established by released ablation logs')
    if projection_mode(cfg) == 'lmnet':
        cfg['run_metadata'].update(reference_commit=REFERENCE_COMMIT,
            comparison_deviations=[name for name, differs in
                [('epochs_100_instead_of_150', epochs != 150), ('batch_size', batch_size != 1),
                 ('world_size', world_size != 1), ('gradient_accumulation', accumulation != 1),
                 ('amp', bool(train_cfg.get('amp', False)))] if differs])
    if is_residual_model(cfg):
        from helper.mfmos_residual import settings, REFERENCE_COMMIT as MFMOS_REFERENCE
        spec = settings(cfg)
        cfg['run_metadata'].update(reference_commit=MFMOS_REFERENCE,
            residual_protocol=dict(train_manifest_sha256=spec['train_manifest_sha256'],
                train_stride_probabilities=[.5, .25, .25], eval_stride=spec['eval_stride'],
                cache_folder_template=spec['cache_folder_template'], cache_root=spec.get('cache_root')),
            comparison_deviations=['residual_only_custom_backbone', 'geometric_augmentation_disabled',
                                   '100_epochs_baseline_protocol', 'configured_microbatch_and_accumulation'])
        if backbone_variant == 'mfmos_motion':
            cfg['run_metadata']['comparison_deviations'][0] = 'mfmos_motion_blocks_binary_head'
    amp_enabled, amp_dtype = amp_settings(cfg, device)
    if device.type == "cuda":
        print(f"rank={rank} device={device} gpu={torch.cuda.get_device_name(device)}", flush=True)
    if primary():
        print(f"world_size={world_size} batch_size_per_gpu={batch_size} "
              f"effective_global_batch_size={batch_size * world_size * accumulation} "
              f"amp={amp_enabled} amp_dtype={amp_dtype}", flush=True)
        print(f"model_options={cfg['run_metadata']['model_options']} "
              f"auxiliary={auxiliary_settings(cfg.get('mos_auxiliary'))['task'] if cfg.get('mos_auxiliary', {}).get('enabled', False) else 'disabled'}",
              flush=True)
    train_loader = make_loader(cfg, "train", batch_size, workers, device)
    val_loader = make_loader(cfg, "val", batch_size, workers, device)
    model = build_mos_model(cfg)
    if getattr(model, 'movable_mode', 'none') == 'mfmos':
        cfg['run_metadata']['mfmos_movable'] = dict(
            implementation='author_current_range_encoder_decoder', guidance='five_current_encoder_MGA_stages',
            mos_classes=2, movable_classes=3, movable_ignore_index=0, loss_coefficient=1.,
            batchnorm='local_per_gpu', movable_ddp_loss_reduction='rank_local',
            movable_decoder_at_inference=True)
        if primary():
            print(f"[mfmos-movable] {cfg['run_metadata']['mfmos_movable']}", flush=True)
    if hasattr(model, 'temporal_fusion'):
        cfg['run_metadata']['temporal_fusion'] = dict(
            type=model.temporal_fusion,
            parameter_count=sum(p.numel() for p in model.temporal.parameters()),
            total_parameter_count=sum(p.numel() for p in model.parameters()),
            current_decoder_skips=not hasattr(model, 'temporal_skip2'),
            temporal_skip2=hasattr(model, 'temporal_skip2'),
            gamma_init=cfg['mos_model_params'].get('gamma_init', 1e-3),
            pointwise=model.temporal_fusion == 'concat_mlp')
        if primary():
            print(f"temporal_fusion={cfg['run_metadata']['temporal_fusion']}", flush=True)
    if train_cfg.get("pretrained_path") is not None:
        cfg["pretraining_transfer"] = load_mae_weights(model, train_cfg["pretrained_path"], cfg)
    model = wrap_distributed(model.to(device), device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(params, train_cfg)
    if sum(p.numel() for p in params) != sum(p.numel() for group in optimizer.param_groups for p in group["params"]):
        raise RuntimeError("Trainable parameters missing from optimizer")
    limit = min(len(train_loader), args.max_batches) if args.max_batches else len(train_loader)
    scheduler = make_scheduler(optimizer, train_cfg, math.ceil(limit / accumulation))
    criterion = make_criterion(cfg, device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    if delta_model:
        from helper.history_testbed import file_sha256
        mp = cfg['model_params']
        raw = unwrap_model(model)
        stride, radius = raw.central_stride, raw.temporal.radius
        cfg['run_metadata'].update(
            git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            source_sha256={path: file_sha256(ROOT/path) for path in (
                'tools/train_temporal_mos_e2e.py', 'src/mos_models/salsanext_temporal_delta.py',
                'src/models/range_view_local_temporal_attention.py', 'tools/temporal_delta_history.py',
                'tools/temporal_c_seq08_data.py', 'tools/evaluate_mos_benchmark.py')},
            delta=dict(grid=[mp['grid_height']//stride, mp['grid_width']//stride], stride=stride, radius=radius,
                       maximum_center_distance_input_pixels=stride*radius, spatial_candidates=(2*radius+1)**2,
                       no_match_tokens=1, horizontal_angle_degrees=360*stride*radius/mp['grid_width'],
                       vertical_angle_degrees=(mp['FOV_UP']-mp['FOV_DOWN'])*stride*radius/mp['grid_height'],
                       current_skip_connections=decoder_model, gamma_used=False),
            seed=train_cfg['seed'], train_frames=len(train_loader.dataset), val_frames=len(val_loader.dataset),
            updates_per_epoch=math.ceil(limit/accumulation),
            warmup_updates=scheduler.warmup_steps if isinstance(scheduler, LMNetWarmup) else None,
            microbatch_batchnorm_frames=2*batch_size,
            batchnorm_note='BN uses only the Current and History within each microbatch; accumulation preserves the optimizer batch.'),
        print(f"[delta] {cfg['run_metadata']['delta']} · optimizer updates per epoch "
              f"{cfg['run_metadata']['updates_per_epoch']} · warmup updates {cfg['run_metadata']['warmup_updates']}", flush=True)
    if deep_delta:
        cfg['run_metadata'].update(model_name=model_name,
                                   total_parameters=sum(p.numel() for p in raw.parameters()),
                                   trainable_parameters=sum(p.numel() for p in params))
        encoder_source = 'src/mos_models/salsanext_parts.py'
        cfg['run_metadata']['source_sha256'][encoder_source] = file_sha256(ROOT/encoder_source)
    if decoder_model:
        from temporal_delta_history import shared_decoder_initialization
        raw = unwrap_model(model)
        metadata = cfg['run_metadata']
        decoder_source = 'src/mos_models/salsanext_temporal_delta_decoders.py'
        metadata['source_sha256'][decoder_source] = file_sha256(ROOT/decoder_source)
        metadata['decoder_initialization'] = shared_decoder_initialization(raw)
        metadata['total_parameters'] = sum(p.numel() for p in raw.parameters())
        metadata['trainable_parameters'] = sum(p.numel() for p in params)
        if hasattr(raw, 'skip_attention'):
            r = raw.skip_attention.radius
            metadata['delta']['temporal_skip'] = dict(grid=[mp['grid_height']//4, mp['grid_width']//4],
                                                      radius=r, maximum_center_distance_input_pixels=4*r,
                                                      compare_channels=raw.skip_attention.channels,
                                                      decoder_stage=raw.temporal_skip_index+1)
    writer = None
    if primary():
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(cfg["mos_log_params"]["log_root"]) / f"{cfg['mos_log_params']['run_name']}_{stamp}"
        checkpoint_dir, csv_dir, tb_dir = (run_dir / name for name in ("checkpoints", "csv", "tensorboard"))
        for path in (checkpoint_dir, csv_dir, tb_dir):
            path.mkdir(parents=True, exist_ok=False)
        shutil.copy2(cfg_path, run_dir / "config_source.yaml")
        with (run_dir / "config.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(cfg, handle, sort_keys=False)
        if cfg["mos_log_params"].get("use_tensorboard", False):
            try:
                from torch.utils.tensorboard import SummaryWriter
                writer = SummaryWriter(str(tb_dir))
            except ImportError:
                print("TensorBoard unavailable; continuing with CSV")
        print(f"run={run_dir} params={sum(p.numel() for p in model.parameters())} trainable={sum(p.numel() for p in params)}")
        csv_path = csv_dir / "epochs.csv"
    if distributed():
        locations = [str(run_dir) if primary() else None]
        dist.broadcast_object_list(locations, src=0)
        run_dir = Path(locations[0])
    best_iou, best_moving, start_epoch = -1., -1., 1
    updates_done = 0
    if getattr(args, 'resume', None):
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        if saved['config']['run_metadata']['world_size'] != world_size:
            raise ValueError('Resume world_size mismatch')
        # Require the same data/model/optimization protocol; log paths and final epoch count may change.
        validate_resume_model_params(saved['config'], cfg)
        for key in ('model_params', 'mos_data_params', 'mos_augmentation', 'mos_auxiliary'):
            if saved['config'].get(key) != cfg.get(key):
                raise ValueError(f'Resume config mismatch: {key}')
        for key in ('optimizer', 'scheduler', 'learning_rate', 'momentum', 'weight_decay',
                    'warmup_epochs', 'lr_decay_per_epoch', 'batch_size', 'gradient_accumulation',
                    'checkpoint_metric', 'loss', 'static_class_weight', 'moving_class_weight'):
            if saved['config']['mos_train_params'].get(key) != train_cfg.get(key):
                raise ValueError(f'Resume optimization mismatch: {key}')
        unwrap_model(model).load_state_dict(saved['model_state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scheduler.load_state_dict(saved['scheduler_state_dict'])
        scaler.load_state_dict(saved['scaler_state_dict'])
        start_epoch = saved['epoch'] + 1
        if delta_model:
            updates_done = saved['optimizer_updates']
        best_iou, best_moving = saved['best_metric'], saved['best_moving_iou']
        state = saved['rng_states'][rank]
        random.setstate(state['python']); np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda'].cpu(), device)
        train_loader.generator.set_state(state['loader'].cpu())
    history_enabled = bool(cfg.get('mos_history_validation'))
    monitor = diagnostics = None
    if primary() and history_enabled:
        from temporal_delta_history import HistoryMonitor
        monitor = HistoryMonitor(cfg, run_dir, device, smoke=args.max_batches is not None)
    if primary() and delta_model and getattr(args, 'diagnose_delta_training', False):
        from temporal_delta_history import StepDiagnostics
        diagnostics = StepDiagnostics(unwrap_model(model))

    def measure_history(event, epoch, updates):
        if monitor is not None:
            loader_state = train_loader.generator.get_state()
            monitor.record(unwrap_model(model), event, epoch, updates)
            if not torch.equal(loader_state, train_loader.generator.get_state()):
                raise RuntimeError('History validation changed the training loader RNG')
        if distributed():
            dist.barrier()

    if history_enabled and start_epoch == 1:
        measure_history('initial', 0, 0)
    if delta_model and primary():
        with (csv_dir/'lr_updates.csv').open('w', newline='') as stream:
            fields = ('epoch', 'optimizer_update', 'lr_used', 'next_lr')
            csv.writer(stream).writerow((*fields, 'model') if named_delta else fields)
    for epoch in range(start_epoch, epochs + 1):
        if hasattr(train_loader.dataset, 'set_epoch'):
            train_loader.dataset.set_epoch(epoch)
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)
        sample_log = (open(run_dir / f'samples_rank{rank}.jsonl', 'a')
                      if projection_mode(cfg) == 'lmnet' and train_cfg.get('write_sample_logs', True) else None)
        lr_log = (csv_dir/'lr_updates.csv').open('a', buffering=1, newline='') if delta_model and primary() else None
        lr_writer = csv.writer(lr_log) if lr_log is not None else None

        def on_update(count, used_lr, next_lr):
            step = updates_done + count
            if lr_writer is not None:
                row = (epoch, step, used_lr, next_lr)
                lr_writer.writerow((*row, model_name) if named_delta else row)
            if diagnostics is not None:
                diagnostics.after(run_dir, step)
            if history_enabled and step == 300:
                measure_history('update_300', epoch, step)

        train = run_phase(model, train_loader, criterion, device, optimizer, scaler,
                          accumulation, amp_enabled, amp_dtype,
                          float(train_cfg.get("clip_grad_norm", 5.0)), args.max_batches,
                          update_scheduler=scheduler if isinstance(scheduler, LMNetWarmup) else None,
                          sample_log=sample_log, temporal_usage=temporal_usage,
                          on_update=on_update if delta_model else None,
                          before_step=(lambda wrapped, loss: diagnostics.before(unwrap_model(wrapped), loss))
                          if diagnostics is not None else None)
        if lr_log is not None:
            lr_log.close()
        if delta_model:
            updates_done += train['optimizer_updates']
        val = run_phase(model, val_loader, criterion, device, max_batches=args.max_batches,
                        amp=amp_enabled, amp_dtype=amp_dtype,
                        diagnose_validation=getattr(args, "diagnose_validation", False), sample_log=sample_log)
        if sample_log is not None:
            sample_log.close()
        if history_enabled:
            measure_history('epoch_end', epoch, updates_done)
        trained_lr = optimizer.param_groups[0]["lr"]
        if not isinstance(scheduler, LMNetWarmup):
            scheduler.step()
        rng_state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                         cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                         loader=train_loader.generator.get_state())
        rng_states = [None] * world_size
        if distributed():
            dist.all_gather_object(rng_states, rng_state)
        else:
            rng_states = [rng_state]
        if not primary():
            continue
        row = {"epoch": epoch, "lr": trained_lr}
        if named_delta:
            row['model'] = model_name
        row.update({f"train_{k}": v for k, v in train.items()})
        row.update({f"val_{k}": v for k, v in val.items()})
        with csv_path.open("a", newline="", encoding="utf-8") as handle:
            csv_writer = csv.DictWriter(handle, fieldnames=row.keys())
            if epoch == start_epoch:
                csv_writer.writeheader()
            csv_writer.writerow(row)
        if writer:
            for key, value in row.items():
                if key not in ('epoch', 'model'):
                    writer.add_scalar(key, value, epoch)
                    if key.startswith(('train_', 'val_')):
                        phase, name = key.split('_', 1)
                        writer.add_scalar(f'{phase}/{name}', value, epoch)
        metric = train_cfg.get('checkpoint_metric', 'moving_iou')
        improved = val[metric] > best_iou
        moving_improved = val['moving_iou'] > best_moving
        best_iou, best_moving = max(best_iou, val[metric]), max(best_moving, val['moving_iou'])
        payload = {"epoch": epoch, "model_state_dict": unwrap_model(model).state_dict(),
                   "optimizer_state_dict": optimizer.state_dict(), "config": cfg,
                   'scheduler_state_dict': scheduler.state_dict(), 'scaler_state_dict': scaler.state_dict(),
                   'best_metric': best_iou, 'best_moving_iou': best_moving, 'rng_states': rng_states,
                   'checkpoint_metric': metric,
                   "auxiliary_metadata": auxiliary_settings(cfg.get('mos_auxiliary')),
                   "model_options": semantic_model_settings(cfg),
                   "input_normalization": normalization(cfg, cfg["mos_data_params"]["input_mode"]),
                   "val_moving_iou": val["moving_iou"], 'val_mean_iou': val['mean_iou']}
        if delta_model:
            payload['optimizer_updates'] = updates_done
        if deep_delta:
            payload['model_name'] = model_name
        last_path = checkpoint_dir/f'{checkpoint_prefix}last.pt'
        torch.save(payload, last_path)
        if delta_model:
            filename = f'{model_name}_epoch_{epoch:03d}.pt' if named_delta else f'epoch_{epoch:03d}.pt'
            target = checkpoint_dir/filename
            temporary = target.with_suffix('.tmp')
            shutil.copyfile(last_path, temporary)
            temporary.replace(target)
        print(f"checkpoint_written={last_path}", flush=True)
        if moving_improved:
            torch.save(payload, checkpoint_dir/f'{checkpoint_prefix}best_moving_iou.pt')
        if improved and metric == 'mean_iou':
            torch.save(payload, checkpoint_dir/f'{checkpoint_prefix}best_mean_iou.pt')
        print(f"epoch={epoch} train_loss={train['loss']:.5f} val_loss={val['loss']:.5f} "
              f"val_moving_iou={val['moving_iou']:.5f} best={best_iou:.5f}")
        if hasattr(criterion, 'movable_criterion'):
            print(f"[movable] epoch={epoch} optimizer_updates={train.get('optimizer_updates', 'n/a')} "
                  f"train_ce={train['movable_loss_ce']:.6f} train_lovasz={train['movable_loss_lovasz']:.6f} "
                  f"val_ce={val['movable_loss_ce']:.6f} val_lovasz={val['movable_loss_lovasz']:.6f} "
                  f"train_multitask={train['multitask_loss_total']:.6f} val_multitask={val['multitask_loss_total']:.6f} "
                  f"train_peak_vram_bytes={train['peak_vram_bytes']} val_peak_vram_bytes={val['peak_vram_bytes']}", flush=True)
    if writer:
        writer.close()
    if primary():
        best_path = checkpoint_dir / (checkpoint_prefix + 'best_' + train_cfg.get('checkpoint_metric', 'moving_iou') + '.pt')
        print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
