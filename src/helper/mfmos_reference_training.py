"""Isolated three-class author protocol, dispatched by the existing MOS trainer.

The model is our ResidualStack. Data projection/augmentation and final KNN are
the pinned author's code. This is a reconstructed motion-only ablation, with
100 epochs instead of the paper's 150 and a modern PyTorch runtime.
"""
from __future__ import annotations

import copy
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import yaml

from helper.mfmos_reference import (PROJECT, REFERENCE, REVISION, AuthorResidualDataset,
    MFMOSMotionLoss, author_counts, data_config, forward_reference, prepare_view,
    reference_module, validate_reference)
from helper.mos_eval_utils import add_counts, empty_counts, metrics_from_counts
from helper.mos_optimization import make_optimizer, make_scheduler


def distributed():
    return dist.is_available() and dist.is_initialized()


def rank():
    return dist.get_rank() if distributed() else 0


def barrier():
    if distributed():
        dist.barrier()


def wrap_reference(model, device):
    if not distributed():
        return model
    return DDP(model, device_ids=[device.index] if device.type == 'cuda' else None,
               broadcast_buffers=False)


def reference_phase(model, loader, criterion, device, optimizer=None, scheduler=None, max_batches=None):
    """Local author losses; author batch metrics and global counts logged separately.

    Only rank zero validates. Other ranks join the final reductions and barrier;
    there are no DDP forward collectives during validation.
    """
    training = optimizer is not None
    model.train(training)
    forward = model if training else (model.module if isinstance(model, DDP) else model)
    counts = empty_counts()
    counts['ignored_predictions_on_labeled_pixels'] = 0
    sums = dict(loss=0., loss_ce=0., loss_lovasz=0., samples=0., updates=0.,
                rank0_batch_miou=0., rank0_batch_accuracy=0., rank0_samples=0.)
    started = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    first_lr = optimizer.param_groups[0]['lr'] if training else 0.
    last_lr = first_lr
    with torch.set_grad_enabled(training):
        for index, batch in enumerate(loader or []):
            if max_batches is not None and index >= max_batches:
                break
            target = batch['target'].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = forward_reference(forward, batch, device)
            parts = criterion.components(logits, target)
            loss = parts['loss_total']
            finite = torch.isfinite(loss).int()
            if distributed() and training:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError('Nonfinite reference loss on at least one GPU')
            if training:
                loss.backward()
                last_lr = optimizer.param_groups[0]['lr']
                optimizer.step()
                scheduler.step()
                sums['updates'] += 1
            n = len(target)
            for key, part in (('loss', 'loss_total'), ('loss_ce', 'loss_ce'), ('loss_lovasz', 'loss_lovasz')):
                sums[key] += float(parts[part].detach()) * n
            sums['samples'] += n
            part_counts = author_counts(logits.detach().argmax(1), target)
            add_counts(counts, part_counts)
            if rank() == 0:
                batch_metrics = metrics_from_counts(part_counts)
                sums['rank0_batch_miou'] += batch_metrics['mean_iou'] * n
                sums['rank0_batch_accuracy'] += batch_metrics['pixel_accuracy'] * n
                sums['rank0_samples'] += n
                if index == 0 or (index + 1) % 20 == 0:
                    print(f"{'train' if training else 'val'} {index+1}/{len(loader)} "
                          f"loss={sums['loss']/sums['samples']:.6f} "
                          f"lr={last_lr:.8g} seconds={time.perf_counter()-started:.1f}", flush=True)
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0
    if distributed():
        totals = torch.tensor([*sums.values(), *counts.values()], dtype=torch.float64, device=device)
        dist.all_reduce(totals)
        values = totals.tolist()
        sums = dict(zip(sums, values[:len(sums)]))
        counts = dict(zip(counts, map(int, values[len(sums):])))
        extrema = torch.tensor([elapsed, peak], dtype=torch.float64, device=device)
        dist.all_reduce(extrema, op=dist.ReduceOp.MAX)
        elapsed, peak = extrema.tolist()
    n = sums['samples']
    if not n:
        raise ValueError('No samples in reference phase')
    world = dist.get_world_size() if distributed() else 1
    result = {key: sums[key] / n for key in ('loss', 'loss_ce', 'loss_lovasz')}
    result.update(metrics_from_counts(counts), samples=int(n), phase_seconds=elapsed,
        peak_vram_bytes=int(peak), ignored_predictions_on_labeled_pixels=counts['ignored_predictions_on_labeled_pixels'],
        labeled_pixels=counts['valid_pixels'] + counts['ignored_predictions_on_labeled_pixels'],
        author_rank0_batch_mean_iou=sums['rank0_batch_miou']/max(sums['rank0_samples'], 1),
        author_rank0_batch_accuracy=sums['rank0_batch_accuracy']/max(sums['rank0_samples'], 1))
    if training:
        result.update(optimizer_updates=int(sums['updates']/world), lr_first_update=first_lr,
                      lr_last_update=last_lr)
    return result


def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def evaluate_checkpoint(checkpoint, output, device, view=None, max_frames=None, dataset_root=None):
    """Original 3-class argmax/KNN; all point predictions and official evaluation."""
    from mos_models import build_mos_model
    checkpoint, output = Path(checkpoint), Path(output)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = copy.deepcopy(payload['config'])
    if dataset_root:
        cfg['dataset_path'] = str(dataset_root)
    validate_reference(cfg)
    output.mkdir(parents=True, exist_ok=False)
    if view is None:
        view = output / 'dataset_view'
        prepare_view(cfg, view)
    dataset = AuthorResidualDataset(cfg, view, 'val', pointwise=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2,
                        pin_memory=device.type == 'cuda')
    model = build_mos_model(cfg).to(device).eval()
    model.load_state_dict(payload['model_state_dict'], strict=True)
    params = dict(knn=5, search=5, sigma=1., cutoff=1.)
    knn = reference_module('knn').KNN(params, 3).to(device)
    evaluator = reference_module('np_ioueval').iouEval(3, [0])
    counts = empty_counts()
    counts['ignored_predictions_on_labeled_pixels'] = 0
    predictions = output / 'predictions'
    frames = 0
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if max_frames is not None and index >= max_frames:
                break
            logits = forward_reference(model, batch, device)
            projected = logits[0].argmax(0)
            npoints = int(batch['npoints'][0])
            point_pred = knn(batch['projected_range'][0].to(device),
                batch['point_range'][0, :npoints].to(device), projected,
                batch['px'][0, :npoints].to(device), batch['py'][0, :npoints].to(device))
            target = batch['point_target'][0, :npoints].numpy()
            prediction = point_pred.cpu().numpy()
            if not np.isin(prediction, [1, 2]).all():
                raise ValueError('Original KNN must select Static or Moving')
            evaluator.addBatch(prediction, target)
            add_counts(counts, author_counts(point_pred.cpu(), torch.from_numpy(target)))
            folder = predictions / 'sequences' / batch['sequence'][0] / 'predictions'
            folder.mkdir(parents=True, exist_ok=True)
            np.array([0, 9, 251], dtype=np.uint32)[prediction].tofile(folder / batch['filename'][0])
            frames += 1
            if frames % 100 == 0:
                print(f'[reference-point-eval] {frames}/{len(dataset)}', flush=True)
    mean, ious = evaluator.getIoU()
    result = dict(n_scans=frames, checkpoint=str(checkpoint), epoch=payload['epoch'],
        point_moving_iou=float(ious[2]), point_static_iou=float(ious[1]), point_mean_iou=float(mean),
        **counts, **metrics_from_counts(counts))
    with (output / 'point_metrics.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=result)
        writer.writeheader(); writer.writerow(result)
    (output / 'evaluation.json').write_text(json.dumps(dict(**result, knn=params,
        residual_offsets=list(range(1, 9)), max_frames=max_frames), indent=2) + '\n')
    data = data_config()
    data['split']['valid'] = list(map(int, cfg['mos_data_params']['val_sequences']))
    data_path = output / 'data_cfg.yaml'
    data_path.write_text(yaml.safe_dump(data))
    if max_frames is None:
        if frames != cfg['mfmos_reference']['expected_val_frames']:
            raise ValueError('Incomplete pointwise validation')
        command = [sys.executable, str(REFERENCE / 'utils/evaluate_mos.py'),
            '--dataset', str(view), '--predictions', str(predictions),
            '--datacfg', str(data_path), '--split', 'valid']
        with (output / 'official_evaluation.txt').open('w') as handle:
            subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)
        import re
        text = (output / 'official_evaluation.txt').read_text()
        reported = re.search(r'iou_moving:\s*([0-9.]+)', text)
        if reported is None or abs(float(reported.group(1)) - result['point_moving_iou']) > 5.1e-7:
            raise ValueError('Official evaluator disagrees with recorded point IoU')
    print('[reference-point-eval] ' + json.dumps(result), flush=True)
    return result


def train_reference(args, cfg_path, cfg, device):
    from mos_models import build_mos_model
    cfg = copy.deepcopy(cfg)
    validate_reference(cfg)
    for argument in ('pretrained_path',):
        if getattr(args, argument, None):
            raise ValueError('Reference starts from scratch; pretrained weights are disabled')
    if getattr(args, 'dataset_root', None):
        cfg['dataset_path'] = args.dataset_root
    if getattr(args, 'log_root', None):
        cfg['mos_log_params']['log_root'] = args.log_root
    train = cfg['mos_train_params']
    for argument, key in (('epochs', 'epochs'), ('batch_size', 'batch_size'), ('num_workers', 'num_workers')):
        value = getattr(args, argument, None)
        if value is not None:
            train[key] = value
    if min(train['epochs'], train['batch_size']) < 1 or train['num_workers'] < 0:
        raise ValueError('Invalid epoch/batch/worker override')
    random.seed(train['seed']); np.random.seed(train['seed']); torch.manual_seed(train['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(train['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    model = wrap_reference(build_mos_model(cfg).to(device), device)
    raw = model.module if isinstance(model, DDP) else model
    criterion = MFMOSMotionLoss().to(device)
    optimizer = make_optimizer(model.parameters(), train)
    if args.dry_run:
        h, w = (cfg['model_params'][k] for k in ('grid_height', 'grid_width'))
        batch = dict(x=torch.rand(1, 8, h, w, device=device),
                     mask=torch.ones(1, h, w, dtype=torch.bool, device=device))
        logits = forward_reference(model, batch, device)
        target = torch.randint(1, 3, (1, h, w), device=device)
        loss = criterion(logits, target)
        loss.backward(); optimizer.step()
        if not torch.isfinite(loss) or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError('Reference synthetic forward/backward failed')
        print(f'[reference-dry-run] passed logits={tuple(logits.shape)} loss={float(loss):.6f}', flush=True)
        return
    location = None
    if rank() == 0:
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        location = str(Path(cfg['mos_log_params']['log_root']) / (cfg['mos_log_params']['run_name'] + '_' + stamp))
    if distributed():
        locations = [location]; dist.broadcast_object_list(locations, src=0); location = locations[0]
    run = Path(location)
    view = run / 'dataset_view'
    if rank() == 0:
        run.mkdir(parents=True, exist_ok=False)
        for folder in ('csv', 'tensorboard', 'checkpoints'):
            (run / folder).mkdir()
        verified = prepare_view(cfg, view)
        (run / 'residual_provenance.json').write_text(json.dumps(verified, indent=2) + '\n')
    barrier()
    train_data = AuthorResidualDataset(cfg, view, 'train')
    world = dist.get_world_size() if distributed() else 1
    sampler = DistributedSampler(train_data, num_replicas=world, rank=rank(), shuffle=True,
                                 seed=cfg['mfmos_reference']['sampler_seed'])
    train_loader = DataLoader(train_data, batch_size=train['batch_size'], sampler=sampler,
        num_workers=train['num_workers'], pin_memory=device.type == 'cuda', drop_last=True)
    val_loader = None
    if rank() == 0:
        val_data = AuthorResidualDataset(cfg, view, 'val')
        val_loader = DataLoader(val_data, batch_size=train['batch_size'], shuffle=False,
            num_workers=train['num_workers'], pin_memory=device.type == 'cuda', drop_last=True)
    if not len(train_loader):
        raise ValueError('Reference dataset too small for batch size')
    scheduler = make_scheduler(optimizer, train, len(train_loader))
    cfg['run_metadata'] = dict(slurm_job_id=os.environ.get('SLURM_JOB_ID'), world_size=world,
        batch_size_per_gpu=train['batch_size'], effective_global_batch_size=world*train['batch_size'],
        author_commit=REVISION, reference='reconstructed_MFMOS_i_motion_only',
        residual_offsets=list(range(1, 9)),
        author_spatial_augmentation=cfg['mfmos_reference']['spatial_augmentation'],
        batchnorm='author_local_DDP_fallback', broadcast_buffers=False, loss_reduction='rank_local',
        sampler_seed=0, train_drop_last=True, validation='rank0_drop_last',
        pointwise_validation='all_frames_original_author_KNN_and_official_evaluator',
        paper_deviations=['100_instead_of_150_epochs', 'modern_torch_runtime', 'reconstructed_motion_only_entry'],
        torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        image_sha256=os.environ.get('MF_REFERENCE_IMAGE_SHA256'),
        parameter_count=sum(p.numel() for p in raw.parameters()), class_weights=criterion.weight.tolist(),
        compatibility_shims=['isolated_numpy_float_alias', 'optional_unused_normal_rotation_imports_omitted'])
    if not cfg['mfmos_reference']['spatial_augmentation']:
        cfg['run_metadata']['paper_deviations'].append('spatial_scene_augmentation_disabled_control')
    writer = None
    if rank() == 0:
        shutil.copyfile(cfg_path, run / 'config_source.yaml')
        (run / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
        hashes = {str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for folder in ('src', 'tools', 'third_party') for p in (PROJECT / folder).rglob('*')
                  if p.is_file() and p.suffix in {'.py', '.yaml', '.txt', '.json'}}
        (run / 'source_sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
        if cfg['mos_log_params']['use_tensorboard']:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(run / 'tensorboard'))
        print(f'[mfmos-reference] run={run} params={cfg["run_metadata"]["parameter_count"]} '
              f'train_frames={len(train_data)} updates={len(train_loader)} '
              f'world={world} epochs={train["epochs"]}', flush=True)
    start_epoch, best_mean, best_moving = 1, -1., -1.
    if getattr(args, 'resume', None):
        saved = torch.load(args.resume, map_location='cpu', weights_only=False)
        for key in ('model_params', 'mos_model_params', 'mos_data_params', 'mfmos_reference'):
            if saved['config'][key] != cfg[key]:
                raise ValueError(f'Reference resume mismatch: {key}')
        before = {k: v for k, v in saved['config']['mos_train_params'].items() if k != 'epochs'}
        after = {k: v for k, v in train.items() if k != 'epochs'}
        if before != after or saved['config']['run_metadata']['world_size'] != world:
            raise ValueError('Reference resume changes optimization/world size')
        raw.load_state_dict(saved['model_state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scheduler.load_state_dict(saved['scheduler_state_dict'])
        state = saved['rng_states'][rank()]
        random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda'].cpu(), device)
        start_epoch = saved['epoch'] + 1
        best_mean, best_moving = saved['best_metric'], saved['best_moving_iou']
    for epoch in range(start_epoch, train['epochs'] + 1):
        # Match author's zero-based sampler epochs while retaining our 1-based CSVs.
        sampler.set_epoch(epoch-1)
        training = reference_phase(model, train_loader, criterion, device, optimizer, scheduler, args.max_batches)
        validation = reference_phase(model, val_loader, criterion, device, max_batches=args.max_batches)
        state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                     cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)
        states = [None] * world
        if distributed():
            dist.all_gather_object(states, state)
        else:
            states = [state]
        if rank() == 0:
            mean_improved, moving_improved = validation['mean_iou'] > best_mean, validation['moving_iou'] > best_moving
            best_mean, best_moving = max(best_mean, validation['mean_iou']), max(best_moving, validation['moving_iou'])
            row = dict(epoch=epoch, lr=optimizer.param_groups[0]['lr'])
            row.update({'train_' + k: v for k, v in training.items()})
            row.update({'val_' + k: v for k, v in validation.items()})
            csv_path = run / 'csv/epochs.csv'
            with csv_path.open('a') as handle:
                output = csv.DictWriter(handle, fieldnames=row)
                if epoch == start_epoch:
                    output.writeheader()
                output.writerow(row)
            if writer:
                for key, value in row.items():
                    if key != 'epoch':
                        writer.add_scalar(key.replace('_', '/', 1) if key.startswith(('train_', 'val_')) else key, value, epoch)
                writer.flush()
            payload = dict(epoch=epoch, model_state_dict=raw.state_dict(), config=cfg,
                optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
                rng_states=states, best_metric=best_mean, best_moving_iou=best_moving,
                checkpoint_metric='mean_iou', val_moving_iou=validation['moving_iou'],
                val_mean_iou=validation['mean_iou'])
            atomic_save(payload, run / 'checkpoints/last.pt')
            if mean_improved:
                atomic_save(payload, run / 'checkpoints/best_mean_iou.pt')
            if moving_improved:
                atomic_save(payload, run / 'checkpoints/best_moving_iou.pt')
            print(f'[mfmos-reference] epoch={epoch} train_loss={training["loss"]:.6f} '
                  f'val_loss={validation["loss"]:.6f} moving_iou={validation["moving_iou"]:.6f} '
                  f'mean_iou={validation["mean_iou"]:.6f}', flush=True)
        barrier()
    if writer:
        writer.close()
    # No inactive rank waits in a collective during the longer final evaluation.
    # This dispatch is the last work in the shared entry point.
    was_primary = rank() == 0
    if distributed():
        dist.barrier(); dist.destroy_process_group()
    if was_primary and cfg['mfmos_reference']['pointwise_after_training']:
        evaluate_checkpoint(run / 'checkpoints/best_mean_iou.pt', run / 'evaluation', device,
            view=view, max_frames=2 if args.max_batches else None)
    print(f'[mfmos-reference] completed: {run}', flush=True)
