#!/usr/bin/env python3
"""Single-GPU, update-limited History experiments, separate from full training."""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
import train_temporal_mos_e2e as training
from helper.history_testbed import (VARIANTS, EVAL_MODES, FixedUpdateSampler, TensorCache,
    SyntheticHistoryPairs, target_subset, file_sha256, write_json, paired_block_bootstrap, FusionParameterGradients,
    LOSS_PROTOCOLS, TEST_VARIANTS, configure_loss_protocol, supervision_target, ObjectSupervision,
    RangeComparisonHead, synthetic_pair_statistics, paired_object_accuracy_bootstrap)
from helper.mfmos_residual import load_sequences
from helper.mos_eval_utils import empty_counts, add_counts, compute_counts_from_pred_target, metrics_from_counts
from helper.mos_optimization import LMNetWarmup, make_optimizer
from helper.temporal_usage import paired_train_state
from mos_models import build_mos_model
from temporal_mos_e2e_dataset import TemporalMOSE2EDataset


class CurrentOnlyReference(torch.nn.Module):
    """Separately trained single-frame reference; no History in BatchNorm either."""
    def __init__(self, model):
        super().__init__()
        self.model=model
        for parameter in self.model.temporal.parameters():
            parameter.requires_grad_(False)

    def forward(self,x,valid,dt,**kwargs):
        encoded,skips=self.model.encoder(x[:,-1])
        logits=self.model.decoder(encoded,skips)
        return (logits,None) if kwargs.get('return_feature_bank') else logits


def loader(dataset,batch,workers,device,sampler=None,seed=42):
    return DataLoader(dataset,batch_size=batch,sampler=sampler,num_workers=workers,
        pin_memory=device.type=='cuda',collate_fn=training.collate_mos,
        generator=torch.Generator().manual_seed(seed))


def evaluation(model,dataset,cfg,device,batch=8,workers=0,bootstrap=False):
    """Paired eval-mode feature interventions with frozen BN; pixel-domain MOS.

    For copy/shuffle the raw History features AND occupancy of every active
    scale change together. dt stays fixed (all samples use offset 8).
    """
    model.eval()
    criterion=training.make_criterion(cfg,device)
    protocol=cfg.get('history_testbed',{}).get('loss_protocol','baseline')
    totals={mode:empty_counts() for mode in EVAL_MODES}
    changes={mode:dict(flips=0,probability_change=0.,normal_correct_intervention_wrong=0,
        normal_wrong_intervention_correct=0) for mode in EVAL_MODES}
    rows=[]
    with torch.no_grad():
        for x,valid,dt,y,meta in loader(dataset,batch,workers,device):
            x,valid,dt,y=(v.to(device) for v in (x,valid,dt,y))
            loss_target=supervision_target(y,meta,protocol)
            normal,bank=model(x,valid,dt,return_feature_bank=True)
            outputs={'full':normal}
            if len(y)<2:
                raise ValueError('Paired shuffled-history evaluation requires batches of at least two')
            perm=torch.roll(torch.arange(len(y),device=device),max(1,len(y)//2))
            for mode in EVAL_MODES[1:]:
                outputs[mode]=(normal if bank is None else model.feature_usage_probe(bank,mode,perm))
            valid_target=y!=-1
            for mode,out in outputs.items():
                if not torch.isfinite(out).all():
                    raise FloatingPointError(f'Non-finite {mode} evaluation logits')
                prediction=out.argmax(1)
                add_counts(totals[mode],compute_counts_from_pred_target(prediction,y))
                changes[mode]['flips']+=int(((prediction!=normal.argmax(1))&valid_target).sum())
                normal_correct=normal.argmax(1)==y
                intervention_correct=prediction==y
                changes[mode]['normal_correct_intervention_wrong']+=int((normal_correct&~intervention_correct&valid_target).sum())
                changes[mode]['normal_wrong_intervention_correct']+=int((~normal_correct&intervention_correct&valid_target).sum())
                changes[mode]['probability_change']+=float((out.softmax(1)[:,1]-normal.softmax(1)[:,1]).abs()[valid_target].double().sum())
                # Per-sample objective is also saved below for paired comparisons.
            for i in range(len(y)):
                target=y[i]
                obj=meta.get('object_mask')
                if obj is not None:
                    target=target.masked_fill(~obj[i].to(device),-1)
                row=dict(sequence=meta['seq_id'][i],frame=meta['frame_stem'][i])
                if obj is not None:
                    values=target[target!=-1].unique()
                    if len(values)!=1:
                        raise ValueError('Synthetic object must have a single motion class')
                    row['object_target_class']=int(values[0])
                for mode,out in outputs.items():
                    row[mode]=compute_counts_from_pred_target(out[i].argmax(0),y[i])
                    if obj is not None:
                        row[mode+'_object']=compute_counts_from_pred_target(out[i].argmax(0),target)
                        row[mode+'_object']['mean_moving_probability']=float(out[i].softmax(0)[1][target!=-1].mean())
                    part=training.loss_components(criterion,out[i:i+1],loss_target[i:i+1])
                    row[mode]['loss']=float(part['loss_total'])
                rows.append(row)
    result={}
    for mode in EVAL_MODES:
        count=totals[mode]
        result[mode]=dict(**count,**metrics_from_counts(count),
            mean_frame_loss=float(np.mean([r[mode]['loss'] for r in rows])),
            prediction_flip_ratio=changes[mode]['flips']/max(count['valid_pixels'],1),
            moving_probability_change=changes[mode]['probability_change']/max(count['valid_pixels'],1))
        for name in ('normal_correct_intervention_wrong','normal_wrong_intervention_correct'):
            result[mode][name]=changes[mode][name]
        if rows and mode+'_object' in rows[0]:
            object_counts=empty_counts()
            for row in rows:
                add_counts(object_counts,row[mode+'_object'])
            result[mode]['object_metrics']=dict(**object_counts,**metrics_from_counts(object_counts))
            result[mode]['object_metrics']['static_recall']=object_counts['tn_static']/max(object_counts['tn_static']+object_counts['fp_moving'],1)
            result[mode]['pair_metrics']=synthetic_pair_statistics(rows,mode)
    result['history_utility_iou_difference']=result['full']['moving_iou']-result['mask_history']['moving_iou']
    result['frames']=len(rows)
    result['metric_domain']='projected pixels; no KNN; not the full SemanticKITTI benchmark'
    result['intervention']='eval-mode unfused encoder features; all temporal stages; fixed Current/BN/dt'
    result['loss_supervision_region']='object' if protocol=='balanced_object' else 'full_frame'
    if 'object_metrics' in result['full']:
        result['history_utility_object_accuracy_difference']=(result['full']['object_metrics']['pixel_accuracy']
            -result['mask_history']['object_metrics']['pixel_accuracy'])
    if bootstrap:
        result['paired_block_bootstrap']=paired_block_bootstrap(rows,block_size=1 if rows[0]['sequence']=='synthetic' else 100)
        if 'object_metrics' in result['full']:
            result['paired_object_accuracy_bootstrap']=paired_object_accuracy_bootstrap(rows)
    return result,rows


def diagnostic_indices(size,count,synthetic=False):
    if synthetic:
        if size%2 or min(size,count)<2:
            raise ValueError('Synthetic diagnostics require complete scene pairs')
        scenes=np.linspace(0,size//2-1,min(count//2,size//2)).astype(int)
        return [i for scene in scenes for i in (2*scene,2*scene+1)]
    return np.linspace(0,size-1,min(count,size)).astype(int).tolist()


def build_test_model(cfg,variant):
    if variant=='range_mlp':
        return RangeComparisonHead(cfg['mos_model_params']['hidden_channels'])
    model=build_mos_model(cfg)
    return CurrentOnlyReference(model) if variant=='current_only' else model


def state_hash(state):
    digest=hashlib.sha256()
    for key,value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_experiment(args):
    protocol=getattr(args,'loss_protocol','baseline')
    if args.variant=='range_mlp' and args.kind!='synthetic':
        raise ValueError('Range positive control is restricted to synthetic tests')
    directory=Path(args.manifest).resolve().parent
    manifest=json.loads(Path(args.manifest).read_text())
    if manifest['schema_version']!=1:
        raise ValueError('Unsupported manifest schema')
    cfg=copy.deepcopy(manifest['base_config'])
    training.check_splits(cfg['mos_data_params'])
    if cfg['mos_data_params']['previous_offsets'] != [8] or cfg['mos_augmentation']['mode'] != 'none':
        raise ValueError('This testbed fixes offset 8 and disables augmentation')
    if cfg.get('mos_auxiliary',{}).get('enabled',False) or cfg['mos_train_params'].get('pretrained_path'):
        raise ValueError('Testbed requires no auxiliary task and training from scratch')
    if args.variant=='range_mlp':
        cfg['mos_model_params']=dict(name='history_range_mlp',in_channels=3,num_classes=2,hidden_channels=16)
    else:
        cfg['mos_model_params'].update(VARIANTS[args.variant])
    cfg['history_testbed_loss']=configure_loss_protocol(cfg,protocol,args.kind)
    cfg['mos_train_params'].update(seed=args.seed,batch_size=args.batch_size,
        gradient_accumulation=args.accumulation,amp=False,num_workers=args.workers)
    for key in ('epochs','warmup_epochs','lr_decay_per_epoch'):
        cfg['mos_train_params'].pop(key,None)
    cfg['mos_train_params'].update(max_updates=args.updates,warmup_updates=args.warmup_updates,
        lr_decay_reference_updates=args.decay_updates,lr_decay_factor=.99,
        temporal_usage_tracking=dict(enabled=args.variant in VARIANTS and args.variant!='current_only',every_n_batches=20))
    cfg['mos_log_params'].update(use_tensorboard=False,log_root=str(Path(args.output).parent),
                                 run_name=Path(args.output).name)
    if args.dataset_path:
        cfg['dataset_path']=args.dataset_path
    splits={}
    for split in ('train','val'):
        spec=manifest['splits'][split]
        path=directory/spec['file']
        if file_sha256(path)!=spec['sha256']:
            raise ValueError(f'Manifest hash mismatch: {path}')
        rows=json.loads(path.read_text())
        if len(rows)!=spec['count'] or any(r['offset']!=8 or int(r['history_frame'])!=r['frame_index']-8 for r in rows):
            raise ValueError('Invalid manifest target/history metadata')
        splits[split]=rows
    train_seq={r['sequence'] for r in splits['train']}
    val_seq={r['sequence'] for r in splits['val']}
    if train_seq & val_seq:
        raise ValueError('Manifest train/validation sequence leakage')
    return cfg,manifest,splits


def run(args):
    if args.smoke:
        args.updates,args.eval_every,args.diagnostic_count=2,2,8
        args.synthetic_pairs,args.synthetic_val_pairs=4,4
    if min(args.updates,args.eval_every,args.batch_size,args.accumulation,args.warmup_updates,args.decay_updates)<1 or args.workers<0:
        raise ValueError('Invalid update/batch/schedule settings')
    if args.eval_batch_size<2 or args.diagnostic_count<2:
        raise ValueError('At least two samples per eval batch required')
    if int(os.environ.get('WORLD_SIZE','1'))!=1:
        raise ValueError('This separate testbed supports exactly one GPU/process')
    cfg,manifest,splits=load_experiment(args)
    device=training.setup_device(args.device)
    cfg['history_testbed']=dict(vars(args),schema_version=1,
        manifest_sha256=file_sha256(args.manifest),effective_batch=args.batch_size*args.accumulation,
        metric_domain='projected pixels',
        model_family='range_mlp' if args.variant=='range_mlp' else 'salsanext',
        primary_metric='object_accuracy_and_paired_scene_decisions' if args.kind=='synthetic' else 'moving_iou',
        train_metric_domain='object_pixels' if args.loss_protocol=='balanced_object' else 'full_frame',
        current_only_bn=('no BatchNorm' if args.variant=='range_mlp' else
                         'Current alone' if args.variant=='current_only' else 'Current and History jointly'))
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    (output/'checkpoints').mkdir()
    (output/'evaluation').mkdir()
    (output/'source').mkdir()
    (output/'source/tools').mkdir()
    shutil.copytree(ROOT/'src',output/'source/src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('train_history_testbed.py','prepare_history_testbed.py','summarize_history_testbed.py','train_temporal_mos_e2e.py'):
        shutil.copy2(ROOT/'tools'/name,output/'source/tools'/name)
    for name in ('manifest.json','train.json','val.json'):
        shutil.copy2(Path(args.manifest).parent/name,output/name)
    (output/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    write_json(output/'environment.json',dict(torch=torch.__version__,numpy=np.__version__,
        python=sys.version,gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
        image_sha256=os.environ.get('HISTORY_IMAGE_SHA256'),
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),start=datetime.datetime.now().isoformat()))
    if args.kind=='synthetic':
        train_data=SyntheticHistoryPairs(cfg,args.synthetic_pairs,seed=700)
        val_data=SyntheticHistoryPairs(cfg,args.synthetic_val_pairs,seed=100700)
    else:
        datasets={}
        for split in ('train','val'):
            selected=splits[split][:8] if args.smoke else splits[split]
            seqs=load_sequences(cfg['dataset_path'],cfg['mos_data_params'][split+'_sequences'])
            # Validate fixed source labels before projection, so stale manifests fail clearly.
            root=Path(cfg['dataset_path'])
            for row in selected:
                if file_sha256(root/row['sequence']/'labels'/(row['frame']+'.label'))!=row['label_sha256']:
                    raise ValueError('Selected labels changed since manifest preparation')
            full=TemporalMOSE2EDataset(seqs,cfg,split=split)
            datasets[split]=target_subset(full,selected)
        train_data,val_data=datasets['train'],datasets['val']
    if args.cache_dir:
        cache=Path(args.cache_dir)
        train_data=TensorCache(train_data,cache/'train')
        val_data=TensorCache(val_data,cache/'val')
    train_eval_data=train_data
    if args.loss_protocol=='balanced_object':
        train_data=ObjectSupervision(train_data)
    if len(val_data)%args.eval_batch_size==1:
        raise ValueError('Eval batch size would leave a singleton; choose another size')
    # Cache/projection and DataLoader creation never alter the model/batch RNG.
    training.seed_all(args.seed,True)
    model=build_test_model(cfg,args.variant)
    raw=model.model if isinstance(model,CurrentOnlyReference) else model
    common={k:v for k,v in raw.state_dict().items() if not k.startswith('temporal_skip2.') and k!='temporal.gamma'}
    write_json(output/'initialization.json',dict(common_weights_sha256=state_hash(common),
        all_weights_sha256=state_hash(raw.state_dict()),seed=args.seed,variant=args.variant,
        initialization_group=cfg['history_testbed']['model_family']))
    model=model.to(device)
    optimizer=make_optimizer((p for p in model.parameters() if p.requires_grad),cfg['mos_train_params'])
    # Warmup/decay expressed in updates, wholly independent of subset length.
    scheduler=LMNetWarmup(optimizer,args.decay_updates,args.warmup_updates/args.decay_updates,.99)
    criterion=training.make_criterion(cfg,device)
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    diagnostic=Subset(val_data,diagnostic_indices(len(val_data),args.diagnostic_count,args.kind=='synthetic'))
    if len(diagnostic)%args.eval_batch_size==1:
        raise ValueError('Diagnostic subset would leave a singleton batch')
    started=time.perf_counter()
    training_rows=[]
    for completed in range(0,args.updates,args.eval_every):
        if completed==0:
            result,rows=evaluation(model,diagnostic,cfg,device,args.eval_batch_size,args.workers)
            write_json(output/'evaluation/update-000000.json',result)
        count=min(args.eval_every,args.updates-completed)
        samples=count*args.batch_size*args.accumulation
        sampler=FixedUpdateSampler(len(train_data),samples,args.seed,completed*args.batch_size*args.accumulation)
        train_loader=loader(train_data,args.batch_size,args.workers,device,sampler,args.seed)
        # Paired train probes preserve buffers/RNG; genuine backward hooks measure
        # History gradients at bottleneck and, for B2, at the temporal skip.
        parameter_gradients=FusionParameterGradients(model,args.accumulation)
        try:
            stats=training.run_phase(model,train_loader,criterion,device,optimizer,scaler,
                accumulation=args.accumulation,clip=0.,update_scheduler=scheduler,
                temporal_usage=cfg['mos_train_params']['temporal_usage_tracking'])
        finally:
            parameter_stats=parameter_gradients.finish()
        if stats['optimizer_updates']!=count:
            raise RuntimeError('Did not perform the requested optimizer updates')
        step=completed+count
        with paired_train_state(model):
            result,rows=evaluation(model,diagnostic,cfg,device,args.eval_batch_size,args.workers)
        record=dict(update=step,seen_train_samples=step*args.batch_size*args.accumulation,
            equivalent_subset_epochs=step*args.batch_size*args.accumulation/len(train_data),
            lr_next=optimizer.param_groups[0]['lr'],wall_seconds=time.perf_counter()-started,**stats,
            val_moving_iou=result['full']['moving_iou'],history_utility_iou_difference=result['history_utility_iou_difference'])
        if 'object_metrics' in result['full']:
            record.update(val_object_accuracy=result['full']['object_metrics']['pixel_accuracy'],
                val_object_static_recall=result['full']['object_metrics']['static_recall'],
                val_object_moving_recall=result['full']['object_metrics']['moving_recall'],
                val_pair_both_correct=result['full']['pair_metrics']['both_cases_correct_fraction'],
                val_pair_probability_gap=result['full']['pair_metrics']['mean_motion_probability_gap'],
                history_utility_object_accuracy_difference=result['history_utility_object_accuracy_difference'])
        training_rows.append(record)
        write_json(output/'evaluation'/f'update-{step:06d}.json',result)
        write_json(output/'evaluation'/f'parameter-gradients-{step:06d}.json',parameter_stats)
        write_json(output/'training.json',training_rows)
        with (output/'training.csv').open('w') as handle:
            writer=csv.DictWriter(handle,fieldnames=sorted(set().union(*(r.keys() for r in training_rows))))
            writer.writeheader(); writer.writerows(training_rows)
        # Fixed last checkpoint, no best-of-many selection for the main comparison.
        payload=dict(model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict(),config=cfg,completed_updates=step,
            rng_state=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
        torch.save(payload,output/'checkpoints/last.pt.tmp')
        (output/'checkpoints/last.pt.tmp').replace(output/'checkpoints/last.pt')
        print(f'[update {step}/{args.updates}] val moving IoU={result["full"]["moving_iou"]:.4f}; '
              f'History utility={result["history_utility_iou_difference"]:+.4f}',flush=True)
        if 'val_object_accuracy' in record:
            print(f'  object accuracy={record["val_object_accuracy"]:.4f}; '
                  f'static recall={record["val_object_static_recall"]:.4f}; '
                  f'both paired cases correct={record["val_pair_both_correct"]:.4f}',flush=True)
    # Final paired evaluation on the full fixed validation and a fixed train
    # sample in eval mode to distinguish memorization from held-out improvement.
    result,rows=evaluation(model,val_data,cfg,device,args.eval_batch_size,args.workers,bootstrap=True)
    write_json(output/'evaluation/final.json',result)
    write_json(output/'evaluation/final_per_frame.json',rows)
    train_check=Subset(train_eval_data,list(range(min(64,len(train_eval_data)))))
    train_result,_=evaluation(model,train_check,cfg,device,args.eval_batch_size,args.workers)
    write_json(output/'evaluation/final_train.json',train_result)
    write_json(output/'completion.json',dict(status='COMPLETE',updates=args.updates,
        validation_frames=len(val_data),train_targets=len(train_data),
        wall_seconds=time.perf_counter()-started,final_checkpoint_sha256=file_sha256(output/'checkpoints/last.pt')))
    print(f'[COMPLETE] {output}',flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',default='experiments/history_usage/data_v1/manifest.json')
    p.add_argument('--variant',choices=TEST_VARIANTS,default='B0')
    p.add_argument('--loss-protocol',choices=LOSS_PROTOCOLS,default='baseline')
    p.add_argument('--kind',choices=['real','synthetic'],default='real')
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--dataset-path')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--updates',type=int,default=1000)
    p.add_argument('--eval-every',type=int,default=100)
    p.add_argument('--warmup-updates',type=int,default=100)
    p.add_argument('--decay-updates',type=int,default=1000)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--accumulation',type=int,default=2)
    p.add_argument('--eval-batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--diagnostic-count',type=int,default=64)
    p.add_argument('--cache-dir')
    p.add_argument('--synthetic-pairs',type=int,default=64)
    p.add_argument('--synthetic-val-pairs',type=int,default=16)
    p.add_argument('--smoke',action='store_true',help='2 updates and 8 targets per split; verifies full-resolution memory/backward')
    return p


if __name__=='__main__':
    run(parser().parse_args())
