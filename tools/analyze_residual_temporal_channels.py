#!/usr/bin/env python3
"""Frozen-checkpoint channel attribution and paired descriptive interventions.

No training or parameter updates. Supports this repo's three-class MF-MOS
ResidualStack reference, not raw-frame Siamese models. Residual channels each
encode Current versus one historical scan; they are not raw historical images.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from helper.mfmos_reference import (AuthorResidualDataset, prepare_view,
    reference_module, validate_reference)
from helper.temporal_channel_analysis import iou_from_counts, intervention_names, intervene
from mos_models import build_mos_model


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def model_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def forward(model, x, mask):
    offsets = torch.arange(1, 9, device=x.device).float().expand(len(x), -1)
    return model(x, mask[:, None].expand_as(x).bool(), offsets)


def analyze(args):
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = copy.deepcopy(saved['config'])
    cfg['dataset_path'] = str(args.dataset_root)
    validate_reference(cfg)
    model = build_mos_model(cfg).to(device).eval()
    model.load_state_dict(saved['model_state_dict'], strict=True)
    model.requires_grad_(False)
    initial_hash = model_hash(model)
    # Validate/alias only the held-out sequences; never write dataset files.
    view_cfg = copy.deepcopy(cfg)
    view_cfg['mos_data_params']['train_sequences'] = []
    prepare_view(view_cfg, output/'dataset_view')
    dataset = AuthorResidualDataset(cfg, output/'dataset_view', 'val', pointwise=True)
    indices = [i for i, (_, frame) in dataset.raw.index_mapping.items() if frame >= args.min_frame]
    if args.max_frames and len(indices) > args.max_frames:
        # Fixed consecutive window, avoiding artificial independence/gaps.
        indices = indices[:args.max_frames]
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == 'cuda')
    names = intervention_names()
    params = dict(knn=5, search=5, sigma=1., cutoff=1.)
    knn = reference_module('knn').KNN(params, 3).to(device)
    manifest = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=sha(args.checkpoint),
        epoch=saved['epoch'], training_spatial_augmentation=cfg['mfmos_reference']['spatial_augmentation'],
        architecture='our three-class mfmos_motion ResidualStack; 8 fixed offsets 1..8',
        torch=str(torch.__version__), numpy=np.__version__, device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        seed=args.seed, frames=len(indices), min_frame=args.min_frame,
        conditions=names, knn=params, model_hash_before=initial_hash,
        parameter_updates=0, current_mask_unchanged=True,
        sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),
            ROOT/'src/helper/temporal_channel_analysis.py', ROOT/'src/helper/mfmos_reference.py']},
        gradient_target='mean(logit_moving-logit_static) on GT moving projected pixels; skip frames without moving pixels',
        attribution='sum |input*gradient| by residual channel; signed sum equals diagnostic gate derivative at gate=1',
        scope='Within-checkpoint, baseline-dependent sensitivity on sequence 08; no additive causal percentages, independent-drive or training-seed inference',
        uncertainty='Descriptive results only; bootstrap explicitly excluded by user; no CIs or p-values',
        references=['https://proceedings.mlr.press/v70/sundararajan17a.html',
            'https://papers.neurips.cc/paper_files/paper/2020/hash/47a3893cc405396a5c30d91320572d6d-Abstract.html',
            'https://aclanthology.org/N19-1357/'])
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    fieldnames=['sequence','frame','condition','tp','fp','fn','tn',
                'probability_l1_valid','probability_l1_moving','valid_projected','moving_projected']
    gradient_fields=['sequence','frame','moving_projected','margin_score'] + [
        f'{kind}_{k}' for kind in ('grad_abs','grad_input_abs','gate_signed') for k in range(1,9)]
    started = time.monotonic()
    with (output/'per_frame.csv').open('w') as handle, (output/'gradients.csv').open('w') as gh:
        writer=csv.DictWriter(handle, fieldnames=fieldnames); writer.writeheader()
        gw=csv.DictWriter(gh, fieldnames=gradient_fields); gw.writeheader()
        for index, batch in enumerate(loader):
            x=batch['x'].to(device, non_blocking=True)
            mask=batch['mask'].to(device, non_blocking=True).bool()
            target=batch['target'].to(device, non_blocking=True)
            moving=target[0]==2; valid=target[0]!=0
            n=int(batch['npoints'][0])
            truth=batch['point_target'][0,:n].to(device)
            gt_valid=truth!=0
            pr=batch['projected_range'][0].to(device)
            ur=batch['point_range'][0,:n].to(device)
            px=batch['px'][0,:n].to(device); py=batch['py'][0,:n].to(device)
            seq=batch['sequence'][0]; frame=int(Path(batch['filename'][0]).stem)
            baseline_probability=None
            with torch.no_grad():
                for start in range(0, len(names), args.condition_batch):
                    subset=names[start:start+args.condition_batch]
                    variants=torch.cat([intervene(x,name) for name in subset])
                    logits=forward(model,variants,mask.expand(len(subset),-1,-1))
                    probabilities=logits.softmax(1)[:,2]
                    if baseline_probability is None:
                        baseline_probability=probabilities[0].clone()
                    statistics=[]
                    for j,name in enumerate(subset):
                        pred=knn(pr,ur,logits[j].argmax(0),px,py)
                        if ((pred!=1)&(pred!=2)).any():
                            raise ValueError('Original KNN returned ignore/invalid class')
                        tp=((pred==2)&(truth==2)&gt_valid).sum()
                        fp=((pred==2)&(truth==1)&gt_valid).sum()
                        fn=((pred==1)&(truth==2)&gt_valid).sum()
                        tn=((pred==1)&(truth==1)&gt_valid).sum()
                        diff=(probabilities[j]-baseline_probability).abs()
                        statistics.append(torch.stack([tp,fp,fn,tn,
                            diff[valid].mean(),diff[moving].mean() if moving.any() else diff.new_tensor(float('nan')),
                            valid.sum(),moving.sum()]).double())
                    for name,values in zip(subset,torch.stack(statistics).cpu().tolist()):
                        writer.writerow(dict(zip(fieldnames,[seq,frame,name,*values])))
            if moving.any():
                gx=x.detach().requires_grad_(True)
                logits=forward(model,gx,mask)
                score=(logits[0,2]-logits[0,1])[moving].mean()
                gradient=torch.autograd.grad(score,gx)[0]
                product=gx.detach()*gradient
                attrs=torch.cat([gradient.abs().mean((0,2,3)),product.abs().sum((0,2,3)),
                                 product.sum((0,2,3))]).cpu().tolist()
                gw.writerow(dict(zip(gradient_fields,[seq,frame,int(moving.sum()),float(score.detach()),*attrs])))
            else:
                gw.writerow(dict(zip(gradient_fields,[seq,frame,0,float('nan'),*([float('nan')]*24)])))
            if index==0 or (index+1)%100==0:
                handle.flush(); gh.flush()
                print(f'[temporal-channel] {index+1}/{len(indices)} frames; {len(names)} interventions; '
                      f'{time.monotonic()-started:.1f}s',flush=True)
    final_hash=model_hash(model)
    if final_hash!=initial_hash:
        raise ValueError('Model state changed during attribution')
    manifest.update(model_hash_after=final_hash, inference_seconds=time.monotonic()-started,
                    inference_complete=True)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    summarize(output)


def summarize(output):
    names=intervention_names()
    rows=list(csv.DictReader((output/'per_frame.csv').open()))
    gradient_rows=list(csv.DictReader((output/'gradients.csv').open()))
    frame_keys=sorted({(r['sequence'],int(r['frame'])) for r in rows})
    lookup={k:i for i,k in enumerate(frame_keys)}
    counts=np.full((len(frame_keys),len(names),4),-1,dtype=np.int64)
    probability_changes=np.full((len(frame_keys),len(names)),np.nan)
    for r in rows:
        i=lookup[(r['sequence'],int(r['frame']))];j=names.index(r['condition'])
        if (counts[i,j]>=0).any():
            raise ValueError('Duplicate frame/condition')
        counts[i,j]=[int(float(r[k])) for k in ('tp','fp','fn','tn')]
        probability_changes[i,j]=float(r['probability_l1_valid'])
    if (counts<0).any():
        raise ValueError('Incomplete paired evaluation')
    if not np.all(counts.sum(2)==counts.sum(2)[:,:1]):
        raise ValueError('Different GT point coverage between interventions')
    attrs=np.full((len(frame_keys),8),np.nan)
    signed=np.full_like(attrs,np.nan)
    for r in gradient_rows:
        i=lookup[(r['sequence'],int(r['frame']))]
        attrs[i]=[float(r[f'grad_input_abs_{k}']) for k in range(1,9)]
        signed[i]=[float(r[f'gate_signed_{k}']) for k in range(1,9)]
    totals=counts.sum(0)
    ious=iou_from_counts(totals)
    conditions={}
    for i,name in enumerate(names):
        tp,fp,fn,tn=totals[i]
        conditions[name]=dict(moving_iou=float(ious[i]),iou_drop_pp=float(100*(ious[0]-ious[i])),
            precision=float(tp/max(tp+fp,1)),recall=float(tp/max(tp+fn,1)),
            counts=dict(zip(['tp','fp','fn','tn'],map(int,totals[i]))),
            mean_frame_probability_l1=float(np.nanmean(probability_changes[:,i])))
    a=np.nansum(attrs,axis=0)
    result=dict(frames=len(frame_keys),frame_range=[list(frame_keys[0]),list(frame_keys[-1])],
        conditions=conditions,gradient_frames_with_moving=int(np.isfinite(attrs).all(1).sum()),
        gradient_x_input=dict(absolute_sum=a.tolist(),
            share=(a/a.sum()).tolist() if a.sum() else [None]*8,
            mean_absolute_per_frame=np.nanmean(attrs,axis=0).tolist(),
            mean_signed_gate_derivative=np.nanmean(signed,axis=0).tolist()),
        uncertainty='No bootstrap, confidence intervals or p-values; descriptive fixed-checkpoint results',
        interpretation='IoU effects depend on replacement and are not additive; normalized attributions are sensitivity shares, not performance shares')
    (output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    fields=['condition','moving_iou_percent','iou_drop_pp','precision','recall','mean_frame_probability_l1']
    with (output/'summary.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for name,r in conditions.items():
            writer.writerow(dict(zip(fields,[name,100*r['moving_iou'],r['iou_drop_pp'],r['precision'],r['recall'],r['mean_frame_probability_l1']])))
    plot(result,output)
    print('[temporal-channel] COMPLETE '+str(output),flush=True)
    print(json.dumps(conditions,indent=2),flush=True)


def plot(result,output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for prefix,label,offset in [('drop','Zero replacement',-.12),('neighbor','Neighbor replacement',.12)]:
        y=[result['conditions'][f'{prefix}_{k}']['iou_drop_pp'] for k in range(1,9)]
        axes[0].bar(np.arange(1,9)+offset,y,width=.24,label=label)
    axes[0].axhline(0,color='black',lw=.7)
    axes[0].set(xlabel='Residual lag (frames)',ylabel='Full minus perturbed Moving Point-IoU (pp)',
                title='Observed performance dependency',xticks=range(1,9))
    axes[0].legend()
    axes[1].bar(range(1,9),100*np.array(result['gradient_x_input']['share']),color='steelblue')
    axes[1].set(xlabel='Residual lag (frames)',ylabel='Share of absolute Gradient x Input (%)',
                title='Local sensitivity of GT-moving logit margin',xticks=range(1,9))
    fig.suptitle('Fixed checkpoint; sequence 08; descriptive results; no bootstrap or retraining')
    for suffix in ('png','pdf'):
        fig.savefig(output/f'temporal_channel_importance.{suffix}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--dataset-root',type=Path,default=Path('/hpc/SemanticKitti/dataset/sequences'))
    p.add_argument('--device',default='cuda')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--condition-batch',type=int,default=4)
    p.add_argument('--min-frame',type=int,default=8)
    p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--seed',type=int,default=20261125)
    p.add_argument('--summarize-only',action='store_true')
    args=p.parse_args()
    if args.summarize_only:
        summarize(args.output_dir)
    else:
        if args.checkpoint is None or args.condition_batch<1 or args.min_frame<8:
            p.error('Need --checkpoint, positive condition batch and --min-frame >= 8')
        analyze(args)
