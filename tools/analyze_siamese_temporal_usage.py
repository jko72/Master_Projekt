#!/usr/bin/env python3
"""Paired frame/path interventions and Gradient x Input for Siamese CA.

Same preprocessing and binary point KNN as its archived benchmark. No training,
bootstrap, uncertainty intervals, changes to checkpoint or model source.
"""
from __future__ import annotations
import argparse
import copy
import csv
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]
from analyze_residual_temporal_channels import sha, model_hash
from evaluate_mos_benchmark import temporal_input, load_poses, online_lmnet_pixel_target, temporal_gamma_metadata
from helper.mos_benchmark_eval import read_scan, read_point_gt, point_counts
from helper.mos_point_projection import ProjectionConfig
from helper.mos_knn_postprocess import knn_unproject_prediction
from helper.siamese_temporal_analysis import (RAW_CONDITIONS, FEATURE_CONDITIONS, CONDITIONS,
    frame_intervention, many_point_predictions)
from helper.temporal_channel_analysis import iou_from_counts
from helper.mos_input import temporal_channel_names
from mos_models import build_mos_model

EXPECTED_SHA = '465a77d94a4e167589039513f9621ab0ec6889904517d17b5de8724f33071952'


class PairedScans(Dataset):
    def __init__(self, cfg, root, max_frames=0):
        self.cfg, self.root = cfg, Path(root)
        self.scans = sorted((self.root/'08/velodyne').glob('*.bin'))
        self.poses = load_poses(self.root/'08',len(self.scans))
        self.length = min(max_frames,len(self.scans)) if max_frames else len(self.scans)
        if len(self.scans)<17:
            raise ValueError('Need enough complete-history scans for unrelated donors')

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        inputs, _, ranges = temporal_input(self.scans,i,self.poses,self.cfg,'strict',True,True)
        # Fixed cyclic shift over complete-history frames, independent of GT.
        n = len(self.scans)-8
        donor = 8+((max(i,8)-8+n//2)%n)
        donor_inputs, _ = temporal_input(self.scans,donor,self.poses,self.cfg,'strict',True)
        points = read_scan(self.scans[i])
        target = read_point_gt(self.root/'08/labels'/f'{self.scans[i].stem}.label',len(points))
        pixel = online_lmnet_pixel_target(points,target,self.cfg)
        return dict(x=inputs[0][0], valid=inputs[1][0], dt=inputs[2][0], frame=i,
            donor=donor, donor_x=donor_inputs[0][0,0], donor_valid=donor_inputs[1][0,0],
            points=points, point_target=target, target=pixel, projected_range=ranges)


def metrics(pred,target):
    c=point_counts(pred,target)
    return [c[k] for k in ('tp_moving','fp_moving','fn_moving','tn_static')]


def analyze(args):
    args.output_dir.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False
    digest=sha(args.checkpoint)
    expected_digest=getattr(args,'expected_checkpoint_sha256',None) or EXPECTED_SHA
    if not args.allow_other_checkpoint and digest!=expected_digest:
        raise ValueError('Checkpoint differs from the pinned reference SHA256')
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    cfg=copy.deepcopy(saved['config'])
    if (cfg['mos_model_params']['name']!='salsanext_temporal_e2e'
            or cfg['mos_data_params']['previous_offsets']!=[8]
            or cfg['mos_data_params']['input_mode'] not in {'range','range_xyz_intensity'}):
        raise ValueError('Expected Current/History range or XYZRI at offset 8')
    feature_names=temporal_channel_names(cfg['mos_data_params']['input_mode'])
    if cfg['mos_model_params']['in_channels']!=len(feature_names):
        raise ValueError('Checkpoint channel count does not match its input mode')
    device=torch.device(args.device)
    model=build_mos_model(cfg).to(device).eval()
    model.load_state_dict(saved['model_state_dict'],strict=True); model.requires_grad_(False)
    if model.temporal_fusion!='cross_attention' or model.auxiliary_task is not None or model.semantic_fusion!='none':
        raise ValueError('Expected reference CA with no auxiliary task or semantic gate')
    initial=model_hash(model)
    mp=cfg['model_params']
    projection=ProjectionConfig(mp['grid_height'],mp['grid_width'],mp['FOV_UP'],mp['FOV_DOWN'],
        min_range=0.,max_range=None,filter_max_before_projection=True,projection_mode='lmnet')
    data=PairedScans(cfg,args.dataset_root,args.max_frames)
    loader=DataLoader(data,batch_size=1,shuffle=False,num_workers=args.workers,pin_memory=device.type=='cuda')
    manifest=dict(checkpoint=str(args.checkpoint),checkpoint_sha256=digest,checkpoint_epoch=saved['epoch'],
        training_job=cfg.get('run_metadata',{}).get('slurm_job_id'), architecture='Siamese Current/History with bottleneck Cross Attention',
        frame_order=['history_t_minus_8','current_t'],input_features=feature_names,
        input_mode=cfg['mos_data_params']['input_mode'],
        input_normalization='checkpoint paper_normalization',torch=str(torch.__version__),numpy=np.__version__,
        gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        frames=len(data),primary_min_frame=8,baseline_includes_missing_history_frames=True,
        conditions=list(CONDITIONS),knn=dict(knn=5,search=5,sigma=1.,cutoff=1.,chunk_size=32768),
        gamma=temporal_gamma_metadata(model),seed=args.seed,model_hash_before=initial,
        parameter_updates=0,bootstrap_performed=False,
        gradient_target='mean moving-minus-static logit margin on GT-moving current pixels; inference eval mode',
        attribution='absolute sum input*gradient, by frame and physical feature; normalized sensitivity shares, not performance fractions',
        frame_masks='Current occupancy/point GT never changed; historical occupancy changes only for explicit masking/replacement',
        unrelated_history='Deterministic half-sequence circular shift among complete-history frames, using donor historical scan aligned to donor current pose',
        zero_baseline='Zero normalized features, not necessarily a physical zero range image',
        scope='Descriptive within-checkpoint dependency on the sole available historical lag; no independent-drive or training-seed uncertainty',
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/helper/siamese_temporal_analysis.py',
            ROOT/'tools/evaluate_mos_benchmark.py',ROOT/'src/mos_models/salsanext_temporal_e2e.py',ROOT/'src/helper/mos_knn_postprocess.py']})
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    fields=['frame','condition','tp','fp','fn','tn','probability_l1_valid','probability_l1_moving','donor_frame']
    gf=['frame','moving_pixels','margin_score']+[f'{kind}_{t}_{c}' for kind in ('grad_abs','grad_input_abs','gate_signed')
        for t in ('history','current') for c in feature_names]
    gf += ['bottleneck_history_gxa','bottleneck_current_gxa']+[f'current_skip{k}_gxa' for k in range(4)]
    started=time.monotonic();checked=False
    with (args.output_dir/'per_frame.csv').open('w') as fh,(args.output_dir/'gradients.csv').open('w') as gh:
        writer=csv.DictWriter(fh,fieldnames=fields);writer.writeheader()
        gw=csv.DictWriter(gh,fieldnames=gf);gw.writeheader()
        for batch in loader:
            i=int(batch['frame'][0]);x=batch['x'].to(device);valid=batch['valid'].to(device);dt=batch['dt'].to(device)
            target=batch['target'][0].to(device); moving=target==1; labeled=target!=-1
            points=batch['points'][0].numpy();truth=batch['point_target'][0].numpy();ranges=batch['projected_range'][0].numpy()
            modes=list(CONDITIONS) if i>=8 else ['full']
            predictions=[];probabilities=[];bank=None
            with torch.no_grad():
                # Batch=1 preserves the historical evaluation's numerical setup.
                for name in modes:
                    if name in RAW_CONDITIONS:
                        y,m=frame_intervention(x,valid,name,batch['donor_x'].to(device),batch['donor_valid'].to(device))
                        if name=='full':
                            logits,bank=model(y,m,dt,return_feature_bank=True)
                            if not checked:
                                torch.testing.assert_close(logits,model.feature_usage_probe(bank,'full'),rtol=0,atol=0)
                        else:
                            logits=model(y,m,dt)
                    else:
                        probe={'bypass_temporal':'bypass_temporal','feature_mask_history':'mask_history',
                               'feature_mask_current':'mask_current'}[name]
                        logits=model.feature_usage_probe(bank,probe)
                    probability=logits.softmax(1)[0,1]
                    predictions.append((probability>.5).cpu().numpy().astype(np.uint8))
                    probabilities.append(probability)
                point_pred,usable=many_point_predictions(np.stack(predictions),ranges,points,projection,device)
                if not checked:
                    reference,_=knn_unproject_prediction(predictions[0],ranges,points,projection,device=device)
                    if not np.array_equal(reference,point_pred[0]):
                        raise ValueError('Vectorized KNN does not match original benchmark')
                    checked=True
                for j,name in enumerate(modes):
                    diff=(probabilities[j]-probabilities[0]).abs()
                    writer.writerow(dict(zip(fields,[i,name,*metrics(point_pred[j],truth),
                        float(diff[labeled].mean()),float(diff[moving].mean()) if moving.any() else float('nan'),int(batch['donor'][0])])))
            if i>=8 and moving.any():
                gx=x.detach().requires_grad_(True)
                logits,graph=model(gx,valid,dt,return_feature_bank=True)
                score=(logits[0,1]-logits[0,0])[moving].mean()
                tensors=[gx,graph['encoded'],*graph['current_skips']]
                grads=torch.autograd.grad(score,tensors)
                product=gx.detach()*grads[0]
                attr=torch.cat([grads[0].abs().mean((0,3,4)).flatten(),product.abs().sum((0,3,4)).flatten(),
                                product.sum((0,3,4)).flatten()]).cpu().tolist()
                bottleneck=(graph['encoded'].detach()*grads[1]).abs().sum((0,2,3,4)).cpu().tolist()
                skips=[float((s.detach()*g).abs().sum()) for s,g in zip(graph['current_skips'],grads[2:])]
                gw.writerow(dict(zip(gf,[i,int(moving.sum()),float(score.detach()),*attr,*bottleneck,*skips])))
            elif i>=8:
                gw.writerow(dict(zip(gf,[i,0,float('nan'),*([float('nan')]*(len(gf)-3))])))
            if i==0 or (i+1)%100==0:
                fh.flush();gh.flush()
                print(f'[siamese-usage] {i+1}/{len(data)} frames; {time.monotonic()-started:.1f}s',flush=True)
    final=model_hash(model)
    if final!=initial:
        raise ValueError('Model weights or buffers changed')
    manifest.update(model_hash_after=final,inference_complete=True,inference_seconds=time.monotonic()-started,
                    knn_matches_original=True,feature_probe_matches_original=True)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    summarize(args.output_dir)


def summarize(output):
    manifest=json.loads((output/'manifest.json').read_text())
    feature_names=manifest['input_features']
    rows=list(csv.DictReader((output/'per_frame.csv').open()))
    gradients=list(csv.DictReader((output/'gradients.csv').open()))
    frames=sorted({int(r['frame']) for r in rows if int(r['frame'])>=8})
    matrix=np.full((len(frames),len(CONDITIONS),4),-1,dtype=np.int64)
    lookup={f:i for i,f in enumerate(frames)}
    all_full=np.zeros(4,np.int64)
    changes={name:[] for name in CONDITIONS}
    for r in rows:
        c=np.array([int(r[k]) for k in ('tp','fp','fn','tn')])
        if r['condition']=='full':all_full+=c
        f=int(r['frame'])
        if f<8:continue
        i,j=lookup[f],CONDITIONS.index(r['condition'])
        if (matrix[i,j]>=0).any():raise ValueError('Duplicate pair')
        matrix[i,j]=c
        changes[r['condition']].append(float(r['probability_l1_valid']))
    if (matrix<0).any():raise ValueError('Incomplete evaluation')
    if not np.all(matrix.sum(2)==matrix.sum(2)[:,:1]):raise ValueError('GT coverage changed')
    totals=matrix.sum(0);ious=iou_from_counts(totals)
    conditions={name:dict(moving_iou=float(ious[j]),iou_drop_pp=float(100*(ious[0]-ious[j])),
        counts=dict(zip(['tp','fp','fn','tn'],map(int,totals[j]))),
        precision=float(totals[j,0]/max(totals[j,0]+totals[j,1],1)),
        recall=float(totals[j,0]/max(totals[j,0]+totals[j,2],1)),
        mean_frame_probability_l1=float(np.mean(changes[name]))) for j,name in enumerate(CONDITIONS)}
    active=[r for r in gradients if int(r['moving_pixels'])>0]
    attr=np.array([[float(r[f'grad_input_abs_{t}_{c}']) for t in ('history','current') for c in feature_names] for r in active])
    if not np.isfinite(attr).all() or not len(active):raise ValueError('Invalid gradient results')
    a=attr.sum(0).reshape(2,len(feature_names))
    b=np.array([[float(r[f'bottleneck_{t}_gxa']) for t in ('history','current')] for r in active]).sum(0)
    result=dict(training_job=manifest.get('training_job'),checkpoint_epoch=manifest.get('checkpoint_epoch'),
        input_mode=manifest.get('input_mode'),
        frames=len(frames),frame_range=[min(frames),max(frames)],conditions=conditions,
        baseline_all_frames=dict(frames=sum(r['condition']=='full' for r in rows),
            moving_iou=float(iou_from_counts(all_full)),counts=all_full.tolist()),
        gradient_frames_with_moving=len(active),gradient_x_input=dict(frame_order=['history_t_minus_8','current_t'],
            feature_order=feature_names,absolute_sum=a.tolist(),
            frame_share=(a.sum(1)/a.sum()).tolist(),frame_feature_share=(a/a.sum()).tolist(),
            bottleneck_frame_share=(b/b.sum()).tolist(),bottleneck_absolute_sum=b.tolist()),
        bootstrap_performed=False,interpretation='Local sensitivity shares are not fractions of performance; intervention effects are descriptive and replacement dependent')
    (output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    fields=['condition','moving_iou_percent','iou_drop_pp','precision','recall','mean_frame_probability_l1']
    with (output/'summary.csv').open('w') as fh:
        w=csv.DictWriter(fh,fieldnames=fields);w.writeheader()
        for name,r in conditions.items():w.writerow(dict(zip(fields,[name,100*r['moving_iou'],r['iou_drop_pp'],r['precision'],r['recall'],r['mean_frame_probability_l1']])))
    plot(result,output)
    print('[siamese-usage] COMPLETE '+str(output),flush=True)
    print(json.dumps(result,indent=2),flush=True)


def plot(result,output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    names=list(CONDITIONS)
    axes[0].barh(range(len(names)),[100*result['conditions'][n]['moving_iou'] for n in names])
    axes[0].set(yticks=range(len(names)),yticklabels=names,xlabel='Moving Point-IoU (%)',title='Paired interventions')
    axes[0].invert_yaxis()
    for ax,key,title in zip(axes[1:],['frame_share','bottleneck_frame_share'],['Input Gradient x Input','Bottleneck Gradient x Activation']):
        a=100*np.array(result['gradient_x_input'][key])
        ax.bar(['History t-8','Current'],np.maximum(a,1e-12),color=['#e58c31','#2378af'])
        ax.set(yscale='log',ylabel='Absolute sensitivity share (%)',title=title)
        for i,v in enumerate(a):ax.text(i,max(v,1e-12)*1.3,f'{v:.5g}%',ha='center')
    fig.suptitle(f"Job {result.get('training_job')}, epoch {result.get('checkpoint_epoch')}; "
                 'sequence 08, complete history; no retraining or bootstrap')
    for suffix in ('png','pdf'):fig.savefig(output/f'siamese_temporal_usage.{suffix}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--dataset-root',type=Path,default=Path('/hpc/SemanticKitti/dataset/sequences'))
    p.add_argument('--device',default='cuda')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--seed',type=int,default=20261125)
    p.add_argument('--allow-other-checkpoint',action='store_true')
    p.add_argument('--expected-checkpoint-sha256',help='Pin a different confirmed checkpoint; default is job 9196')
    p.add_argument('--summarize-only',action='store_true')
    args=p.parse_args()
    if args.summarize_only:summarize(args.output_dir)
    elif args.checkpoint is None:p.error('Need --checkpoint')
    else:analyze(args)
