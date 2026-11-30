"""Small, fixed temporal experiments. Target selection never trims scan history."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, Subset

from helper.mos_input import normalization, normalize_feature_tensor

VARIANTS = {
    'B0': dict(gamma_init=.001, temporal_skip2=False),
    'B1': dict(gamma_init=.1, temporal_skip2=False),
    'B2': dict(gamma_init=.1, temporal_skip2=True),
    'current_only': dict(gamma_init=.001, temporal_skip2=False),
}
EVAL_MODES = ('full', 'mask_history', 'copy_current', 'bypass_temporal', 'shuffle_history')
LOSS_PROTOCOLS = ('baseline', 'balanced_full', 'balanced_object')
TEST_VARIANTS = tuple(VARIANTS) + ('range_mlp',)


def configure_loss_protocol(cfg, protocol, kind):
    """Opt-in diagnostic objectives; the original full-frame loss is unchanged."""
    if protocol not in LOSS_PROTOCOLS:
        raise ValueError('Unknown History-test loss protocol')
    if kind != 'synthetic' and protocol != 'baseline':
        raise ValueError('New loss protocols are restricted to synthetic controls')
    if protocol != 'baseline':
        cfg['mos_train_params'].update(static_class_weight=1., moving_class_weight=1.)
    return dict(name=protocol, class_weights=[cfg['mos_train_params'][k] for k in
        ('static_class_weight','moving_class_weight')],
        supervision_region='object' if protocol=='balanced_object' else 'full_frame',
        loss='same CE + Lovasz as baseline; only class weights / supervision region change')


def supervision_target(target, meta, protocol):
    """Mask both CE and Lovasz via the established ignore_index=-1 contract."""
    if protocol == 'balanced_object':
        if 'object_mask' not in meta or meta['object_mask'].shape != target.shape:
            raise ValueError('Object supervision requires a matching synthetic object mask')
        mask=meta['object_mask'].to(device=target.device,dtype=torch.bool)
        if not mask.any():
            raise ValueError('Object supervision mask is empty')
        return target.masked_fill(~mask,-1)
    if protocol not in LOSS_PROTOCOLS:
        raise ValueError('Unknown History-test loss protocol')
    return target


class ObjectSupervision(Dataset):
    """Only training targets change. Inputs and evaluation scenes stay intact."""
    def __init__(self,dataset):
        self.dataset=dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self,index):
        x,valid,dt,target,meta=self.dataset[index]
        return x,valid,dt,supervision_target(target,meta,'balanced_object'),meta


class RangeComparisonHead(torch.nn.Module):
    """Trainable positive control on Current/past range and absolute difference.

    Three 1x1 convolutions, no BatchNorm/dropout. Never receives an object mask,
    motion labels or scene identifiers. Every scene is predicted pixel-wise.
    Missing History gives a zero difference and Current as fallback past range.
    """
    def __init__(self,hidden=16):
        super().__init__()
        self.head=torch.nn.Sequential(torch.nn.Conv2d(3,hidden,1),torch.nn.ReLU(),
            torch.nn.Conv2d(hidden,hidden,1),torch.nn.ReLU(),torch.nn.Conv2d(hidden,2,1))

    def _predict(self,current,past,history_valid):
        past=torch.where(history_valid,past,current)
        return self.head(torch.stack((current,past,(current-past).abs()),dim=1))

    def forward(self,x,valid,dt,return_feature_bank=False):
        if x.ndim!=5 or x.shape[1]!=2 or x.shape[2]!=5:
            raise ValueError('Range positive control requires one XYZRI History and Current')
        if valid.shape!=x.shape[:2]+x.shape[-2:]:
            raise ValueError('Range positive control validity shape mismatch')
        output=self._predict(x[:,-1,3],x[:,0,3],valid[:,0].bool())
        return (output,dict(x=x.detach(),valid=valid.detach())) if return_feature_bank else output

    def feature_usage_probe(self,bank,mode,permutation=None):
        x,valid=bank['x'],bank['valid']
        current,past,hv=x[:,-1,3],x[:,0,3],valid[:,0].bool()
        if mode=='mask_history':
            hv=torch.zeros_like(hv)
        elif mode in ('copy_current','bypass_temporal'):
            past,hv=current,valid[:,-1].bool()
        elif mode=='shuffle_history':
            if permutation is None or sorted(permutation.tolist())!=list(range(len(x))):
                raise ValueError('shuffle_history needs a batch permutation')
            past,hv=past[permutation],hv[permutation]
        elif mode!='full':
            raise ValueError('Unknown positive-control intervention')
        return self._predict(current,past,hv)


def synthetic_pair_statistics(rows,mode):
    """Scene decisions use mean object p(moving)>0.5, ties predict static.

    Both cases of a pair must be present and correct to count as pair success.
    Labels and masks enter this evaluator only, never the model input.
    """
    pairs={}
    for row in rows:
        if 'object_target_class' not in row:
            return None
        key=(row['sequence'],row['frame'])
        cases=pairs.setdefault(key,{})
        target=row['object_target_class']
        if target in cases:
            raise ValueError('Duplicate case in synthetic scene pair')
        cases[target]=row[mode+'_object']['mean_moving_probability']
    if any(set(v)!={0,1} for v in pairs.values()):
        raise ValueError('Synthetic evaluation must contain complete scene pairs')
    correct=[p[0]<=.5 and p[1]>.5 for p in pairs.values()]
    return dict(scene_pairs=len(pairs),both_cases_correct=sum(correct),
        both_cases_correct_fraction=float(np.mean(correct)),
        mean_motion_probability_gap=float(np.mean([p[1]-p[0] for p in pairs.values()])),
        static_object_mean_probability=float(np.mean([p[0] for p in pairs.values()])),
        moving_object_mean_probability=float(np.mean([p[1] for p in pairs.values()])),
        decision_rule='mean object p(moving)>0.5; both cases must be correct')


def paired_object_accuracy_bootstrap(rows,repeats=1000,seed=99):
    """Conditional interval, resampling whole synthetic scene pairs."""
    scenes={}
    for row in rows:
        value=scenes.setdefault((row['sequence'],row['frame']),np.zeros(3))
        value += [row['full_object']['correct'],row['mask_history_object']['correct'],
                  row['full_object']['valid_pixels']]
    blocks=np.stack(list(scenes.values()))
    rng=np.random.default_rng(seed)
    samples=blocks[rng.integers(len(blocks),size=(repeats,len(blocks)))].sum(1)
    differences=(samples[:,0]-samples[:,1])/samples[:,2]
    total=blocks.sum(0)
    return dict(accuracy_difference=float((total[0]-total[1])/total[2]),
        conditional_95_interval=np.quantile(differences,[.025,.975]).tolist(),
        scene_pairs=len(blocks),repeats=repeats)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def target_subset(dataset, rows):
    lookup = {(s['seq_id'], s['frame_stem']): i for i, s in enumerate(dataset.samples)}
    keys = [(r['sequence'], r['frame']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate manifest targets')
    if any(k not in lookup for k in keys):
        raise ValueError('Manifest target missing from original dataset')
    # Subset applies only to targets. sequence_map keeps all original paths/poses.
    return Subset(dataset, [lookup[k] for k in keys])


class FixedUpdateSampler(Sampler):
    """Independent permutations, with explicit offset for chunked training/resume.

    DataLoader and all variants receive precisely the same sample order. There
    is no dependence on model RNG, DataLoader prefetch or artificial epochs.
    """
    def __init__(self, size, count, seed, offset=0):
        if size < 1 or count < 1 or offset < 0:
            raise ValueError('Invalid sampler dimensions')
        self.size, self.count, self.seed, self.offset = size, count, seed, offset

    def __iter__(self):
        cycle, within = divmod(self.offset, self.size)
        remaining = self.count
        while remaining:
            order = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed+cycle)).tolist()
            take = min(remaining, self.size-within)
            yield from order[within:within+take]
            remaining -= take
            within = 0
            cycle += 1

    def __len__(self):
        return self.count


class FusionParameterGradients:
    """Sample real backward gradients without modifying them or retaining graphs."""
    def __init__(self,model,accumulation=1,period=20):
        self.handles=[]
        self.sums={}
        self.calls={}
        for name,parameter in model.named_parameters():
            if not name.startswith(('temporal.','temporal_skip2.')):
                continue
            self.calls[name]=0
            self.sums[name]=torch.zeros(3,device=parameter.device,dtype=torch.float64)
            def collect(gradient,name=name):
                call=self.calls[name]
                self.calls[name]+=1
                if call%period==0:
                    g=gradient.detach().float()*accumulation
                    self.sums[name]+=torch.stack((g.square().double().sum(),
                        torch.tensor(g.numel(),device=g.device,dtype=torch.float64),
                        torch.tensor(1.,device=g.device,dtype=torch.float64)))
            self.handles.append(parameter.register_hook(collect))

    def finish(self):
        for handle in self.handles:
            handle.remove()
        return {name:dict(grad_rms=float((value[0]/value[1].clamp_min(1)).sqrt()),
            sampled_backward_calls=int(value[2])) for name,value in self.sums.items()}


class TensorCache(Dataset):
    """Job-local projected tensors, written once before any model is trained."""
    def __init__(self, dataset, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.size = len(dataset)
        for i in range(self.size):
            sample = dataset[i]
            x, valid, dt, y, _ = sample
            if not torch.isfinite(x).all() or not (y != -1).any():
                raise ValueError(f'Invalid cached sample {i}')
            if not valid[:-1].any():
                raise ValueError(f'History missing for selected target {i}')
            torch.save(sample, self.directory/f'{i:06d}.pt')
            if i % 64 == 0 or i+1 == self.size:
                print(f'[cache] {self.directory.name}: {i+1}/{self.size}', flush=True)

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return torch.load(self.directory/f'{index:06d}.pt', map_location='cpu', weights_only=False)


class SyntheticHistoryPairs(Dataset):
    """Controlled ray-range scenes with stationary and displaced past objects.

    Each scene has two exactly identical Current tensors. Only past geometry
    and Current-object motion labels differ. Identity ego pose is intentional.
    Both classes retain identical Current occupancy, reflectance and metadata.
    This technical learning test is not a simulation of SemanticKITTI diversity.
    """
    def __init__(self, cfg, pairs=64, seed=700):
        self.cfg, self.pairs, self.seed = cfg, pairs, seed
        self.h = cfg['model_params']['grid_height']
        self.w = cfg['model_params']['grid_width']
        self.spec = normalization(cfg, 'range_xyz_intensity')

    def __len__(self):
        return 2*self.pairs

    def __getitem__(self, index):
        scene, moving = divmod(index, 2)
        rng = np.random.default_rng(self.seed+scene)
        h, w = self.h, self.w
        yy, xx = np.mgrid[:h, :w]
        oh, ow = max(4, h//4), max(16, w//16)
        top = int(rng.integers(h//4, max(h//4+1, h-oh)))
        left = int(rng.integers(0, w))
        obj = (yy >= top) & (yy < top+oh) & (((xx-left) % w) < ow)
        # Background geometry and intensity vary by scene, never by motion class.
        background = (rng.uniform(24, 35)+.5*np.sin(2*np.pi*xx/w)).astype(np.float32)
        distance = float(rng.uniform(8, 16))
        shift = int(rng.choice([-1, 1]))*max(ow*2, w//12)
        past_obj = np.roll(obj, shift, axis=1) if moving else obj
        intensity = np.full((h,w), rng.uniform(.12,.3), np.float32)
        pitch = np.deg2rad(3.-(yy+.5)/h*28.)
        yaw = np.pi-(xx+.5)/w*2*np.pi
        frames = []
        for mask in (past_obj, obj):
            r = np.where(mask, distance, background)
            f = np.stack((r*np.cos(pitch)*np.cos(yaw), r*np.cos(pitch)*np.sin(yaw),
                          r*np.sin(pitch), r, intensity)).astype(np.float32)
            frames.append(normalize_feature_tensor(torch.from_numpy(f), torch.ones(1,h,w,dtype=torch.bool), self.spec))
        target = torch.zeros(h,w,dtype=torch.long)
        target[torch.from_numpy(obj)] = moving
        offset = self.cfg['mos_data_params']['previous_offsets'][0]
        # No motion-class metadata. Paired samples deliberately share an ID.
        meta = dict(seq_id='synthetic', frame_stem=f'{self.seed+scene:06d}', frame_index=scene,
                    object_mask=torch.from_numpy(obj), history_available=[True],
                    previous_offsets=[offset])
        return (torch.stack(frames), torch.ones(2,h,w,dtype=torch.bool),
                torch.tensor([-offset/10., 0.]), target, meta)


def paired_block_bootstrap(rows, mode='mask_history', repeats=1000, seed=99, block_size=100):
    """Paired frame-block bootstrap of aggregate IoU difference (fraction units).

    Conditional uncertainty on the selected scenes; no point-wise IID claim.
    Synthetic scene pairs remain in the same block as each other.
    """
    groups = {}
    for row in rows:
        block = (row['sequence'], int(row['frame'])//block_size)
        counts = groups.setdefault(block, np.zeros((2,3),dtype=np.float64))
        for i, name in enumerate(('full', mode)):
            counts[i] += [row[name][k] for k in ('tp_moving','fp_moving','fn_moving')]
    blocks = np.stack(list(groups.values()))
    def difference(counts):
        denom = counts.sum(-1)
        iou = np.divide(counts[...,0], denom, out=np.zeros_like(denom), where=denom>0)
        return iou[...,0]-iou[...,1]
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(blocks),size=(repeats,len(blocks)))
    values = difference(blocks[indices].sum(1))
    return dict(iou_difference=float(difference(blocks.sum(0))),
                conditional_95_interval=np.quantile(values,[.025,.975]).tolist(),
                blocks=len(blocks), block_size_frames=block_size, repeats=repeats)
