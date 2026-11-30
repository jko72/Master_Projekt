"""Read-only two-frame interventions and geometry-shared binary KNN analysis."""
import numpy as np
import torch
from torch.nn import functional as F

from helper.mos_point_projection import original_points_to_pixels


RAW_CONDITIONS = ('full', 'zero_history', 'mask_history', 'copy_current_to_history',
                  'unrelated_history', 'zero_current', 'zero_both')
FEATURE_CONDITIONS = ('bypass_temporal', 'feature_mask_history', 'feature_mask_current')
CONDITIONS = RAW_CONDITIONS + FEATURE_CONDITIONS


def frame_intervention(x, valid, mode, donor=None, donor_valid=None):
    """Frame order is History, Current. Current occupancy always stays fixed.

    Zero means zero normalized feature values (not a physically absent scan).
    mask_history additionally invalidates all historical attention keys.
    """
    if x.ndim != 5 or x.shape[1] != 2 or valid.shape != x.shape[:2]+x.shape[-2:]:
        raise ValueError('Expected x[B,2,C,H,W], valid[B,2,H,W]')
    if mode not in RAW_CONDITIONS:
        raise ValueError(mode)
    y, mask = x.clone(), valid.clone()
    if mode in ('zero_history', 'mask_history', 'zero_both'):
        y[:, 0] = 0
    if mode == 'mask_history':
        mask[:, 0] = False
    if mode in ('zero_current', 'zero_both'):
        y[:, 1] = 0
    if mode == 'copy_current_to_history':
        y[:, 0], mask[:, 0] = x[:, 1], valid[:, 1]
    if mode == 'unrelated_history':
        if donor is None or donor_valid is None or donor.shape != x[:, 0].shape or donor_valid.shape != valid[:, 0].shape:
            raise ValueError('Need a complete donor History and its occupancy')
        y[:, 0], mask[:, 0] = donor, donor_valid
    return y, mask


@torch.no_grad()
def many_point_predictions(predictions, projected_range, points, projection, device='cpu',
                           knn=5, search=5, sigma=1., cutoff=1., chunk_size=32768):
    """Exact binary benchmark KNN vote, sharing label-independent neighbors.

    Same operations/tie rule as helper.mos_knn_postprocess. The existing
    benchmark implementation remains untouched and is the parity oracle.
    """
    pred = np.asarray(predictions)
    if pred.ndim != 3 or pred.shape[1:] != (projection.height, projection.width) or not np.isin(pred, [0, 1]).all():
        raise ValueError('Expected binary [conditions,H,W] predictions')
    if np.asarray(projected_range).shape != pred.shape[1:]:
        raise ValueError('Projected range shape mismatch')
    rows, cols, usable = original_points_to_pixels(points, projection)
    output = np.zeros((len(pred), len(points)), np.uint8)
    selected = np.flatnonzero(usable)
    if not len(selected):
        return output, usable
    dev = torch.device(device)
    ranges = torch.as_tensor(projected_range, dtype=torch.float32, device=dev)
    labels = torch.as_tensor(pred, dtype=torch.float32, device=dev)
    ranges = F.unfold(ranges[None,None], search, padding=search//2)[0]
    labels = F.unfold(labels[:,None], search, padding=search//2)
    coord = torch.arange(search, device=dev, dtype=torch.float32)-search//2
    yy, xx = torch.meshgrid(coord,coord,indexing='ij')
    gaussian = torch.exp(-(xx.square()+yy.square())/(2*sigma**2))
    gaussian /= gaussian.sum()
    weight = (1-gaussian.flatten())[:,None]
    center = search*search//2
    for start in range(0,len(selected),chunk_size):
        orig = selected[start:start+chunk_size]
        pixel = torch.as_tensor(rows[orig].astype(np.int64)*projection.width+cols[orig].astype(np.int64), device=dev)
        depth = torch.as_tensor(np.linalg.norm(points[orig,:3].astype(np.float32),axis=1),device=dev)
        neighbors = ranges[:,pixel].clone()
        neighbors[~torch.isfinite(neighbors)|(neighbors<=0)] = float('inf')
        neighbors[center] = depth
        distance = (neighbors-depth[None]).abs()*weight
        indices = distance.topk(knn,dim=0,largest=False,sorted=False).indices
        distance = distance.gather(0,indices)
        votes = labels[:,:,pixel].gather(1,indices[None].expand(len(pred),-1,-1)).long()
        accepted = distance<=cutoff if cutoff>0 else torch.isfinite(distance)
        moving = ((votes==1)&accepted[None]).sum(1)
        static = ((votes==0)&accepted[None]).sum(1)
        output[:,orig] = (moving>static).to(torch.uint8).cpu().numpy()
    return output, usable
