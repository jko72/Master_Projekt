"""Optional batched CUDA preparation; the NumPy MF-MOS path stays the reference.

Only ranges are projected: scatter amin is the nearest-depth winner used by the
reference, without its sort. Resolve points near pixel/range boundaries using
NumPy to avoid CPU/CUDA trigonometric rounding changing pixel assignments.
"""
import numpy as np
import torch

from helper.mos_projection import lmnet_projection
from helper.residual_helper import transform_points


class TorchResidualComputer:
    def __init__(self, cfg, device='cuda'):
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; use an NVIDIA GPU and Apptainer --nv')
        self.height = int(cfg['model_params']['grid_height'])
        self.width = int(cfg['model_params']['grid_width'])
        self.up = float(cfg['model_params'].get('FOV_UP', 3))
        self.down = float(cfg['model_params'].get('FOV_DOWN', -25))
        self.corrected_points = 0

    @torch.inference_mode()
    def project(self, scans, transforms):
        sizes = [len(scan) for scan in scans]
        images = torch.full((len(scans)*self.height*self.width,), float('inf'),
                            dtype=torch.float32, device=self.device)
        if not sum(sizes):
            return images.zero_().reshape(len(scans), self.height, self.width)
        points = np.concatenate(scans)[:, :3].copy()
        xyz = torch.as_tensor(points, device=self.device)
        batch = torch.repeat_interleave(torch.arange(len(scans), device=self.device),
                                        torch.tensor(sizes, device=self.device))
        matrices = torch.as_tensor(np.stack(transforms), dtype=torch.float64, device=self.device)
        homogeneous = torch.cat((xyz.double(), torch.ones((len(xyz), 1), device=self.device,
                                                         dtype=torch.float64)), dim=1)
        # Float64 transforms, then float32 coordinates, as in transform_points.
        xyz = torch.bmm(matrices[batch], homogeneous.unsqueeze(-1)).squeeze(-1)[:, :3].float()
        ranges = torch.sqrt((xyz*xyz).sum(dim=1))
        finite = torch.isfinite(xyz).all(dim=1) & torch.isfinite(ranges)
        yaw = -torch.atan2(xyz[:, 1], xyz[:, 0])
        pitch = torch.asin((xyz[:, 2]/ranges.clamp_min(1e-12)).clamp(-1, 1))
        up, down = np.deg2rad([self.up, self.down])
        col = .5*(yaw/np.pi+1)*self.width
        row = (1-(pitch+abs(down))/(abs(up)+abs(down)))*self.height
        usable = finite & (ranges > 2) & (ranges < 50)
        # 0.002 pixel is deliberately wider than float32 CPU/CUDA angular error.
        boundary = finite & (((ranges-2).abs() < 1e-4) | ((ranges-50).abs() < 1e-4) |
            (usable & (((col-col.round()).abs() < .002) | ((row-row.round()).abs() < .002))))
        boundary_ids = torch.where(boundary)[0].cpu().numpy()
        cols = col.nan_to_num().floor().clamp(0, self.width-1).long()
        rows = row.nan_to_num().floor().clamp(0, self.height-1).long()
        start = 0
        for scan, matrix, size in zip(scans, transforms, sizes):
            ids = boundary_ids[(boundary_ids >= start) & (boundary_ids < start+size)]
            if len(ids):
                aligned = transform_points(scan[ids-start], matrix)
                ref = lmnet_projection(aligned, self.height, self.width, self.up, self.down,
                                       min_range=2., max_range=50., check_intensity=False)
                indices = torch.as_tensor(ids, device=self.device)
                ranges[indices] = torch.as_tensor(ref.ranges, device=self.device)
                usable[indices] = torch.as_tensor(ref.usable, device=self.device)
                cols[indices] = torch.as_tensor(ref.cols.astype(np.int64), device=self.device)
                rows[indices] = torch.as_tensor(ref.rows.astype(np.int64), device=self.device)
            start += size
        self.corrected_points += len(boundary_ids)
        pixel = batch*self.height*self.width+rows*self.width+cols
        images.scatter_reduce_(0, pixel[usable], ranges[usable], reduce='amin', include_self=True)
        return images.masked_fill_(torch.isinf(images), 0).reshape(len(scans), self.height, self.width)

    @torch.inference_mode()
    def compute(self, current, past_scans, current_pose, past_poses):
        transforms = [np.eye(4)]
        inverse = np.linalg.inv(current_pose)
        transforms.extend(inverse@pose for pose in past_poses)
        projected = self.project([current]+list(past_scans), transforms)
        now, past = projected[:1], projected[1:]
        valid = (now > 2) & (now < 50) & (past > 2) & (past < 50)
        residual = torch.where(valid, (now-past).abs()/now.clamp_min(1e-6), 0)
        return residual.cpu().numpy(), valid.cpu().numpy()
