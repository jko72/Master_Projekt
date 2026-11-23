"""Pointwise learned Current/History fusion without attention or spatial search."""
import torch
from torch import nn


class BottleneckConcatFusion(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.channels = channels
        self.change = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1), nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )
        # Same residual scaling and initial magnitude as LocalHistoricalAttention.
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 1e-3))

    def forward(self, current, history, current_valid, history_valid, history_dt,
                return_diagnostics=False):
        b, c, h, w = current.shape
        if c != self.channels or history.shape != (b, 1, c, h, w):
            raise ValueError('concat_mlp requires exactly one matching history feature map')
        if (current_valid.shape != (b, 1, h, w) or history_valid.shape != (b, 1, 1, h, w)
                or current_valid.dtype != torch.bool or history_valid.dtype != torch.bool):
            raise ValueError('concat_mlp requires bool current/history occupancy masks')
        if history_dt.shape != (b, 1) or not torch.isfinite(history_dt).all() or not (history_dt < 0).all():
            raise ValueError('concat_mlp requires one finite negative history offset')
        if return_diagnostics:
            raise ValueError('Attention diagnostics are unavailable for concat_mlp')
        # Fixed-lag comparison at the same grid position. No time embedding,
        # learned matching, neighborhood search, null token or extra mask channel.
        masked_history = history[:, 0].masked_fill(~history_valid[:, 0], 0)
        delta = self.change(torch.cat((current, masked_history), dim=1))
        return current + self.gamma.to(current.dtype) * delta * current_valid.to(current.dtype)
