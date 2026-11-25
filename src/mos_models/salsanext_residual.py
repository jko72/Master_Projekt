"""Residual-only additions; the existing temporal model/checkpoint layout stays intact."""
import torch
from torch import nn
from torch.nn import functional as F

from models.range_view_local_temporal_attention import LocalHistoricalAttention
from .salsanext_parts import SalsaNextEncoder, SalsaNextDecoder
from helper.mos_backbone import validate_grid


def validate_input(x, valid, offsets):
    if x.ndim != 4 or x.shape[1] != 8 or x.shape[-2] % 16 or x.shape[-1] % 16:
        raise ValueError('Residual input must be [B,8,H,W], H and W divisible by 16')
    if valid.shape != x.shape or valid.dtype != torch.bool or offsets.shape != x.shape[:2]:
        raise ValueError('Expected bool residual validity [B,8,H,W] and offsets [B,8]')
    if not torch.isfinite(offsets).all() or not (offsets[:, 0] == 1).all():
        raise ValueError('MF-MOS query residual must have offset 1')
    difference = offsets[:, 1:] - offsets[:, :-1]
    if not ((difference == difference[:, :1]).all() and ((difference[:, 0] >= 1) & (difference[:, 0] <= 3)).all()
            and (difference == difference.round()).all()):
        raise ValueError('Expected one of the three MF-MOS offset groups per sample')


class SalsaNextResidualStack(nn.Module):
    def __init__(self, dropout=.1, backbone_variant='legacy', num_classes=2):
        super().__init__()
        self.in_channels = 8
        self.encoder = SalsaNextEncoder(8, dropout, backbone_variant)
        self.decoder = SalsaNextDecoder(num_classes, dropout, backbone_variant)

    def forward(self, x, valid, offsets):
        validate_input(x, valid, offsets)
        validate_grid(*x.shape[-2:], self.encoder.backbone_variant)
        features, skips = self.encoder(x.masked_fill(~valid, 0))
        return self.decoder(features, skips)


class SalsaNextResidualAttention(nn.Module):
    def __init__(self, dropout=.1, heads=8, radius=1, compare_channels=64, scan_rate_hz=10.,
                 backbone_variant='legacy'):
        super().__init__()
        self.in_channels = 1
        self.scan_rate_hz = scan_rate_hz
        self.encoder = SalsaNextEncoder(1, dropout, backbone_variant)
        self.temporal = LocalHistoricalAttention(256, heads, radius, compare_channels)
        self.decoder = SalsaNextDecoder(2, dropout, backbone_variant)

    def forward(self, x, valid, offsets, return_diagnostics=False, mask_context=False,
                bypass_attention=False):
        validate_input(x, valid, offsets)
        validate_grid(*x.shape[-2:], self.encoder.backbone_variant)
        if bypass_attention and return_diagnostics:
            raise ValueError('Attention diagnostics unavailable during bypass')
        b, n, h, w = x.shape
        # Mask before the encoder as well as in attention: invalid cached values never enter features.
        if mask_context:
            valid = valid.clone()
            valid[:, 1:] = False
        encoded, skips = self.encoder(x.masked_fill(~valid, 0).reshape(b*n, 1, h, w))
        f, fh, fw = encoded.shape[1:]
        encoded = encoded.reshape(b, n, f, fh, fw)
        masks = F.adaptive_max_pool2d(valid.reshape(b*n, 1, h, w).float(), (fh, fw)) > .5
        masks = masks.reshape(b, n, 1, fh, fw)
        # This signed coordinate is a difference of RESIDUAL COMPARISON LAGS,
        # not a difference between scan anchors (all anchors are the current scan).
        lag_coordinate = -(offsets[:, 1:] - offsets[:, :1]) / self.scan_rate_hz
        if bypass_attention:
            fused = encoded[:, 0]
        else:
            # A missing short-lag pair must not suppress valid longer-lag evidence.
            # Each residual mask was already intersected with current-scan occupancy.
            result = self.temporal(encoded[:, 0], encoded[:, 1:], masks.any(dim=1), masks[:, 1:],
                                   lag_coordinate, return_diagnostics,
                                   residual_offset_diagnostics=return_diagnostics)
            if return_diagnostics:
                fused, diagnostics = result
                diagnostics['relative_residual_seconds'] = diagnostics.pop('dt')
            else:
                fused = result
        query_skips = tuple(s.reshape(b, n, *s.shape[1:])[:, 0] for s in skips)
        logits = self.decoder(fused, query_skips)
        return (logits, diagnostics) if return_diagnostics else logits
