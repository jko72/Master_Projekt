"""Shared Legacy SalsaNext scan comparison at stride 8 or stride 16."""

import torch
from torch import nn
from torch.nn import functional as F

from models.range_view_local_temporal_attention import LocalHistoricalAttention
from .salsanext_parts import ResBlock, ResContextBlock, SalsaNextEncoder


MODEL_NAME = 'salsanext_temporal_delta'
CURRENT_SKIPS = 'salsanext_temporal_delta_decoder_current_skips'
TEMPORAL_SKIP = 'salsanext_temporal_delta_decoder_temporal_skip'
DIRECT_STRIDE16 = 'salsanext_temporal_delta_stride16'
CURRENT_SKIPS_STRIDE16 = 'salsanext_temporal_delta_decoder_current_skips_stride16'
TEMPORAL_SKIP_STRIDE16 = 'salsanext_temporal_delta_decoder_temporal_skip_stride16'
STRIDE16_MODELS = (DIRECT_STRIDE16, CURRENT_SKIPS_STRIDE16, TEMPORAL_SKIP_STRIDE16)
TEMPORAL_SKIP_MODELS = (TEMPORAL_SKIP, TEMPORAL_SKIP_STRIDE16)
DECODER_MODELS = (CURRENT_SKIPS, CURRENT_SKIPS_STRIDE16, *TEMPORAL_SKIP_MODELS)
DELTA_MODELS = (MODEL_NAME, DIRECT_STRIDE16, *DECODER_MODELS)


def validate_delta_config(cfg):
    p = cfg['mos_model_params']
    name = p['name']
    data = cfg.get('mos_data_params', {})
    offsets = data.get('previous_offsets', [])
    if (p.get('in_channels', 5) != 5 or p.get('num_classes', 2) != 2
            or p.get('backbone_variant', 'legacy') != 'legacy'
            or data.get('projection_mode') != 'lmnet'
            or data.get('input_mode') != 'range_xyz_intensity'
            or data.get('normalization') != 'paper_normalization'):
        raise ValueError(f'{name} requires Legacy SalsaNext, XYZRI paper-normalized LMNet input and two classes')
    if not isinstance(offsets, (list, tuple)) or len(offsets) != 1 or type(offsets[0]) is not int or offsets[0] <= 0:
        raise ValueError(f'{name} requires exactly one positive History offset')
    if (cfg.get('mos_auxiliary', {}).get('enabled', False)
            or p.get('semantic_fusion', 'none') != 'none'
            or p.get('movable_branch', 'shared_decoder') != 'shared_decoder'
            or p.get('temporal_fusion', 'cross_attention') != 'cross_attention'
            or p.get('temporal_skip2', False)
            or cfg.get('mos_train_params', {}).get('pretrained_path')):
        raise ValueError(f'{name} requires MOS-only supervision and no MAE transfer')
    deep = name in STRIDE16_MODELS
    radius = p.get('radius', 1 if deep else 2)
    if type(radius) is not int or radius < 0:
        raise ValueError('The attention radius must be a nonnegative integer')
    if deep and radius != 1:
        raise ValueError(f'{name} requires central radius 1')
    if 'skip_radius' in p and (name not in TEMPORAL_SKIP_MODELS or type(p['skip_radius']) is not int or p['skip_radius'] < 0):
        raise ValueError('skip_radius requires the temporal-skip model and a nonnegative integer')
    if name == TEMPORAL_SKIP_STRIDE16 and p.get('skip_radius', 4) != 4:
        raise ValueError(f'{name} requires temporal skip radius 4')


class ThirdPoolLegacyEncoder(nn.Module):
    """The first three pooling stages of the Legacy encoder, with the original keys."""

    def __init__(self, dropout):
        super().__init__()
        self.down_cntx = ResContextBlock(5, 32)
        self.down_cntx2 = ResContextBlock(32, 32)
        self.down_cntx3 = ResContextBlock(32, 32)
        self.res_block1 = ResBlock(32, 64, dropout, pooling=True, drop_out=False)
        self.res_block2 = ResBlock(64, 128, dropout, pooling=True)
        self.res_block3 = ResBlock(128, 256, dropout, pooling=True)

    def forward(self, scan, *, return_skips=False):
        scan = self.down_cntx3(self.down_cntx2(self.down_cntx(scan)))
        scan, skip1 = self.res_block1(scan)
        scan, skip2 = self.res_block2(scan)
        scan, skip3 = self.res_block3(scan)
        if return_skips:
            return scan, (skip3, skip2, skip1)
        return scan


class TemporalDeltaCore(nn.Module):
    def __init__(self, dropout=.1, attention_heads=8, radius=2, compare_channels=64, *, central_stride=8):
        super().__init__()
        if central_stride not in (8, 16):
            raise ValueError('central_stride must be 8 or 16')
        self.central_stride = central_stride
        self.encoder = (SalsaNextEncoder(5, dropout) if central_stride == 16 else ThirdPoolLegacyEncoder(dropout))
        self.temporal = LocalHistoricalAttention(256, attention_heads, radius, compare_channels)
        # Preserve the pilot's strict checkpoint layout. The direct head never uses gamma.
        self.temporal.gamma.requires_grad_(False)

    def encode_features(self, scans, *, return_skips):
        if self.central_stride == 8:
            return self.encoder(scans, return_skips=return_skips)
        features, skips = self.encoder(scans)
        return (features, skips[::-1]) if return_skips else features

    def encode_and_compare(self, x, valid, dt, *, return_skips=False):
        if x.ndim != 5 or x.shape[1:3] != (2, 5):
            raise ValueError('x must be [B,2,5,H,W] ordered History, Current')
        b, t, c, h, w = x.shape
        if h < self.central_stride or w < self.central_stride or h % self.central_stride or w % self.central_stride:
            raise ValueError(f'Grid dimensions must be positive multiples of {self.central_stride}')
        if valid.shape == (b, t, 1, h, w):
            valid = valid.squeeze(2)
        if valid.shape != (b, t, h, w) or dt.shape != (b, t):
            raise ValueError('valid must be [B,2,H,W] and dt must be [B,2]')
        if not bool(torch.all(dt[:, -1] == 0)):
            raise ValueError('Current dt must be zero')
        features = self.encode_features(x.reshape(b*t, c, h, w), return_skips=return_skips)
        skips = ()
        if return_skips:
            features, skips = features
            skips = tuple(skip.unflatten(0, (b, t)) for skip in skips)
        features = features.unflatten(0, (b, t))
        delta = self.compare_pair(self.temporal, features[:, -1], features[:, :-1], valid, dt)
        return delta, skips, valid

    @staticmethod
    def compare_pair(attention, current, history, valid, dt):
        b, t, h, w = valid.shape
        fh, fw = current.shape[-2:]
        occupancy = F.adaptive_max_pool2d(valid.reshape(b*t, 1, h, w).float(), (fh, fw))
        occupancy = occupancy.reshape(b, t, 1, fh, fw).bool()
        return attention(current, history, occupancy[:, -1], occupancy[:, :-1], dt[:, :-1], delta_only=True)


class SalsaNextTemporalDelta(TemporalDeltaCore):
    def __init__(self, dropout=.1, attention_heads=8, radius=2, compare_channels=64, *, central_stride=8):
        super().__init__(dropout, attention_heads, radius, compare_channels, central_stride=central_stride)
        self.spatial_head = nn.Sequential(nn.Conv2d(256, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 2, 1))

    def forward(self, x, valid, dt):
        delta, _, _ = self.encode_and_compare(x, valid, dt)
        h, w = x.shape[-2:]
        return F.interpolate(self.spatial_head(delta), size=(h, w), mode='bilinear', align_corners=False)
