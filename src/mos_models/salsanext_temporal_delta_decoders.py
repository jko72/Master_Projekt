"""Legacy SalsaNext decoders starting directly at the temporal delta."""

import torch
from torch import nn

from models.range_view_local_temporal_attention import LocalHistoricalAttention
from .salsanext_parts import UpBlock
from .salsanext_temporal_delta import TemporalDeltaCore


class SalsaNextTemporalDeltaDecoderCurrentSkips(TemporalDeltaCore):
    def __init__(self, dropout=.1, attention_heads=8, radius=2, compare_channels=64, *, central_stride=8):
        super().__init__(dropout, attention_heads, radius, compare_channels, central_stride=central_stride)
        self.decoder_channels = (128, 128, 64, 32) if central_stride == 16 else (128, 64, 32)
        self.ups = nn.ModuleList(
            UpBlock(cin, cout, dropout, drop_out=cout != 32)
            for cin, cout in zip((256, *self.decoder_channels), self.decoder_channels))
        self.mos_head = nn.Conv2d(32, 2, 1)

    def decode(self, delta, skips):
        for up, skip in zip(self.ups, skips):
            delta = up(delta, skip)
        return self.mos_head(delta)

    def forward(self, x, valid, dt):
        delta, skips, _ = self.encode_and_compare(x, valid, dt, return_skips=True)
        return self.decode(delta, tuple(skip[:, -1] for skip in skips))


class SalsaNextTemporalDeltaDecoderTemporalSkip(SalsaNextTemporalDeltaDecoderCurrentSkips):
    def __init__(self, dropout=.1, attention_heads=8, radius=2, compare_channels=64, skip_radius=4, *, central_stride=8):
        super().__init__(dropout, attention_heads, radius, compare_channels, central_stride=central_stride)
        self.temporal_skip_index = len(self.ups) - 3
        # Initialize C-only layers after all shared weights, without advancing the shared RNG.
        with torch.random.fork_rng(devices=[]):
            self.skip_projection = nn.Conv2d(256, 64, 1)
            self.skip_attention = LocalHistoricalAttention(64, attention_heads, skip_radius, 32)
            self.skip_attention.gamma.requires_grad_(False)
            self.skip_fusion = nn.Conv2d(256 + 64, 256, 1)

    def forward(self, x, valid, dt, *, skip_history=None):
        delta, skips, valid = self.encode_and_compare(x, valid, dt, return_skips=True)
        detail = skips[self.temporal_skip_index]
        history = detail[:, :-1]
        if skip_history is not None:
            if self.training:
                raise ValueError('A separate skip donor is only supported during evaluation')
            scans, donor_valid = skip_history
            if scans.shape != x[:, :-1].shape or donor_valid.shape != valid[:, :-1].shape:
                raise ValueError('Skip donor scan and mask must match the regular History shapes')
            _, donor_skips = self.encode_features(scans.flatten(0, 1), return_skips=True)
            history = donor_skips[self.temporal_skip_index].unflatten(0, scans.shape[:2])
            valid = torch.cat((donor_valid, valid[:, -1:]), dim=1)

        current = detail[:, -1]
        projected = self.skip_projection(torch.cat((history, current[:, None]), dim=1).flatten(0, 1))
        projected = projected.unflatten(0, detail.shape[:2])
        comparison = self.compare_pair(self.skip_attention, projected[:, -1], projected[:, :-1], valid, dt)
        current_skips = [skip[:, -1] for skip in skips]
        current_skips[self.temporal_skip_index] = self.skip_fusion(torch.cat((current, comparison), dim=1))
        return self.decode(delta, current_skips)
