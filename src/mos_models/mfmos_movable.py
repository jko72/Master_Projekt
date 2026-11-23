# Adapted from SCNU-RISLAB/MF-MOS, modules/MFMOS.py, commit 0c702445a39b978efc107cf7d0a2a33246f857ba.
# SPDX-License-Identifier: GPL-3.0-only (see third_party/mfmos/LICENSE).
"""Original MF-MOS Current-Range/Movable branch and five MGA operations.

Uses the unmodified pinned author BaseBlocks. MetaKernel only adapts its
non-parameter shape attributes to the runtime batch/grid. No weights or
mathematical operations are changed. Input order is RXYZI, already normalized.
"""
import torch
from torch import nn
from helper.mfmos_movable import author_module

_blocks = author_module('baseblocks')


class RuntimeMetaKernel(_blocks.MetaKernel):
    def forward(self, data, coord_data, data_channels=32, coord_channels=5, kernel_size=3):
        self.num_batch, _, self.H, self.W = data.shape
        return super().forward(data, coord_data, data_channels, coord_channels, kernel_size)


class MFMOSMovableBranch(nn.Module):
    """The used semantic modules, named as in modules/MFMOS.py."""
    def __init__(self):
        super().__init__()
        self.downCntx = _blocks.ResContextBlock(5, 32)
        self.downCntx2 = _blocks.ResContextBlock(32, 32)
        self.downCntx3 = _blocks.ResContextBlock(32, 32)
        self.metaConv = RuntimeMetaKernel(1, 1, 1, 5)
        channels = (32, 64, 128, 256, 256)
        for index, (incoming, outgoing) in enumerate(zip(channels, channels[1:]), 1):
            setattr(self, 'RI_resBlock' + str(index), _blocks.ResBlock(
                incoming, outgoing, .2, pooling=True, drop_out=index != 1, kernel_size=(2, 4)))
        self.range_upBlock1 = _blocks.UpBlock(256, 128, .2)
        self.range_upBlock2 = _blocks.UpBlock(128, 64, .2)
        self.range_upBlock3 = _blocks.UpBlock(64, 32, .2)
        self.movable_logits = nn.Conv2d(32, 3, 1)

    def forward(self, current_rxyzi):
        context = self.downCntx(current_rxyzi)
        context = self.metaConv(context, current_rxyzi)
        context = self.downCntx3(self.downCntx2(context))
        levels, skips, value = [context], [], context
        for index in range(1, 5):
            value, skip = getattr(self, 'RI_resBlock' + str(index))(value)
            levels.append(value)
            skips.append(skip)
        decoded = self.range_upBlock1(skips[3], skips[2])
        decoded = self.range_upBlock2(decoded, skips[1])
        decoded = self.range_upBlock3(decoded, skips[0])
        return self.movable_logits(decoded), tuple(levels)


class MFMOSGuidance(nn.Module):
    """Same MGA formula and five used scales as encoder_attention_module_MGA_tmc."""
    def __init__(self):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.names = ('conv1', 'layer0', 'layer1', 'layer2', 'layer3')
        for name, channels in zip(self.names, (32, 64, 128, 256, 256)):
            setattr(self, 'conv1x1_' + name + '_channel_wise', nn.Conv2d(channels, channels, 1))
            setattr(self, 'conv1x1_' + name + '_spatial', nn.Conv2d(channels, 1, 1))

    def forward(self, motion, semantic, level):
        name = self.names[level]
        spatial = torch.sigmoid(getattr(self, 'conv1x1_' + name + '_spatial')(semantic)) * motion
        vector = getattr(self, 'conv1x1_' + name + '_channel_wise')(self.avg_pool(spatial))
        vector = vector.softmax(dim=1) * vector.shape[1]
        return spatial * vector + motion
