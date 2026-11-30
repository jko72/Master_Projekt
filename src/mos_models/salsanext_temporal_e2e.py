"""Shared temporal E2E architecture for MOS and masked five-channel reconstruction."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from models.range_view_local_temporal_attention import LocalHistoricalAttention
from .salsanext_parts import SalsaNextDecoder, SalsaNextEncoder
from helper.mos_backbone import validate_grid


class CurrentBottleneckMovableHead(nn.Module):
    """Current-only semantic detail at the third encoder skip.

    Only two raw logits are interpolated to full resolution. The shared
    semantic adapter lives on the parent model so the gate consumes the exact
    same S_t, without running this small decoder during MOS-only inference.
    """

    def __init__(self, skip_channels):
        super().__init__()
        self.skip_projection = nn.Conv2d(skip_channels, 32, kernel_size=1)
        self.refine = nn.Sequential(nn.Conv2d(64 + 32, 32, kernel_size=3, padding=1), nn.GELU())
        self.logits = nn.Conv2d(32, 2, kernel_size=1)

    def forward(self, semantic, current_skip, output_size):
        semantic = F.interpolate(semantic, size=current_skip.shape[-2:], mode='bilinear', align_corners=False)
        features = torch.cat((semantic, self.skip_projection(current_skip)), dim=1)
        logits = self.logits(self.refine(features))
        return F.interpolate(logits, size=output_size, mode='bilinear', align_corners=False)


class SalsaNextTemporalE2E(nn.Module):
    def __init__(self, in_channels=4, num_classes=2, dropout=0.1,
                 attention_heads=8, radius=1, compare_channels=64, auxiliary_movable=False,
                 auxiliary_task=None, movable_branch='shared_decoder', semantic_fusion='none',
                 backbone_variant='legacy', temporal_fusion='cross_attention',
                 gamma_init=1e-3, temporal_skip2=False, movable_mode='none'):
        super().__init__()
        if in_channels not in {1, 4, 5} or num_classes not in {2, 5} or (num_classes == 5 and in_channels != 5):
            raise ValueError("Temporal E2E requires range/XYZR/XYZRI MOS (2 outputs) or XYZRI reconstruction (5 outputs)")
        self.in_channels = in_channels
        self.num_classes = num_classes
        if movable_mode not in ('none', 'mfmos'):
            raise ValueError('movable_mode must be none or mfmos')
        self.movable_mode = movable_mode
        from helper.temporal_fusion import validate_temporal_fusion
        self.temporal_fusion = validate_temporal_fusion(temporal_fusion)
        if type(temporal_skip2) is not bool:
            raise ValueError('temporal_skip2 must be boolean')
        if temporal_skip2 and (self.temporal_fusion != 'cross_attention' or backbone_variant != 'mfmos_motion'):
            raise ValueError('temporal_skip2 requires cross_attention and mfmos_motion')
        if self.temporal_fusion != 'cross_attention' and gamma_init != 1e-3:
            raise ValueError('gamma_init is supported by cross_attention only')
        if self.temporal_fusion == 'concat_mlp' and num_classes != 2:
            raise ValueError('concat_mlp supports binary MOS only')
        self.encoder = SalsaNextEncoder(in_channels, dropout, backbone_variant)
        if self.temporal_fusion == 'cross_attention':
            self.temporal = LocalHistoricalAttention(256, attention_heads, radius, compare_channels, gamma_init)
        else:
            from models.bottleneck_concat_fusion import BottleneckConcatFusion
            self.temporal = BottleneckConcatFusion(256)
        self.decoder = SalsaNextDecoder(num_classes, dropout, backbone_variant)
        # Separate RNG stream keeps every existing encoder/decoder weight and
        # the caller's subsequent draws identical across the B0/B1/B2 variants.
        if temporal_skip2:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(1731)
                self.temporal_skip2 = LocalHistoricalAttention(256, attention_heads, radius, compare_channels, gamma_init)
        if auxiliary_movable and auxiliary_task not in (None, 'movable'):
            raise ValueError('Only one auxiliary task can be enabled')
        self.auxiliary_task = auxiliary_task or ('movable' if auxiliary_movable else None)
        if self.auxiliary_task not in (None, 'movable', 'residual'):
            raise ValueError('Unknown auxiliary task')
        self.auxiliary_movable = self.auxiliary_task == 'movable'
        if self.movable_mode == 'mfmos' and not self.auxiliary_movable:
            raise ValueError('movable_mode=mfmos requires auxiliary_task=movable')
        # Also protect direct construction; the normal entry uses the same
        # central validator in build_mos_model before allocating parameters.
        from helper.mos_auxiliary import semantic_model_settings
        options = semantic_model_settings(dict(
            mos_model_params=dict(name='salsanext_temporal_e2e', num_classes=num_classes,
                                  in_channels=in_channels, backbone_variant=backbone_variant,
                                  dropout=dropout, temporal_fusion=self.temporal_fusion,
                                  temporal_skip2=temporal_skip2,
                                  movable_branch=movable_branch, semantic_fusion=semantic_fusion),
            mos_auxiliary=dict(enabled=self.auxiliary_task is not None,
                               **({'implementation': 'mfmos'} if movable_mode == 'mfmos' else {}),
                               task=self.auxiliary_task or 'movable')))
        self.movable_branch = options['movable_branch']
        self.semantic_fusion = options['semantic_fusion']
        if self.auxiliary_task is not None:
            if num_classes != 2:
                raise ValueError('Movable supervision requires the binary MOS model')
            # Construct on CPU, preserving the surrounding CPU/CUDA RNG streams.
            # The original backbone and subsequent augmentation draws stay identical.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(1729)
                if self.movable_mode == 'mfmos':
                    from .mfmos_movable import MFMOSMovableBranch, MFMOSGuidance
                    self.mfmos_movable = MFMOSMovableBranch()
                    self.mfmos_guidance = MFMOSGuidance()
                elif self.movable_branch == 'current_bottleneck':
                    channels = self.encoder.res_block5.conv1.out_channels
                    skip_channels = self.encoder.res_block3.conv1.out_channels
                    self.semantic_adapter = nn.Sequential(nn.Conv2d(channels, 64, kernel_size=1), nn.GELU())
                    self.movable_head = CurrentBottleneckMovableHead(skip_channels)
                elif self.auxiliary_movable:
                    self.movable_head = nn.Conv2d(32, 2, kernel_size=1)
                else:
                    self.residual_head = nn.Conv2d(32, 1, kernel_size=1)
        if self.semantic_fusion == 'bottleneck_gate':
            # Separate stream: adapter/head weights and the caller's RNG stream
            # match the no-gate ablation exactly. Zero P starts as identity.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(1730)
                self.semantic_gate = nn.Conv2d(64, self.encoder.res_block5.conv1.out_channels, kernel_size=1)
                nn.init.zeros_(self.semantic_gate.weight)
                nn.init.zeros_(self.semantic_gate.bias)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, dt: torch.Tensor,
                return_diagnostics: bool = False, return_aux: bool = False,
                disable_semantic_gate: bool = False, disable_temporal_fusion: bool = False,
                return_training_usage: bool = False, return_feature_bank: bool = False):
        if return_feature_bank and (return_diagnostics or return_aux or disable_semantic_gate or disable_temporal_fusion):
            raise ValueError('Feature bank requires the normal MOS-only forward')
        if return_training_usage and (not self.training or return_diagnostics or disable_temporal_fusion or disable_semantic_gate):
            raise ValueError('Training usage requires normal train-mode fusion without return_diagnostics')
        if return_diagnostics and self.temporal_fusion != 'cross_attention':
            raise ValueError('Attention diagnostics are unavailable for concat_mlp')
        if disable_temporal_fusion and return_diagnostics:
            raise ValueError('Attention diagnostics are unavailable when disable_temporal_fusion=True')
        if return_aux and self.auxiliary_task is None:
            raise ValueError('return_aux requires enabled auxiliary supervision')
        if x.ndim != 5 or x.shape[1] < 2 or x.shape[2] != self.in_channels:
            raise ValueError(f"x must be [B,T>=2,{self.in_channels},H,W]")
        b, t, c, h, w = x.shape
        if self.temporal_fusion == 'concat_mlp' and t != 2:
            raise ValueError('concat_mlp requires exactly one Current and one History frame')
        if h % 16 or w % 16:
            raise ValueError("SalsaNext requires H and W divisible by 16")
        validate_grid(h, w, self.encoder.backbone_variant)
        if valid.shape == (b, t, 1, h, w):
            valid = valid[:, :, 0]
        if valid.shape != (b, t, h, w) or dt.shape != (b, t):
            raise ValueError("valid must be [B,T,H,W] and dt [B,T]")
        if not torch.isfinite(dt).all() or not (dt[:, :-1] < 0).all() or not (dt[:, -1] == 0).all():
            raise ValueError("Past dt must be negative seconds and current dt zero")
        movable_logits = None
        if self.movable_mode == 'mfmos':
            # Author branch consumes normalized RXYZI; Siamese consumes XYZRI.
            # Both semantic encoder and decoder run during inference, as upstream.
            movable_logits, semantic_levels = self.mfmos_movable(x[:, -1, [3, 0, 1, 2, 4]])
            encoded, skips = self._encode_guided_current(x, semantic_levels)
        else:
            encoded, skips = self.encoder(x.reshape(b * t, c, h, w))
        _, f, fh, fw = encoded.shape
        encoded = encoded.reshape(b, t, f, fh, fw)
        semantic = None
        if self.movable_branch == 'current_bottleneck' and (return_aux or (self.semantic_fusion == 'bottleneck_gate' and not disable_semantic_gate)):
            # Current scan BEFORE temporal attention; same encoder forward.
            semantic = self.semantic_adapter(encoded[:, -1])
        scaled_valid = F.adaptive_max_pool2d(valid.reshape(b * t, 1, h, w).float(), (fh, fw)) > 0.5
        scaled_valid = scaled_valid.reshape(b, t, 1, fh, fw)
        diagnostics = None
        attention_diagnostics = self.temporal_fusion == 'cross_attention' and (return_diagnostics or return_training_usage)
        if disable_temporal_fusion:
            fused = encoded[:, -1]
        else:
            result = self.temporal(encoded[:, -1], encoded[:, :-1], scaled_valid[:, -1],
                                   scaled_valid[:, :-1], dt[:, :-1], attention_diagnostics)
            if attention_diagnostics:
                fused, diagnostics = result
            else:
                fused = result
        fused_pre_gate = fused
        if self.semantic_fusion == 'bottleneck_gate' and not disable_semantic_gate:
            modulation = torch.tanh(self.semantic_gate(semantic))
            fused = fused + 0.1 * fused * modulation * scaled_valid[:, -1].to(fused.dtype)
        temporal_skips = tuple(s.reshape(b, t, *s.shape[1:]) for s in skips)
        current_skips = tuple(s[:, -1] for s in temporal_skips)
        decoder_skips = list(current_skips)
        skip2_valid = None
        if hasattr(self, 'temporal_skip2'):
            sh, sw = temporal_skips[2].shape[-2:]
            skip2_valid = F.adaptive_max_pool2d(valid.reshape(b*t, 1, h, w).float(), (sh, sw)).bool().reshape(b,t,1,sh,sw)
            if not disable_temporal_fusion:
                decoder_skips[2] = self.temporal_skip2(current_skips[2], temporal_skips[2][:, :-1],
                    skip2_valid[:, -1], skip2_valid[:, :-1], dt[:, :-1])
        decoder_skips = tuple(decoder_skips)
        if return_aux and self.movable_mode == 'mfmos':
            logits = self.decoder(fused, decoder_skips)
            output = (logits, movable_logits)
        elif return_aux and self.movable_branch == 'current_bottleneck':
            logits = self.decoder(fused, decoder_skips)
            output = (logits, self.movable_head(semantic, current_skips[2], (h, w)))
        elif return_aux:
            logits, features = self.decoder(fused, decoder_skips, return_features=True)
            head = self.movable_head if self.auxiliary_movable else self.residual_head
            output = (logits, head(features))
        else:
            logits = self.decoder(fused, decoder_skips)
            output = logits
        if logits.shape != (b, self.num_classes, h, w):
            raise RuntimeError(f"Unexpected decoder output {tuple(logits.shape)}")
        if return_training_usage or return_feature_bank:
            # References to the ACTUAL training graph permit backward hooks.
            # Probes detach this bank and never rerun the shared encoder: its
            # BatchNorm mixing must not masquerade as use of temporal attention.
            return output, dict(encoded=encoded, current_skips=current_skips,
                scaled_valid=scaled_valid, history_dt=dt[:, :-1],
                fused_pre_gate=fused_pre_gate.detach(), attention=diagnostics,
                fusion_type=self.temporal_fusion, temporal_skips=temporal_skips,
                skip2_valid=skip2_valid, fused_skip2=decoder_skips[2].detach())
        return (output, diagnostics) if return_diagnostics else output

    def _encode_guided_current(self, x, semantic_levels):
        """Shared B*T encoder; original MGA placement, applied to Current only.

        Guidance follows context and each pooled stage (before the next block).
        Skips retain the same pre-pool placement as MF-MOS. History has no
        direct MGA injection; shared train-mode BN can still mix frame statistics.
        """
        b, t, c, h, w = x.shape

        def guide(value, level):
            frames = value.reshape(b, t, *value.shape[1:])
            current = self.mfmos_guidance(frames[:, -1], semantic_levels[level], level)
            return torch.cat((frames[:, :-1], current[:, None]), dim=1).reshape_as(value)

        value = guide(self.encoder.down_cntx(x.reshape(b*t, c, h, w)), 0)
        skips = []
        for index in range(1, 5):
            value, skip = getattr(self.encoder, 'res_block' + str(index))(value)
            skips.append(skip)
            value = guide(value, index)
        return self.encoder.res_block5(value), tuple(skips)

    def training_usage_probe(self, bank, mode):
        """MOS-only feature interventions using an already encoded training batch.

        The caller preserves RNG and buffers around paired train-mode forwards.
        Current masking includes ALL current decoder skips. Attention coordinates,
        occupancy and MOS targets stay fixed; this is a feature-path intervention.
        """
        if not self.training:
            raise ValueError('training_usage_probe requires model.train()')
        return self.feature_usage_probe(bank, mode)

    def feature_usage_probe(self, bank, mode, permutation=None):
        """Intervene on ALL temporal paths, reusing raw unfused encoder features.

        Eval-mode callers avoid BatchNorm mixing and do not re-encode History.
        A shuffled-history permutation must be fixed and shared by every stage.
        """
        if mode not in {'full', 'mask_history', 'mask_current', 'bypass_temporal', 'copy_current', 'shuffle_history'}:
            raise ValueError('Unknown training usage probe')
        features = bank['encoded'].detach()
        current, history = features[:, -1], features[:, :-1]
        skips = tuple(s.detach() for s in bank['current_skips'])
        valid = bank['scaled_valid'].detach()
        history_valid = valid[:, :-1]
        if mode == 'mask_history':
            history = torch.zeros_like(history)
            history_valid = torch.zeros_like(history_valid)
        elif mode == 'mask_current':
            current = torch.zeros_like(current)
            skips = tuple(torch.zeros_like(s) for s in skips)
        elif mode == 'copy_current':
            history = current[:, None].expand_as(history)
            history_valid = valid[:, -1:].expand_as(history_valid)
        elif mode == 'shuffle_history':
            if permutation is None or sorted(permutation.tolist()) != list(range(current.shape[0])):
                raise ValueError('shuffle_history needs a batch permutation')
            history, history_valid = history[permutation], history_valid[permutation]
        if mode == 'bypass_temporal':
            fused = current
        else:
            fused = self.temporal(current, history, valid[:, -1], history_valid,
                                  bank['history_dt'].detach())
        if self.semantic_fusion == 'bottleneck_gate':
            semantic = self.semantic_adapter(current)
            fused = fused + .1 * fused * torch.tanh(self.semantic_gate(semantic)) * valid[:, -1].to(fused.dtype)
        if hasattr(self, 'temporal_skip2') and mode != 'bypass_temporal':
            raw = bank['temporal_skips'][2].detach()
            sv = bank['skip2_valid'].detach()
            sc, sh, hv = skips[2], raw[:, :-1], sv[:, :-1]
            if mode == 'mask_history':
                sh, hv = torch.zeros_like(sh), torch.zeros_like(hv)
            elif mode == 'copy_current':
                sh, hv = sc[:, None].expand_as(sh), sv[:, -1:].expand_as(hv)
            elif mode == 'shuffle_history':
                sh, hv = sh[permutation], hv[permutation]
            skips = list(skips)
            skips[2] = self.temporal_skip2(sc, sh, sv[:, -1], hv, bank['history_dt'].detach())
        return self.decoder(fused, skips)
