from __future__ import annotations

from .mos_unet import MOSUNetSmall
from .salsanext_mos import SalsaNextMOS
from .salsanext_temporal_mos import SalsaNextTemporalMOS
from .salsanext_temporal_e2e import SalsaNextTemporalE2E
from .salsanext_temporal_delta import (DECODER_MODELS, DELTA_MODELS, STRIDE16_MODELS, TEMPORAL_SKIP_MODELS,
                                      SalsaNextTemporalDelta, validate_delta_config)
from .salsanext_temporal_delta_decoders import (SalsaNextTemporalDeltaDecoderCurrentSkips,
                                               SalsaNextTemporalDeltaDecoderTemporalSkip)


def build_mos_model(cfg):
    from helper.mfmos_reference import is_reference, validate_reference
    if is_reference(cfg):
        validate_reference(cfg)
        from .salsanext_residual import SalsaNextResidualStack
        from helper.mfmos_reference import reference_batchnorm
        return reference_batchnorm(SalsaNextResidualStack(.2, 'mfmos_motion', num_classes=3))
    from helper.temporal_fusion import temporal_fusion_settings
    temporal_fusion = temporal_fusion_settings(cfg or {})
    from helper.mos_auxiliary import validate_auxiliary_config, semantic_model_settings
    auxiliary = validate_auxiliary_config(cfg or {})
    semantic = semantic_model_settings(cfg or {})
    params = (cfg or {}).get("mos_model_params", {}) or {}

    name = str(params.get("name", "unet_small")).lower()
    from helper.mos_backbone import backbone_settings
    backbone_variant = backbone_settings(cfg or {})
    from helper.mfmos_residual import is_residual_model, validate_config
    if is_residual_model(cfg):
        validate_config(cfg)
        from .salsanext_residual import SalsaNextResidualStack, SalsaNextResidualAttention
        if name == 'salsanext_residual_stack':
            return SalsaNextResidualStack(float(params.get('dropout', .1)), backbone_variant)
        return SalsaNextResidualAttention(float(params.get('dropout', .1)),
            int(params.get('attention_heads', 8)), int(params.get('radius', 1)),
            int(params.get('compare_channels', 64)), float(cfg['mos_data_params'].get('scan_rate_hz', 10)),
            backbone_variant)
    if auxiliary['enabled'] and name != 'salsanext_temporal_e2e':
        raise ValueError('Movable auxiliary requires salsanext_temporal_e2e')
    in_channels = int(params.get("in_channels", 2))
    num_classes = int(params.get("num_classes", 2))
    base_channels = int(params.get("base_channels", 32))
    dropout = float(params.get("dropout", 0.1))
    norm = str(params.get("norm", "batch"))

    if name in DELTA_MODELS:
        validate_delta_config(cfg)
        deep = name in STRIDE16_MODELS
        kwargs = dict(dropout=dropout, attention_heads=int(params.get('attention_heads', 8)),
                      radius=params.get('radius', 1 if deep else 2),
                      compare_channels=int(params.get('compare_channels', 64)), central_stride=16 if deep else 8)
        if name in TEMPORAL_SKIP_MODELS:
            return SalsaNextTemporalDeltaDecoderTemporalSkip(**kwargs, skip_radius=params.get('skip_radius', 4))
        if name in DECODER_MODELS:
            return SalsaNextTemporalDeltaDecoderCurrentSkips(**kwargs)
        return SalsaNextTemporalDelta(**kwargs)

    if name == "unet_small":
        return MOSUNetSmall(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            dropout=dropout,
            norm=norm,
        )
    if name in {"salsanext", "salsanext_mos"}:
        # SalsaNextMOS returns raw logits [B, num_classes, H, W], compatible with CrossEntropyLoss.
        return SalsaNextMOS(
            in_channels=in_channels,
            num_classes=num_classes,
            dropout=dropout,
            backbone_variant=backbone_variant,
        )

    if name == "salsanext_temporal_mos":
        return SalsaNextTemporalMOS(
            in_channels=in_channels, num_classes=num_classes, dropout=dropout,
            cross_attention_heads=int(params.get("cross_attention_heads", 8)),
        )

    if name == "salsanext_temporal_e2e":
        return SalsaNextTemporalE2E(
            in_channels=in_channels, num_classes=num_classes, dropout=dropout,
            attention_heads=int(params.get("attention_heads", 8)),
            radius=int(params.get("radius", 1)),
            compare_channels=int(params.get("compare_channels", 64)),
            auxiliary_task=auxiliary['task'] if auxiliary['enabled'] else None,
            backbone_variant=backbone_variant,
            temporal_fusion=temporal_fusion,
            gamma_init=params.get('gamma_init', 1e-3),
            temporal_skip2=params.get('temporal_skip2', False),
            movable_mode=('mfmos' if auxiliary['enabled'] and auxiliary.get('implementation') == 'mfmos' else 'none'),
            **semantic,
        )

    raise ValueError(f"Unknown MOS model name: {name}")
