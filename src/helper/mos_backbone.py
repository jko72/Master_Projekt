"""Explicit SalsaNext layouts; omitted options preserve historical checkpoints."""

MFMOS_REFERENCE_COMMIT = '0c702445a39b978efc107cf7d0a2a33246f857ba'
VARIANTS = ('legacy', 'mfmos_motion')


def validate_variant(variant):
    if variant not in VARIANTS:
        raise ValueError(f'backbone_variant must be one of {VARIANTS}')
    return variant


def validate_grid(height, width, variant):
    validate_variant(variant)
    width_multiple = 256 if variant == 'mfmos_motion' else 16
    if height < 16 or width < width_multiple or height % 16 or width % width_multiple:
        raise ValueError(f'{variant} requires H divisible by 16 and W divisible by {width_multiple}')


def backbone_settings(cfg):
    params = cfg.get('mos_model_params') or {}
    variant = validate_variant(params.get('backbone_variant', 'legacy'))
    if variant == 'mfmos_motion':
        if params.get('name') not in {'salsanext', 'salsanext_mos', 'salsanext_temporal_e2e',
                                      'salsanext_residual_stack', 'salsanext_residual_attention'}:
            raise ValueError('mfmos_motion is unsupported for this model')
        mp = cfg.get('model_params') or {}
        validate_grid(int(mp['grid_height']), int(mp['grid_width']), variant)
        if cfg.get('mos_train_params', {}).get('pretrained_path') is not None:
            raise ValueError('mfmos_motion requires training from scratch; legacy MAE transfer is unsupported')
    return variant


def backbone_metadata(cfg):
    variant = backbone_settings(cfg)
    strip = variant == 'mfmos_motion'
    return dict(variant=variant, context_blocks=1 if strip else 3,
                pooling_kernel=[2, 4] if strip else [3, 3],
                pooling_stride=[2, 4] if strip else [2, 2],
                pooling_padding=0 if strip else 1,
                upsample_factor=[2, 4] if strip else [2, 2],
                bottleneck_channels=256,
                dropout=float(cfg.get('mos_model_params', {}).get('dropout', .1)),
                reference_commit=MFMOS_REFERENCE_COMMIT if strip else None)
