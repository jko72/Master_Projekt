"""Validated, opt-in Current/History fusion; old configs select attention."""
import math
from numbers import Real

TEMPORAL_FUSIONS = ('cross_attention', 'concat_mlp')


def validate_temporal_fusion(value):
    if value not in TEMPORAL_FUSIONS:
        raise ValueError(f'temporal_fusion must be one of {TEMPORAL_FUSIONS}')
    return value


def temporal_fusion_settings(cfg):
    from mos_models.salsanext_temporal_delta import DELTA_MODELS

    params = cfg.get('mos_model_params') or {}
    value = validate_temporal_fusion(params.get('temporal_fusion', 'cross_attention'))
    if {'gamma_init','temporal_skip2'} & params.keys():
        if params.get('name')!='salsanext_temporal_e2e' or value!='cross_attention':
            raise ValueError('gamma_init/temporal_skip2 require temporal E2E cross_attention')
        gamma=params.get('gamma_init',1e-3)
        if isinstance(gamma,bool) or not isinstance(gamma,Real) or not math.isfinite(gamma) or gamma<0:
            raise ValueError('gamma_init must be finite and nonnegative')
        skip=params.get('temporal_skip2',False)
        if type(skip) is not bool or (skip and params.get('backbone_variant','legacy')!='mfmos_motion'):
            raise ValueError('temporal_skip2 must be boolean and requires mfmos_motion when enabled')
    if 'temporal_fusion' in params and params.get('name') not in ('salsanext_temporal_e2e', *DELTA_MODELS):
        raise ValueError('temporal_fusion is only supported by SalsaNext temporal E2E and delta models')
    if value == 'concat_mlp':
        if params.get('name') in DELTA_MODELS:
            raise ValueError('SalsaNext delta models require cross_attention')
        data = cfg.get('mos_data_params') or {}
        offsets = data.get('previous_offsets', [])
        if (not isinstance(offsets, (tuple, list)) or len(offsets) != 1
                or isinstance(offsets[0], bool) or not isinstance(offsets[0], int) or offsets[0] <= 0):
            raise ValueError('concat_mlp requires exactly one fixed positive previous_offset')
        from helper.temporal_offset_sampling import validate_temporal_offset_sampling
        if validate_temporal_offset_sampling(cfg).get('enabled', False):
            raise ValueError('concat_mlp requires fixed offsets; temporal offset sampling is unsupported')
        if params.get('num_classes', 2) != 2 or params.get('fusion', 'bottleneck_only') != 'bottleneck_only':
            raise ValueError('concat_mlp requires binary MOS and bottleneck_only fusion')
    return value
