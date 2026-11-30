"""Temporal residual-channel interventions.

Effects are conditional on the trained checkpoint and the replacement rule.
They are not additive causal contributions or training-seed uncertainty.
"""
from __future__ import annotations

import numpy as np


def intervention_names():
    return (['full'] + [f'drop_{i}' for i in range(1, 9)]
            + [f'neighbor_{i}' for i in range(1, 9)]
            + ['only_1', 'only_4', 'only_8', 'short_1_4', 'long_5_8',
               'repeat_1', 'repeat_8', 'zero_all'])


def intervene(x, name):
    """Keep the eight input slots and current occupancy fixed; never edit x."""
    if x.ndim != 4 or x.shape[1] != 8:
        raise ValueError('Expected [B,8,H,W] residuals')
    y = x.clone()
    if name == 'full':
        return y
    if name.startswith('drop_'):
        k = int(name.split('_')[1]) - 1
        if not 0 <= k < 8:
            raise ValueError(name)
        y[:, k] = 0
    elif name.startswith('neighbor_'):
        k = int(name.split('_')[1]) - 1
        if not 0 <= k < 8:
            raise ValueError(name)
        # Nearest lag, resolving the tie toward the shorter lag.
        donor = 1 if k == 0 else k - 1
        y[:, k] = x[:, donor]
    elif name.startswith('only_'):
        k = int(name.split('_')[1]) - 1
        if not 0 <= k < 8:
            raise ValueError(name)
        y.zero_(); y[:, k] = x[:, k]
    elif name == 'short_1_4':
        y[:, 4:] = 0
    elif name == 'long_5_8':
        y[:, :4] = 0
    elif name in ('repeat_1', 'repeat_8'):
        k = 0 if name == 'repeat_1' else 7
        y = x[:, k:k+1].expand_as(x).clone()
    elif name == 'zero_all':
        y.zero_()
    else:
        raise ValueError(name)
    return y


def iou_from_counts(counts):
    """Counts order TP, FP, FN, TN. Pool counts before taking their ratio."""
    a = np.asarray(counts, dtype=np.float64)
    denominator = a[..., 0] + a[..., 1] + a[..., 2]
    return np.divide(a[..., 0], denominator,
                     out=np.full_like(denominator, np.nan), where=denominator > 0)
