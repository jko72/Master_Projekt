"""Reproducible checks for the fixed geometric and paired-count protocol."""

import numpy as np

from analyze_residual_temporal_mos import RANGE_SETTINGS
from helper.residual_helper import compute_residual_image, project_range_for_residual
from residual_temporal_seq08_counts import (RADII, check_equal, frame_counts, neighborhood,
                                           paired_counts, residual_groups)


def selftest():
    low, high = map(np.float32, (0.004103800747543573, 0.21650098264217377))
    data = dict(mfmos_residual=np.array([[0, 0, low, high, .04, 0, 0, 0]], dtype=np.float32),
                residual_support=np.array([[1, 0, 1, 1, 1, 0, 0, 0]], dtype=bool),
                residual_current_valid=np.array([[1, 0, 1, 1, 1, 1, 1, 1]], dtype=bool),
                residual_same_current_winner=np.array([[1, 0, 1, 1, 1, 0, 1, 1]], dtype=bool),
                history_valid=np.array([[1, 0, 1, 1, 1, 0, 0, 1]], dtype=bool),
                residual_history_valid=np.array([[1, 0, 1, 1, 1, 0, 0, 0]], dtype=bool),
                residual_same_history_winner=np.array([[1, 1, 1, 0, 1, 1, 1, 1]], dtype=bool),
                residual_valid=np.array([[1, 0, 1, 1, 1, 0, 0, 0]], dtype=bool))
    groups, causes, overlap = residual_groups(data, float(low), float(high))
    check_equal(groups, [[0, 3, 0, 2, 1, 3, 3, 3]], 'gültige/ungültige Null und inklusive Grenzen')
    check_equal(causes, [[-1, 0, -1, -1, -1, 1, 2, 3]], 'Ursachenpriorität')
    check_equal(np.flatnonzero(overlap[2]), [1, 5, 6], 'überlappende Merkmale')
    check_equal(np.flatnonzero(overlap[5]), [3], 'abweichender History-Gewinner zählt separat')

    shape = (64, 2048)
    strong = np.zeros(shape, dtype=bool)
    strong[0, -1] = True
    valid = strong.copy()
    valid[-1, 40] = True
    band, d, cumulative = neighborhood(valid, strong)
    check_equal(d[0, [0, 1, 2, 3, 4, 7, 8, 15, 16]], [1, 2, 3, 4, 5, 8, 9, 16, 17], 'Azimut-Naht/Grenzen')
    check_equal(d[[1, 2, 4, 8, 16, 17, 63], 0], [1, 2, 4, 8, 16, 17, 17], 'vertikale Grenze')
    check_equal(band[0, [0, 1, 3, 7, 15, 16]], [0, 1, 2, 3, 4, 6], 'disjunkte Distanzgruppen')
    check_equal(band[-1, [0, 39, 56, 57]], [6, 5, 5, 6], 'gültig, aber kein starkes Residual')
    for r, near in zip(RADII, cumulative):
        check_equal([near[0, r-1], near[0, r], near[-1, 40+r], near[-1, 41+r]], [1, 0, 1, 0],
                    f'exakter Radius {r}')
    # Compare sampled pixels against a direct application of the stated distance.
    rng = np.random.default_rng(42)
    strong = np.zeros(shape, dtype=bool)
    strong[rng.integers(shape[0], size=20), rng.integers(shape[1], size=20)] = True
    band, distances, _ = neighborhood(strong, strong)
    y, x = np.where(strong)
    for iy, ix in zip(rng.integers(shape[0], size=100), rng.integers(shape[1], size=100)):
        dx = np.abs(x-ix)
        expected = min(17, int(np.maximum(np.minimum(dx, shape[1]-dx), np.abs(y-iy)).min()))
        check_equal(distances[iy, ix], expected, 'Chebyshev gegen direkte Referenz')

    truth = np.repeat([0, 1], 4)
    mask = np.tile([False, False, True, True], 2)
    full = np.tile([False, True, False, True], 2)
    all_pixels, none = np.ones(8, dtype=bool), np.zeros(8, dtype=bool)
    rows, neighbors = paired_counts(mask, full, truth, (all_pixels, none, none, none, none, all_pixels,
                                    none, none, all_pixels, none, none), np.zeros(8, dtype=np.int8),
                                    (all_pixels, all_pixels))
    check_equal(rows[0], np.ones(8), 'alle acht Wechsel in maskiert → korrekt')
    check_equal(neighbors[:, 0], np.ones((2, 8)), 'Teilmenge ohne Doppelzählung')
    synthetic = dict(data, gt=truth[None, :], current_valid=all_pixels[None, :])
    frame_counts(synthetic, float(low), float(high), {'A': (mask[None, :], full[None, :])})

    cfg = dict(model_params=dict(grid_height=64, grid_width=2048, FOV_UP=3., FOV_DOWN=-25.),
               mos_data_params=dict(projection_mode='lmnet'), residual_params=RANGE_SETTINGS)
    current = np.array([[10, 0, 0, 1], [2, 0, 0, 1], [0, 50, 0, 1], [-10, 0, 0, 1]], np.float32)
    raw = current[[0, 2]].copy()
    raw[0, 0] = 9
    pose = np.eye(4)
    pose[0, 3] = 1
    projected = project_range_for_residual(current, cfg)
    result, valid = compute_residual_image(current, raw, np.eye(4), pose, cfg, 8,
                                           return_valid=True, current_range=projected)
    check_equal(np.count_nonzero(projected), 2, 'exakte Grenzen 2 und 50 m vor Pixelbelegung')
    check_equal(valid.sum(), 1, 'egokompensierte Projektion des historischen Punktes')
    check_equal(result[valid], [0], 'gültiger Nullvergleich')
    check_equal(np.count_nonzero(result[~valid]), 0, 'Nullfüllung außerhalb der Gültigkeit')
    print('[Selbsttest] Projektion, Nullwerte, feste Grenzen, Ursachen, acht Übergänge und Nachbarschaft geprüft',
          flush=True)
