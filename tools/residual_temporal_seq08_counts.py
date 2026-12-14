"""Model-independent geometry and paired visible-pixel counts for tests 1–3."""

import numpy as np
from scipy.ndimage import distance_transform_cdt, maximum_filter


GROUPS = ('gering', 'mittel', 'hoch', 'fehlend')
CAUSES = ('current_gefiltert', 'current_gewinner_anders', 'history_ungefiltert_leer',
          'history_gefiltert', 'sonstiges')
STRATA = ('gesamt', 'gueltig', *GROUPS, *CAUSES)
OVERLAPS = ('merkmal_current_gefiltert', 'merkmal_current_gewinner_anders',
            'merkmal_history_ungefiltert_leer', 'merkmal_history_gefiltert',
            'history_gewinner_anders_beide_belegt',
            'history_gewinner_anders_bei_gueltigem_vergleich',
            'sonstiges_beide_gefiltert_belegt', 'sonstiges_gefilterte_history_ohne_rohbelegung')
TARGETS = ('fehlend', 'history_ungefiltert_leer')
DISTANCES = ('1', '2', '3–4', '5–8', '9–16', 'kein_hohes_bis_16', 'kein_gueltiges_bis_16')
RADII = (1, 2, 4, 8, 16)
CLASSES = ('Static', 'Moving')
TRANSITIONS = ('tn_tn', 'tn_fp', 'fp_tn', 'fp_fp', 'fn_fn', 'fn_tp', 'tp_fn', 'tp_tp')


def residual_groups(data, low, high):
    support = data['residual_support']
    value = data['mfmos_residual']
    group = np.full(value.shape, GROUPS.index('fehlend'), dtype=np.int8)
    group[support] = 1
    group[support & (value <= low)] = 0
    group[support & (value >= high)] = 2
    no_current = ~data['residual_current_valid']
    other_current = data['residual_current_valid'] & ~data['residual_same_current_winner']
    no_history = ~data['history_valid']
    filtered_history = data['history_valid'] & ~data['residual_history_valid']
    flags = (no_current, other_current, no_history, filtered_history)
    missing = ~support
    cause = np.full(value.shape, -1, dtype=np.int8)
    cause[missing] = 4
    for index, flag in enumerate(flags):
        cause[(cause == 4) & flag] = index
    different_history = (data['history_valid'] & data['residual_history_valid']
                         & ~data['residual_same_history_winner'])
    overlaps = (*(missing & flag for flag in flags), different_history, different_history & support,
                (cause == 4) & data['residual_valid'],
                (cause == 4) & ~data['history_valid'] & data['residual_history_valid'])
    return group, cause, overlaps


def neighborhood(valid, strong):
    """Distances for missing centers, with wrap along azimuth only."""
    limit = RADII[-1]
    padded = np.pad(strong, ((0, 0), (limit, limit)), mode='wrap')
    if padded.any():
        distance = distance_transform_cdt(~padded, metric='chessboard')[:, limit:-limit].copy()
        distance[distance > limit] = limit + 1
    else:
        distance = np.full(valid.shape, limit + 1, dtype=np.int32)
    radius_valid = [maximum_filter(valid, size=2 * radius + 1, mode=('constant', 'wrap'))
                    for radius in RADII]
    # All evaluated centers lack a valid residual, so the center contributes to neither test.
    band = np.searchsorted(RADII, distance).astype(np.int8)
    band[~radius_valid[-1]] = 6
    return band, distance, radius_valid


def bin_counts(index, values, n_groups, n_values):
    return np.bincount(index * n_values + values, minlength=n_groups * n_values).reshape(n_groups, n_values)


def check_equal(actual, expected, description):
    if not np.array_equal(actual, expected):
        raise ValueError(f'Summenprüfung fehlgeschlagen: {description}')


def paired_counts(masked, full, truth, strata, bands, target_masks):
    code = 4 * truth + 2 * masked.astype(np.int8) + full.astype(np.int8)
    rows = np.stack([np.bincount(code[mask], minlength=8) for mask in strata])
    neighbors = np.stack([bin_counts(bands[mask], code[mask], len(DISTANCES), 8) for mask in target_masks])
    expected = []
    for prediction in (masked, full):
        direct = np.stack([np.bincount((2 * truth + prediction)[mask], minlength=4)
                           for mask in strata])
        expected.append(direct)
    reshaped = rows.reshape(-1, 2, 2, 2)
    for reconstructed, direct in zip((reshaped.sum(axis=3), reshaped.sum(axis=2)), expected):
        check_equal(reconstructed.reshape(-1, 4), direct, 'rekonstruierte Konfusionsmatrizen')
    for start, stop, up, down, positive in ((0, 4, 1, 2, (1, 3)), (4, 8, 5, 6, (5, 7))):
        den = rows[:, start:stop].sum(axis=1)
        used = den > 0
        rate = (rows[used, up] - rows[used, down]) / den[used]
        direct_diff = (rows[used][:, positive].sum(axis=1) / den[used]
                       - expected[0][used, (1 if start == 0 else 3)] / den[used])
        if not np.allclose(rate, direct_diff, rtol=0, atol=1e-14):
            raise ValueError('Nettoeffekt und Differenz der direkten Raten weichen ab')
    check_equal(rows[2:6].sum(axis=0), rows[0], 'Residualgruppen ergänzen Gesamt')
    check_equal(rows[6:].sum(axis=0), rows[5], 'Ursachen ergänzen Fehlend')
    check_equal(neighbors.sum(axis=1), rows[[5, 8]], 'Distanzsummen entsprechen den Zielmengen')
    return rows, neighbors


def frame_counts(data, low, high, predictions):
    group, cause, overlaps = residual_groups(data, low, high)
    labeled = data['current_valid'] & (data['gt'] >= 0)
    truth = data['gt'][labeled]
    strata = (np.ones(truth.shape, dtype=bool), (group != 3)[labeled],
              *((group == i)[labeled] for i in range(len(GROUPS))),
              *((cause == i)[labeled] for i in range(len(CAUSES))))
    coverage = np.stack([np.bincount(truth[mask], minlength=2) for mask in strata])
    overlap_counts = np.stack([np.bincount(truth[mask[labeled]], minlength=2) for mask in overlaps])
    check_equal(coverage[2:6].sum(axis=0), coverage[0], 'Gruppen und GT-Nenner')
    check_equal(coverage[6:].sum(axis=0), coverage[5], 'Ursachen und fehlende Vergleiche')
    support = data['residual_support']
    band, nearest, valid = neighborhood(support, group == 2)
    bands = band[labeled]
    targets = (strata[5], strata[8])
    n_bins = np.stack([bin_counts(bands[mask], truth[mask], len(DISTANCES), 2) for mask in targets])
    check_equal(n_bins.sum(axis=1), coverage[[5, 8]], 'Distanzgruppen und GT-Nenner')
    cumulative = np.array([[[np.bincount(truth[target & seen[labeled]], minlength=2)
                              for seen in (v, nearest <= r)] for v, r in zip(valid, RADII)]
                            for target in targets])
    check_equal(cumulative[:, :, 1], np.cumsum(n_bins[:, :len(RADII)], axis=1), 'kumulative starke Nachbarn')
    check_equal(cumulative[:, -1, 0], n_bins[:, :-1].sum(axis=1), 'gültige Nachbarn bei Radius 16')
    paired, n_paired = {}, {}
    for arm, (masked, full) in predictions.items():
        rows, neighbors = paired_counts(masked[labeled], full[labeled], truth, strata, bands, targets)
        check_equal(rows.reshape(len(STRATA), 2, 4).sum(axis=2), coverage, 'GT-Nenner aus Übergängen')
        check_equal(neighbors.reshape(len(TARGETS), len(DISTANCES), 2, 4).sum(axis=3),
                    n_bins, 'Nachbarschaftsnenner aus Übergängen')
        paired[arm], n_paired[arm] = rows.tolist(), neighbors.tolist()
    empty = int((~data['current_valid']).sum())
    ignored = int((data['current_valid'] & ~labeled).sum())
    check_equal(empty + ignored + int(coverage[0].sum()), labeled.size, 'leere/ignorierte/gelabelte Pixel')
    return dict(coverage=coverage.tolist(), overlaps=overlap_counts.tolist(), disjoint=n_bins.tolist(),
                cumulative=cumulative.tolist(), paired=paired, neighbors=n_paired, empty=empty, ignored=ignored)
