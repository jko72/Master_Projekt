"""Fixed evaluation inputs and exact, disk-backed pooled AP for Sequence 08."""

import json
from pathlib import Path

import numpy as np
import torch

from evaluate_mos_benchmark import apply_temporal_ablation, temporal_input
from helper.history_testbed import file_sha256
from helper.mos_benchmark_eval import read_point_gt, read_scan
from helper.mos_point_projection import ProjectionConfig, original_points_to_pixels
from temporal_c_resolution import MODES, ValidationInputs


BLOCK_SIZE = 100
SEEDS = (42, 43)
SUBSETS = ('diagnostic', 'other', 'all')
RANK_DTYPE = np.dtype([('score', '<f4'), ('positive', '<u4'), ('negative', '<u4')])


def original_frames(comparison, comparison_manifest):
    entries = comparison_manifest['variants']['C_4x32']['logit_files']
    frames = {entry['current_frame']: entry for entry in entries}
    if len(frames) != 48 or len(entries) != 48:
        raise ValueError(f'Expected the 48 original diagnostic frames in {comparison}')
    for arm in comparison_manifest['variants'].values():
        if [(e['current_frame'], e['history_frames']) for e in arm['logit_files']] != [
                (e['current_frame'], e['history_frames']) for e in entries]:
            raise ValueError('The original comparison did not use a single donor and frame order')
    return frames


def freeze_frame_manifest(reader, diagnostics):
    if [int(scan.stem) for scan in reader.scans] != list(range(len(reader.scans))):
        raise ValueError('Sequence 08 must contain contiguous original frame IDs')
    labels = reader.sequence / 'labels'
    offset = reader.offset
    available = []
    skipped = []
    for current, scan in enumerate(reader.scans):
        reason = None
        if current < offset:
            reason = 'no_history_at_offset_8'
        elif not (labels / f'{scan.stem}.label').is_file():
            reason = 'missing_current_ground_truth'
        if reason is None:
            available.append(current)
        else:
            skipped.append(dict(current_frame=current, scan=scan.name, reason=reason))
    if not set(diagnostics).issubset(available):
        raise ValueError('Cannot reproduce every diagnostic frame')
    shift = len(available) // 2
    if shift < 1000:
        raise ValueError('The available sequence is too short for the specified separated donor rule')
    rows = []
    for i, current in enumerate(available):
        past = current - offset
        if current in diagnostics:
            info = diagnostics[current]
            true, missing, donor = info['history_frames']
            if true != past or missing is not None or info['donor_current_frame'] != donor + offset:
                raise ValueError(f'Invalid historical donor metadata for {current}')
        else:
            donor = available[(i + shift) % len(available)] - offset
        donor_current = donor + offset
        if donor < 0 or donor_current >= len(reader.scans) or donor == past:
            raise ValueError(f'Invalid donor for {current}')
        block_start = (current // BLOCK_SIZE) * BLOCK_SIZE
        rows.append(dict(sequence='08', current_frame=current, history_frame=past,
                         donor_history_frame=donor, donor_current_frame=donor_current,
                         donor_current_gap_frames=abs(donor_current-current),
                         donor_history_to_current_gap_frames=abs(donor-current),
                         subset='diagnostic' if current in diagnostics else 'other',
                         block=f'{block_start:06d}', block_first_frame=block_start,
                         block_last_frame=min(block_start+BLOCK_SIZE-1, len(reader.scans)-1),
                         diagnostic_clip=diagnostics.get(current, {}).get('clip')))
    return dict(sequence='08', n_source_frames=len(reader.scans), history_offset=offset,
                scan_rate_hz=reader.cfg['mos_data_params']['scan_rate_hz'], block_size=BLOCK_SIZE,
                block_rule='fixed original frame IDs [0,99], [100,199], ...',
                donor_rule='diagnostics keep original IDs; other frames take the history of the eligible Current cyclically shifted by floor(N/2)',
                donor_shift_in_eligible_order=shift,
                donor_alignment='ego-align donor History to its donor Current (donor_history_frame + 8); retain the target Current and nominal dt',
                source=dict(sequence_dir=str(reader.sequence),
                            poses_sha256=file_sha256(reader.sequence/'poses.txt'),
                            calib_sha256=file_sha256(reader.sequence/'calib.txt')),
                skipped_frames=skipped, rows=rows)


class SequenceInputs(ValidationInputs):
    def __init__(self, dataset, cfg, archived, fixed=None):
        super().__init__(dataset, cfg, archived)
        if fixed is not None:
            if (fixed['n_source_frames'] != len(self.scans)
                    or fixed['source']['poses_sha256'] != file_sha256(self.sequence/'poses.txt')
                    or fixed['source']['calib_sha256'] != file_sha256(self.sequence/'calib.txt')):
                raise ValueError('Sequence metadata differs from the frozen manifest')
        self.spec = ProjectionConfig(*self.projection, projection_mode='lmnet')

    def read_row(self, row):
        current = row['current_frame']
        if row['subset'] == 'diagnostic':
            if row['donor_history_frame'] != int(self.archived[current, 'alternate_history']['donor_frame']):
                raise ValueError('Diagnostic donor changed')
            cases = super().inputs(current)
            basis, _ = super().point_basis(current, cases['full'])
            rows, cols, target = basis['rows'], basis['cols'], basis['target']
        else:
            actual, missing = temporal_input(self.scans, current, self.poses, self.cfg, 'strict', True)
            donor, donor_missing = temporal_input(self.scans, row['donor_current_frame'], self.poses,
                                                  self.cfg, 'strict', True)
            if missing or donor_missing:
                raise ValueError(f'Unexpected missing History for {current}')
            x, valid, dt = actual
            donor_x, donor_valid, _ = donor
            alternate = (torch.cat((donor_x[:, :1], x[:, -1:]), dim=1),
                         torch.cat((donor_valid[:, :1], valid[:, -1:]), dim=1), dt)
            cases = dict(zip(MODES, (actual, apply_temporal_ablation(actual, 'mask_history'), alternate)))
            points = read_scan(self.scans[current])
            target = read_point_gt(self.sequence/'labels'/f'{current:06d}.label', len(points))
            y, x, usable = original_points_to_pixels(points, self.spec)
            scored = usable & (target >= 0)
            rows, cols, target = y[scored], x[scored], target[scored]
            basis = None
        if not (cases['full'][1][0, 0].any() and cases['alternate_history'][1][0, 0].any()):
            raise ValueError(f'Real and donor History must be occupied for {current}')
        bins = rows.astype(np.int32)*self.spec.width+cols
        number = self.spec.height*self.spec.width
        positives = np.bincount(bins[target == 1], minlength=number).astype(np.uint32)
        negatives = np.bincount(bins[target == 0], minlength=number).astype(np.uint32)
        return cases, positives, negatives, basis


def weighted_counts(predict_moving, positives, negatives):
    tp = int(positives[predict_moving].sum())
    fp = int(negatives[predict_moving].sum())
    p, n = int(positives.sum()), int(negatives.sum())
    return dict(tp_moving=tp, fp_moving=fp, fn_moving=p-tp, tn_static=n-fp, n_gt_valid=p+n)


class ExactAPSpool:
    """Keep one Float32 margin per scored pixel, weighted by original point counts.

    Only scores of positive points can change recall. Use their exact distinct
    thresholds for the ranking, and stream all points into those thresholds.
    """

    def __init__(self, directory):
        directory.mkdir()
        self.files = {split: directory / f'{split}.bin' for split in SUBSETS[:2]}
        self.handles = {split: path.open('wb') for split, path in self.files.items()}
        self.positive_scores = []
        self.n_positive = {split: 0 for split in SUBSETS[:2]}

    def append(self, split, scores, positive, negative):
        active = (positive + negative) > 0
        chunk = np.empty(int(active.sum()), RANK_DTYPE)
        chunk['score'] = scores[active]
        chunk['positive'], chunk['negative'] = positive[active], negative[active]
        chunk.tofile(self.handles[split])
        self.positive_scores.append(scores[positive > 0])
        self.n_positive[split] += int(positive.sum())

    def close(self):
        for handle in self.handles.values():
            handle.close()

    @staticmethod
    def ap(positive_counts, total_counts):
        if not (number := int(positive_counts.sum())):
            return None
        tp = np.cumsum(positive_counts[::-1], dtype=np.int64)
        total = np.cumsum(total_counts[::-1], dtype=np.int64)
        return float(np.dot(positive_counts[::-1], tp/np.maximum(total, 1)) / number)

    def finish(self):
        self.close()
        if not sum(self.n_positive.values()):
            return dict.fromkeys(SUBSETS)
        thresholds = np.unique(np.concatenate(self.positive_scores))
        width = len(thresholds)
        histograms = {}
        for split, path in self.files.items():
            positive = np.zeros(width, dtype=np.int64)
            total = np.zeros(width, dtype=np.int64)
            with path.open('rb') as handle:
                while len(chunk := np.fromfile(handle, dtype=RANK_DTYPE, count=524288)):
                    bins = np.searchsorted(thresholds, chunk['score'], side='right')-1
                    active = bins >= 0
                    pos = chunk['positive'] > 0
                    positive += np.bincount(bins[pos], weights=chunk['positive'][pos], minlength=width).astype(np.int64)
                    total += np.bincount(bins[active], weights=(chunk['positive']+chunk['negative'])[active],
                                         minlength=width).astype(np.int64)
            if int(positive.sum()) != self.n_positive[split]:
                raise ValueError('AP ranking lost positive points')
            histograms[split] = (positive, total)
        histograms['all'] = tuple(a+b for a, b in zip(histograms['diagnostic'], histograms['other']))
        return {key: self.ap(*hist) for key, hist in histograms.items()}


def load_json(path):
    return json.loads(Path(path).read_text())
