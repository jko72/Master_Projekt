"""Shared label-independent temporal E2E input processing for MOS and MAE."""
import numpy as np
import torch
from helper.residual_helper import transform_points
from helper.mos_input import (normalization, normalize_feature_tensor,
                              select_temporal_features, temporal_channel_names)
from temporal_mae_dataset import project_range_features


class TemporalE2EInputMixin:
    def _lmnet_history_path(self, seq, index):
        """A history needs both an existing scan and a finite same-sequence pose."""
        from pathlib import Path
        if index < 0 or index >= len(seq['paths']) or index >= len(seq['poses']):
            return None
        path = self._extract_scan_path(seq['paths'][index])
        if path is None or not Path(path).is_file():
            return None
        try:
            self._pose(seq, index)
        except (ValueError, TypeError):
            return None
        return path

    def _project_lmnet_temporal(self, sample, labels=None, return_clean=False, offsets=None, empty_history=False):
        """Shared label-independent geometry for supervised MOS and MAE."""
        from helper.mos_projection import project_features
        offsets = self.offsets if offsets is None else offsets
        seq = self.sequence_map[sample['seq_id']]
        i = sample['frame_index']
        current_pose = self._pose(seq, i)
        scans, paths, available = [], [], []
        for off in offsets:
            j = i-off
            path = None if empty_history else self._lmnet_history_path(seq, j)
            present = path is not None
            if present:
                aligned = transform_points(self._read_points(path), np.linalg.solve(current_pose, self._pose(seq, j)))
                scans.append(self.augmentation.drop_history(aligned))
            else:
                scans.append(np.empty((0, 4), np.float32))
            paths.append(path if present else '')
            available.append(present)
        scans.append(self._read_points(sample['scan_path']))
        if labels is not None and len(labels) != len(scans[-1]):
            raise ValueError(f'Point/label length mismatch: {sample["scan_path"]}')
        if return_clean:
            scans, labels, details = self.augmentation.raw_scans(scans, labels, return_details=True)
        else:
            scans, labels = self.augmentation.raw_scans(scans, labels)
        projected = [project_features(points, self.H, self.W, self.theta_range,
                                      'intensity' in self.temporal_input_mode) for points in scans]
        features, masks, maps = zip(*projected)
        result = features, masks, maps, labels, paths, available
        return (*result, details) if return_clean else result

    def _load_lmnet_residual_input(self, sample):
        from helper.mos_online import point_labels, is_test
        from helper.mos_projection import project_targets, lmnet_projection
        from helper.residual_helper import compute_residual_target
        if is_test(sample):
            # Only the established temporal input: no clean projections or targets.
            x, valid, dt, _, meta = self._load_lmnet_mae_input(sample)
            return x, valid, dt, None, None, meta
        labels = point_labels(sample)
        features, masks, maps, labels, paths, available, details = self._project_lmnet_temporal(
            sample, labels, return_clean=True)
        clean = [lmnet_projection(points, self.H, self.W,
                 np.rad2deg(self.theta_range[1]), np.rad2deg(self.theta_range[0]))
                 for points in details['clean_scans']]
        target, target_valid, stats = compute_residual_target(
            clean[-1], clean[0], current_input=maps[-1],
            input_original_ids=details['current_original_ids'], history_available=available[0],
            settings=self.auxiliary_settings['residual'], return_diagnostics=True)
        # One range-view augmentation draw for MOS, regression and its validity.
        targets = torch.stack((torch.from_numpy(project_targets(labels, maps[-1])).float(),
                               torch.from_numpy(target), torch.from_numpy(target_valid).float()))
        x, valid, dt, targets, meta = self._finish_lmnet_temporal(
            sample, features, masks, paths, available, targets)
        mask = (targets[2] > 0) & valid[-1]
        auxiliary = dict(task='residual', target=targets[1].masked_fill(~mask, 0),
                         valid_mask=mask, stats=stats)
        return x, valid, dt, targets[0].long(), auxiliary, meta

    def _finish_lmnet_temporal(self, sample, features, masks, paths, available, y=None, offsets=None):
        offsets = self.offsets if offsets is None else offsets
        spec = normalization(self.cfg, self.temporal_input_mode)
        features, masks, y = self.augmentation.range_views(features, masks, y)
        x = torch.stack([normalize_feature_tensor(select_temporal_features(f, self.temporal_input_mode), m, spec)
                         for f, m in zip(features, masks)])
        valid = torch.stack(masks)[:, 0].bool()
        for j, present in enumerate(available):
            if not present:
                x[j].zero_()
                valid[j].zero_()
        if y is not None:
            y = y.masked_fill(~valid[-1], -1)
        dt = torch.tensor([-off/self.scan_rate_hz for off in offsets] + [0.], dtype=torch.float32)
        if not torch.isfinite(x).all():
            raise ValueError(f'Non-finite projection at {sample["scan_path"]}')
        meta = dict(sample, history_paths=paths, previous_offsets=list(offsets),
                    history_available=available, normalization=spec['mode'], projection_mode='lmnet',
                    channel_names=temporal_channel_names(self.temporal_input_mode))
        if len(offsets) == 1:
            meta['sampled_previous_offset'] = offsets[0]
        return x, valid, dt, y, meta

    def _load_lmnet_mae_input(self, sample):
        features, masks, _, _, paths, available = self._project_lmnet_temporal(sample)
        return self._finish_lmnet_temporal(sample, features, masks, paths, available)

    def _load_lmnet_temporal_input(self, sample, offsets=None, empty_history=False):
        from helper.mos_projection import project_targets
        from helper.mos_online import point_labels, is_test
        from helper.mos_cache import check_cache
        from pathlib import Path
        auxiliary = getattr(self, 'include_movable', False)
        online = auxiliary or self.split == 'train' or self.cfg['mos_data_params'].get('online_validation_labels', False)
        labels = None
        if online and not is_test(sample):
            labels = point_labels(sample, include_movable=True) if auxiliary else point_labels(sample)
        features, masks, maps, labels, paths, available = self._project_lmnet_temporal(
            sample, labels, offsets=offsets, empty_history=empty_history)
        if is_test(sample):
            y = None
        elif online:
            y = torch.from_numpy(np.stack([project_targets(labels[:, j], maps[-1]) for j in range(2)])
                                 if auxiliary else project_targets(labels, maps[-1]))
        else:
            check_cache(Path(sample['mos_label_path']).parent, self.cfg, 'labels', sample['seq_dir'])
            y = torch.from_numpy(self._load_mos_label(sample['mos_label_path']).astype(np.int64))
        result = self._finish_lmnet_temporal(sample, features, masks, paths, available, y, offsets=offsets)
        if auxiliary:
            x, valid, dt, targets, meta = result
            mos, movable = (None, None) if targets is None else (targets[0], targets[1])
            return x, valid, dt, mos, movable, meta
        return result

    @staticmethod
    def _read_points(path):
        raw = np.fromfile(path, dtype=np.float32)
        if raw.size % 4:
            raise ValueError(f"Scan has invalid float count: {path}")
        return raw.reshape(-1, 4)

    @staticmethod
    def _pose(seq, index):
        pose = np.asarray(seq["poses"][index], dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"Invalid pose at {seq['seq_id']} frame {index}")
        return pose

    def _load_temporal_input(self, sample, y=None):
        seq = self.sequence_map[sample["seq_id"]]
        i = sample["frame_index"]
        current_pose = self._pose(seq, i)
        scans = []
        paths = []
        for off in self.offsets:
            past_i = i - off
            path = self._extract_scan_path(seq["paths"][past_i])
            points = self._read_points(path)
            transform = np.linalg.solve(current_pose, self._pose(seq, past_i))
            scans.append(self.augmentation.drop_history(transform_points(points, transform)))
            paths.append(path)
        scans.append(self._read_points(sample["scan_path"]))
        paths.append(sample["scan_path"])
        features, masks = zip(*(project_range_features(
            points, self.H, self.W, self.theta_range, self.min_range,
            self.max_range, include_intensity="intensity" in self.temporal_input_mode, explicit_occupancy=True,
        ) for points in scans))
        features, masks, y = self.augmentation.range_views(features, masks, y)
        spec = normalization(self.cfg, self.temporal_input_mode)
        x = torch.stack([normalize_feature_tensor(select_temporal_features(feature, self.temporal_input_mode), mask, spec)
                         for feature, mask in zip(features, masks)])
        valid = torch.stack(masks)[:, 0].bool()
        dt = torch.tensor([-off / self.scan_rate_hz for off in self.offsets] + [0.0], dtype=torch.float32)
        if y is not None:
            y = y.masked_fill(~valid[-1], -1)
        if not torch.isfinite(x).all():
            raise ValueError(f"Non-finite projection at {sample['scan_path']}")
        meta = {"seq_id": sample["seq_id"], "frame_index": i,
                "frame_stem": sample["frame_stem"], "scan_path": sample["scan_path"],
                "history_paths": paths[:-1], "previous_offsets": self.offsets,
                "channel_names": temporal_channel_names(self.temporal_input_mode),
                "normalization": spec["mode"]}
        return x, valid, dt, y, meta
