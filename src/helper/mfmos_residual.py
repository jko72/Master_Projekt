"""Pinned MF-MOS residual input protocol, separate from auxiliary regression."""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_COMMIT = '0c702445a39b978efc107cf7d0a2a33246f857ba'
MODEL_NAMES = {'salsanext_residual_stack', 'salsanext_residual_attention'}
PROBABILITIES = (.5, .25, .25)
ALL_OFFSETS = tuple(sorted({1 + stride*i for stride in (1, 2, 3) for i in range(8)}))


def is_residual_model(cfg):
    return cfg.get('mos_model_params', {}).get('name') in MODEL_NAMES


def offset_group(stride):
    if type(stride) is not int or stride not in (1, 2, 3):
        raise ValueError('MF-MOS stride must be 1, 2 or 3')
    return [1 + stride*i for i in range(8)]


def resolve_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def settings(cfg):
    data = cfg.get('mos_data_params', {})
    value = data.get('mfmos_residual', {})
    allowed = {'train_manifest', 'train_manifest_sha256', 'cache_folder_template', 'eval_stride',
               'reference_commit', 'evaluation_only', 'cache_root'}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError('Unknown MF-MOS residual settings')
    result = {**dict(train_manifest='third_party/mfmos/train_split_dynamic_pointnumber.txt',
                     cache_folder_template='residual_images_mfmos_v1_{offset}', eval_stride=3,
                     reference_commit=REFERENCE_COMMIT, evaluation_only=False), **value}
    result['cache_root'] = os.environ.get('MFMOS_CACHE_ROOT') or result.get('cache_root')
    if result['cache_root'] is not None:
        root = Path(result['cache_root']).expanduser()
        if not root.is_absolute():
            raise ValueError('MF-MOS cache_root must be absolute')
        result['cache_root'] = str(root)
    offset_group(result['eval_stride'])
    if result['reference_commit'] != REFERENCE_COMMIT:
        raise ValueError('Unsupported MF-MOS reference commit')
    template = result['cache_folder_template']
    if not isinstance(template, str) or '{offset}' not in template or any(
            Path(template.format(offset=k)).name != template.format(offset=k) for k in ALL_OFFSETS):
        raise ValueError('MF-MOS cache template must be a folder name containing {offset}')
    path = resolve_path(result['train_manifest'])
    result['train_manifest'] = str(path)
    result['train_manifest_sha256'] = file_sha256(path)
    if value.get('train_manifest_sha256', result['train_manifest_sha256']) != result['train_manifest_sha256']:
        raise ValueError('MF-MOS training manifest checksum mismatch')
    return result


def validate_config(cfg):
    """Validate only opt-in models; never mutate legacy configuration dictionaries."""
    if not is_residual_model(cfg):
        return
    data, model = cfg['mos_data_params'], cfg['mos_model_params']
    from helper.mos_projection import projection_mode
    from helper.mos_augmentation import augmentation_settings
    if projection_mode(cfg) != 'lmnet' or data.get('input_mode') != 'residual':
        raise ValueError('Residual-only models require LMNet projection and input_mode=residual')
    if data.get('normalization', 'none') != 'none' or data.get('ignore_index', -1) != -1:
        raise ValueError('Residual-only requires normalization=none and ignore_index=-1')
    if augmentation_settings(cfg.get('mos_augmentation'), 'residual')['enabled']:
        raise ValueError('Cached residuals require geometric augmentation disabled; stride augmentation is automatic')
    if data.get('previous_offsets') or data.get('temporal_offset_sampling', {}).get('enabled', False):
        raise ValueError('Residual-only uses residual offsets, not temporal previous_offsets/sampling')
    if cfg.get('mos_auxiliary', {}).get('enabled', False) or model.get('semantic_fusion', 'none') != 'none':
        raise ValueError('Residual-only excludes auxiliary heads and semantic gates')
    expected = 8 if model['name'] == 'salsanext_residual_stack' else 1
    if model.get('in_channels') != expected or model.get('num_classes', 2) != 2:
        raise ValueError(f'Residual model requires in_channels={expected} and num_classes=2')
    if model.get('fusion', 'bottleneck_only') != 'bottleneck_only':
        raise ValueError('Only bottleneck_only residual fusion is implemented')
    if not math.isfinite(float(data.get('scan_rate_hz', 10))) or float(data.get('scan_rate_hz', 10)) <= 0:
        raise ValueError('scan_rate_hz must be positive and finite')
    if cfg.get('mos_train_params', {}).get('pretrained_path') is not None:
        raise ValueError('Residual-only starts from scratch; temporal MAE transfer is unsupported')
    rp = cfg.get('residual_params', {})
    if (rp.get('min_range', 2), rp.get('max_range', 50), rp.get('normalize', True),
            rp.get('invalid_value', 0)) != (2, 50, True, 0):
        raise ValueError('MF-MOS requires normalized residuals, 2<range<50 and invalid_value=0')
    settings(cfg)


def train_frames(spec, sequences):
    result = {str(s).zfill(2): set() for s in sequences}
    for line in Path(spec['train_manifest']).read_text().splitlines():
        if not line.strip():
            continue
        seq, frame, _count = line.split()
        if seq in result:
            if frame in result[seq]:
                raise ValueError(f'Duplicate MF-MOS target frame: {seq}/{frame}')
            result[seq].add(frame)
    if any(not frames for frames in result.values()):
        raise ValueError('MF-MOS manifest lacks a requested training sequence')
    return result


def load_sequences(root, seq_ids):
    """Load requested sequences only, with strict calibration and unfiltered frame indices."""
    from helper.egoMotion_compensation_calib import parse_calibration, parse_poses
    sequences = []
    root = Path(root)
    for seq_id in sorted({str(s).zfill(2) for s in seq_ids}):
        directory = root/seq_id
        calibration = parse_calibration(str(directory/'calib.txt'))
        if 'Tr' not in calibration:
            raise ValueError(f'Missing Tr calibration: {directory}')
        poses = parse_poses(str(directory/'poses.txt'), calibration)
        paths = [(str(p), str(directory/'labels'/(p.stem+'.label'))) for p in sorted((directory/'velodyne').glob('*.bin'))]
        if not paths or len(paths) != len(poses) or any(int(Path(p[0]).stem) != i for i, p in enumerate(paths)):
            raise ValueError(f'Expected contiguous frame IDs and one pose per scan: {directory}')
        if not np.isfinite(np.asarray(poses)).all() or not np.isfinite(calibration['Tr']).all():
            raise ValueError(f'Non-finite poses/calibration: {directory}')
        sequences.append(dict(seq_id=seq_id, paths=paths, poses=poses))
    return sequences


def sampled_stride(seed, epoch, seq, frame):
    # Per-sample deterministic draw: independent of model RNG, workers and DDP rank.
    digest = hashlib.sha256(f'{seed}:{epoch}:{seq}:{frame}'.encode()).digest()
    value = int.from_bytes(digest[:8], 'big') / 2**64
    return 1 if value < .5 else (2 if value < .75 else 3)


def cache_directory(seq_dir, spec, offset):
    base = Path(spec['cache_root']) / Path(seq_dir).name if spec.get('cache_root') else Path(seq_dir)
    return base / spec['cache_folder_template'].format(offset=offset)


@lru_cache(maxsize=256)
def _source_hash(path, size, mtime_ns):
    return file_sha256(path)


def cache_manifest(cfg, seq_dir, offset):
    mp = cfg['model_params']
    sources = {}
    for name in ('poses.txt', 'calib.txt'):
        path = Path(seq_dir) / name
        stat = path.stat()
        sources[name] = _source_hash(str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    return dict(version='mfmos_residual_v1', reference_commit=REFERENCE_COMMIT, offset=int(offset),
                height=int(mp['grid_height']), width=int(mp['grid_width']),
                fov_up=float(mp.get('FOV_UP', 3)), fov_down=float(mp.get('FOV_DOWN', -25)),
                min_range=2., max_range=50., filter_before_collision=True, normalized=True,
                invalid_value=0., storage='float32_residual_bool_valid_npz', sources=sources,
                pose_convention='inv(current_velodyne_pose)@past_velodyne_pose')


@lru_cache(maxsize=512)
def _read_manifest(path, size, mtime_ns):
    return json.loads(Path(path).read_text())


def check_cache(cfg, seq_dir, spec, offset, create=False):
    directory = cache_directory(seq_dir, spec, offset)
    path = directory / 'manifest.json'
    expected = cache_manifest(cfg, seq_dir, offset)
    if path.exists():
        stat = path.stat()
        if _read_manifest(str(path.resolve()), stat.st_size, stat.st_mtime_ns) != expected:
            raise ValueError(f'Incompatible MF-MOS cache: {path}')
    elif create:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError(f'Refusing unversioned MF-MOS cache: {directory}')
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(expected, indent=2) + '\n')
    else:
        raise FileNotFoundError(f'MF-MOS cache missing: {path}; run tools/generate_mfmos_residuals.py first')
    return directory


def save_residual(path, residual, valid):
    """Atomic per-frame write; an interrupted job cannot leave a valid-looking partial NPZ."""
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix=path.stem+'-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            np.savez(handle, residual=np.asarray(residual, np.float32), valid=np.asarray(valid, bool))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_residual(path, shape):
    with np.load(path, allow_pickle=False) as data:
        residual, valid = data['residual'], data['valid']
    if residual.shape != shape or valid.shape != shape or residual.dtype != np.float32 or valid.dtype != bool:
        raise ValueError(f'Invalid MF-MOS residual shape/dtype: {path}')
    if not np.isfinite(residual).all() or (residual < 0).any() or (residual[~valid] != 0).any():
        raise ValueError(f'Invalid MF-MOS residual values: {path}')
    return residual, valid
