"""CUDA preparation parity, including a CPU execution of the tensor kernel."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]
from helper import mfmos_residual as protocol
from helper.mfmos_residual_torch import TorchResidualComputer
from helper.residual_helper import project_range_for_residual, transform_points, compute_residual_image
import generate_mfmos_residuals as preparation
from test_mfmos_residual import config, make_fixture


class TensorResidualTests(unittest.TestCase):
    def check_projection(self, device):
        cfg = config()
        cfg['model_params'].update(grid_height=64, grid_width=2048)
        rng = np.random.default_rng(123)
        scans = [rng.normal(size=(130000, 4)).astype(np.float32)*20,
                 np.array([[1,0,0,0], [2,0,0,0], [10,0,0,0], [50,0,0,0],
                           [-10,0,0,0], [0,0,10,0], [np.nan,0,0,0]], np.float32),
                 np.empty((0,4), np.float32)]
        matrix = np.eye(4)
        angle = .127
        matrix[:2,:2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        matrix[:3,3] = [.123, -.25, .71]
        transforms = [matrix, np.eye(4), np.eye(4)]
        computer = TorchResidualComputer(cfg, device)
        actual = computer.project(scans, transforms).cpu().numpy()
        for slot, (scan, transform) in enumerate(zip(scans, transforms)):
            expected = project_range_for_residual(transform_points(scan, transform), cfg)
            np.testing.assert_array_equal(actual[slot] > 0, expected > 0)
            np.testing.assert_allclose(actual[slot], expected, atol=2e-6, rtol=1e-5)
        self.assertGreater(computer.corrected_points, 0)

    def test_tensor_projection_cpu(self):
        self.check_projection('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_tensor_projection_cuda(self):
        self.check_projection('cuda')

    def test_compute_and_read_only_verification(self):
        with tempfile.TemporaryDirectory(prefix='mfmos-cuda-') as temporary:
            cfg, _ = make_fixture(Path(temporary)/'sequences')
            seq = protocol.load_sequences(cfg['dataset_path'], ['08'])[0]
            def load(index):
                return np.fromfile(seq['paths'][index][0], dtype=np.float32).reshape(-1,4)
            offsets = protocol.offset_group(3)
            computer = TorchResidualComputer(cfg, 'cpu')
            report = preparation.verify_cuda(cfg, seq, list(range(24)), offsets, computer, load)
            self.assertEqual(report['verified_frames'], [22, 23])
            # Exercise full CLI verification without requiring a GPU on this host.
            with patch('helper.mfmos_residual_torch.TorchResidualComputer',
                       side_effect=lambda cfg: TorchResidualComputer(cfg, 'cpu')):
                path = Path(temporary)/'sequences'/'config.yaml'
                preparation.main(['--cfg_path', str(path), '--splits', 'val', '--device', 'cuda', '--verify-only'])
            self.assertFalse(list(Path(temporary).rglob('*.npz')))
            self.assertFalse(list(Path(temporary).rglob('manifest.json')))
            # A mismatching mask must abort instead of generating incompatible caches.
            class BadComputer:
                corrected_points = 0
                device = torch.device('cpu')
                def compute(self, *args):
                    values, valid = computer.compute(*args)
                    valid[:,0,0] = ~valid[:,0,0]
                    return values, valid
            with self.assertRaisesRegex(RuntimeError, 'validity mismatch'):
                preparation.verify_cuda(cfg, seq, [23], offsets, BadComputer(), load)

    def test_cuda_cache_matches_cpu_cache(self):
        with tempfile.TemporaryDirectory(prefix='mfmos-cuda-cache-') as temporary:
            cfg, _ = make_fixture(Path(temporary)/'sequences')
            seq = protocol.load_sequences(cfg['dataset_path'], ['08'])[0]
            offsets = protocol.offset_group(3)
            cpu_cfg = copy.deepcopy(cfg)
            gpu_cfg = copy.deepcopy(cfg)
            cpu_cfg['mos_data_params']['mfmos_residual']['cache_root'] = temporary+'/cpu'
            gpu_cfg['mos_data_params']['mfmos_residual']['cache_root'] = temporary+'/gpu'
            preparation.prepare_sequence((cpu_cfg, seq, [0,1,23], offsets, False))
            with patch('helper.mfmos_residual_torch.TorchResidualComputer',
                       side_effect=lambda cfg: TorchResidualComputer(cfg, 'cpu')):
                preparation.prepare_sequence((gpu_cfg, seq, [0,1,23], offsets, False, 'cuda', False))
            for path in Path(temporary+'/cpu').rglob('*.npz'):
                with np.load(path) as expected, np.load(Path(temporary+'/gpu')/path.relative_to(temporary+'/cpu')) as actual:
                    np.testing.assert_array_equal(actual['valid'], expected['valid'])
                    np.testing.assert_allclose(actual['residual'], expected['residual'], atol=2e-6, rtol=1e-5)

    def test_cli_rejects_multiple_cuda_workers(self):
        with self.assertRaises(SystemExit):
            preparation.main(['--cfg_path', 'unused', '--device', 'cuda', '--workers', '2'])

    def test_parallel_cpu_preparation_still_supported(self):
        with tempfile.TemporaryDirectory(prefix='mfmos-cpu-workers-') as temporary:
            _, path = make_fixture(Path(temporary)/'sequences')
            result = preparation.main(['--cfg_path', str(path), '--workers', '2', '--max-frames', '1'])
            self.assertEqual(sum(row['written'] for row in result), 24)


if __name__ == '__main__':
    unittest.main()
