"""Range-only must preserve the reference's range, geometry and training path."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]
from helper.mos_input import normalization
from temporal_mos_e2e_dataset import TemporalMOSE2EDataset
from test_temporal_mos_offset_sampling import fixture
from evaluate_mos_benchmark import temporal_input
import train_temporal_mos_e2e as trainer

CONFIG = ROOT/'src/configs/mos_semanticKitti_temporal_e2e_mfmos_motion_range_only.yaml'
BASE = ROOT/'src/configs/mos_semanticKitti_temporal_e2e_mfmos_motion.yaml'


class RangeOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_config_diff_is_only_input_and_run_name(self):
        base = yaml.safe_load(BASE.read_text())
        new = yaml.safe_load(CONFIG.read_text())
        new['mos_data_params']['input_mode'] = base['mos_data_params']['input_mode']
        new['mos_model_params']['in_channels'] = base['mos_model_params']['in_channels']
        new['mos_log_params']['run_name'] = base['mos_log_params']['run_name']
        self.assertEqual(new, base)
        _, cfg = trainer.read_config(CONFIG)
        self.assertEqual(normalization(cfg, 'range'), dict(
            mode='paper_normalization', mean={'range':12.12}, std={'range':12.32}))

    def test_range_matches_reference_and_benchmark_with_missing_and_real_history(self):
        cfg = yaml.safe_load(CONFIG.read_text())
        cfg['model_params'].update(grid_height=32, grid_width=256)
        original = deepcopy(cfg)
        original['mos_data_params']['input_mode'] = 'range_xyz_intensity'
        original['mos_model_params']['in_channels'] = 5
        with tempfile.TemporaryDirectory() as directory:
            seq = fixture(directory, count=12)
            data = TemporalMOSE2EDataset([seq],cfg,'train')
            reference = TemporalMOSE2EDataset([seq],original,'train')
            self.assertEqual(len(data),len(reference))
            for i in (0,7,8,11):
                x, valid, dt, target, meta = data[i]
                rx, rv, rd, ry, _ = reference[i]
                self.assertEqual(tuple(x.shape),(2,1,32,256))
                torch.testing.assert_close(x,rx[:,3:4],rtol=0,atol=0)
                self.assertTrue(torch.equal(valid,rv) and torch.equal(dt,rd) and torch.equal(target,ry))
                self.assertEqual(meta['channel_names'],['range'])
                inputs, missing, physical_range = temporal_input(
                    [Path(p) for p in seq['paths']],i,seq['poses'],cfg,'strict',True,True)
                torch.testing.assert_close(inputs[0][0],x,rtol=0,atol=0)
                self.assertTrue(torch.equal(inputs[1][0],valid) and torch.equal(inputs[2][0],dt))
                self.assertEqual(missing,i<8)
                expected = rx[-1,3]*12.32+12.12
                np.testing.assert_allclose(physical_range[valid[-1]],expected.numpy()[valid[-1]],atol=2e-6)
                if i<8:
                    self.assertFalse(x[0].any() or valid[0].any())
                else:
                    self.assertTrue(valid[0].any())

    def test_real_optimizer_step_and_checkpoint_reload(self):
        cfg = yaml.safe_load(CONFIG.read_text())
        cfg['model_params'].update(grid_height=32,grid_width=256)
        cfg['mos_train_params'].update(batch_size=1,num_workers=0)
        model = trainer.build_mos_model(cfg)
        with tempfile.TemporaryDirectory() as directory:
            seq = fixture(directory,count=12)
            dataset = TemporalMOSE2EDataset([seq],cfg,'train')
            loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset,[8,9]),batch_size=1)
            before = model.encoder.down_cntx.conv1.weight.detach().clone()
            optimizer = trainer.make_optimizer(model.parameters(),cfg['mos_train_params'])
            result = trainer.run_phase(model,loader,trainer.make_criterion(cfg,torch.device('cpu')),
                torch.device('cpu'),optimizer,torch.amp.GradScaler('cuda',enabled=False),max_batches=2,
                temporal_usage=cfg['mos_train_params']['temporal_usage_tracking'])
            self.assertTrue(torch.isfinite(torch.tensor(result['loss'])))
            self.assertEqual(result['samples'],2)
            self.assertFalse(torch.equal(before,model.encoder.down_cntx.conv1.weight))
            from evaluate_mos_benchmark import load_adapter
            checkpoint=Path(directory)/'range.pt'
            torch.save(dict(config=cfg,epoch=1,model_state_dict=model.state_dict()),checkpoint)
            restored,_,_=load_adapter(checkpoint,torch.device('cpu'))
            model.eval()
            x,valid,dt,_,_=dataset[8]
            with torch.inference_mode():
                torch.testing.assert_close(model(x[None],valid[None],dt[None]),
                                           restored(x[None],valid[None],dt[None]),rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
