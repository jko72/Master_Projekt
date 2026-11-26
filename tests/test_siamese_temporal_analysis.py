"""Intervention isolation, geometry parity, and feature-path consistency."""
from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from helper.siamese_temporal_analysis import RAW_CONDITIONS,frame_intervention,many_point_predictions
from helper.mos_knn_postprocess import knn_unproject_prediction
from helper.mos_point_projection import ProjectionConfig
from helper.mos_projection import lmnet_projection
from mos_models import build_mos_model


class SiameseAnalysisTests(unittest.TestCase):
    def test_interventions_preserve_current_occupancy_and_originals(self):
        x=torch.randn(1,2,5,16,16)
        mask=torch.rand(1,2,16,16)>.3
        before=x.clone();before_mask=mask.clone()
        donor=torch.randn_like(x[:,0]);dm=torch.zeros_like(mask[:,0])
        for mode in RAW_CONDITIONS:
            y,m=frame_intervention(x,mask,mode,donor,dm)
            self.assertTrue(torch.equal(m[:,1],mask[:,1]))
            self.assertTrue(torch.equal(x,before));self.assertTrue(torch.equal(mask,before_mask))
            if mode not in ('zero_current','zero_both'):
                self.assertTrue(torch.equal(y[:,1],x[:,1]))
        y,m=frame_intervention(x,mask,'mask_history')
        self.assertEqual(int(y[:,0].count_nonzero()),0);self.assertFalse(m[:,0].any())
        y,m=frame_intervention(x,mask,'copy_current_to_history')
        self.assertTrue(torch.equal(y[:,0],x[:,1]));self.assertTrue(torch.equal(m[:,0],mask[:,1]))

    def test_shared_knn_matches_original_individual_predictions(self):
        rng=np.random.default_rng(41)
        points=rng.normal(size=(301,4)).astype(np.float32)*10
        points[0,:3]=0
        projection=ProjectionConfig(16,32,3.,-25.,projection_mode='lmnet')
        p=lmnet_projection(points,16,32)
        ranges=np.zeros((16,32),np.float32)
        ranges[p.occupied]=p.ranges[p.indices[p.occupied]]
        predictions=rng.integers(0,2,(7,16,32),dtype=np.uint8)
        actual,valid=many_point_predictions(predictions,ranges,points,projection,chunk_size=61)
        for i in range(7):
            expected,ev=knn_unproject_prediction(predictions[i],ranges,points,projection,chunk_size=61)
            np.testing.assert_array_equal(actual[i],expected);np.testing.assert_array_equal(valid,ev)

    def test_eval_feature_bank_and_input_gradients(self):
        torch.set_num_threads(2)
        cfg=yaml.safe_load((ROOT/'src/configs/mos_semanticKitti_temporal_e2e_mfmos_motion.yaml').read_text())
        for channels,mode in ((5,'range_xyz_intensity'),(1,'range')):
            with self.subTest(channels=channels):
                cfg['mos_model_params']['in_channels']=channels
                cfg['mos_data_params']['input_mode']=mode
                model=build_mos_model(cfg).eval().requires_grad_(False)
                x=torch.randn(1,2,channels,16,256,requires_grad=True)
                valid=torch.ones(1,2,16,256,dtype=torch.bool);dt=torch.tensor([[-.8,0.]])
                logits,bank=model(x,valid,dt,return_feature_bank=True)
                torch.testing.assert_close(logits,model.feature_usage_probe(bank,'full'),rtol=0,atol=0)
                gs=torch.autograd.grad((logits[:,1]-logits[:,0]).mean(),[x,bank['encoded'],*bank['current_skips']])
                self.assertTrue(all(torch.isfinite(g).all() for g in gs))
                for probe in ('mask_history','mask_current','bypass_temporal'):
                    with torch.no_grad():self.assertEqual(model.feature_usage_probe(bank,probe).shape,logits.shape)

    def test_range_only_analysis_has_correct_channels_and_immutable_weights(self):
        from test_mfmos_residual import make_fixture
        from analyze_siamese_temporal_usage import analyze
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            make_fixture(root/'data')
            cfg=yaml.safe_load((ROOT/'src/configs/mos_semanticKitti_temporal_e2e_mfmos_motion_range_only.yaml').read_text())
            cfg['model_params'].update(grid_height=32,grid_width=256)
            cfg['run_metadata']={'slurm_job_id':'fixture'}
            model=build_mos_model(cfg)
            checkpoint=root/'fixture.pt'
            torch.save(dict(config=cfg,epoch=84,model_state_dict=model.state_dict()),checkpoint)
            analyze(SimpleNamespace(checkpoint=checkpoint,output_dir=root/'analysis',seed=20261125,
                allow_other_checkpoint=True,device='cpu',dataset_root=root/'data',max_frames=10,workers=0))
            result=json.loads((root/'analysis/results.json').read_text())
            manifest=json.loads((root/'analysis/manifest.json').read_text())
            self.assertEqual(result['frames'],2)
            self.assertEqual(result['baseline_all_frames']['frames'],10)
            self.assertEqual(result['gradient_x_input']['feature_order'],['range'])
            self.assertEqual(np.asarray(result['gradient_x_input']['absolute_sum']).shape,(2,1))
            self.assertEqual(len(result['conditions']),10)
            self.assertFalse(result['bootstrap_performed'])
            self.assertEqual(manifest['model_hash_before'],manifest['model_hash_after'])
            self.assertTrue(manifest['knn_matches_original'] and manifest['feature_probe_matches_original'])
            header=(root/'analysis/gradients.csv').read_text().splitlines()[0]
            self.assertIn('grad_input_abs_history_range',header)
            self.assertNotIn('history_x',header)


if __name__=='__main__':unittest.main()
