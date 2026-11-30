"""History experiments must isolate time, preserve old models and stay paired."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from helper.history_testbed import (FixedUpdateSampler,SyntheticHistoryPairs,target_subset,
    file_sha256,write_json,paired_block_bootstrap,VARIANTS,FusionParameterGradients)
from helper.temporal_usage import TemporalUsageStatistics,paired_train_state
from mos_models import build_mos_model
import train_history_testbed as lab
import train_temporal_mos_e2e as training


def config():
    cfg=yaml.safe_load((ROOT/'src/configs/mos_semanticKitti_temporal_e2e_mfmos_motion.yaml').read_text())
    cfg['model_params'].update(grid_height=32,grid_width=256)
    cfg['mos_train_params'].update(batch_size=2,gradient_accumulation=1,num_workers=0)
    return cfg


class HistoryTestbedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_default_checkpoint_layout_and_shared_initialization_unchanged(self):
        cfg=config(); states={}
        for variant,options in VARIANTS.items():
            torch.manual_seed(42)
            cfg['mos_model_params'].update(options)
            states[variant]=copy.deepcopy(build_mos_model(cfg).state_dict())
        for variant in ('B1','B2','current_only'):
            for name,value in states['B0'].items():
                if name!='temporal.gamma':
                    self.assertTrue(torch.equal(value,states[variant][name]),(variant,name))
        cfg['mos_model_params'].pop('gamma_init')
        cfg['mos_model_params'].pop('temporal_skip2')
        original=build_mos_model(cfg)
        original.load_state_dict(states['B0'],strict=True)
        self.assertFalse(hasattr(original,'temporal_skip2'))
        changed=copy.deepcopy(cfg)
        changed['mos_model_params'].update(gamma_init=.001,temporal_skip2=False)
        training.validate_resume_model_params(cfg,changed)
        changed['mos_model_params']['temporal_skip2']=True
        with self.assertRaises(ValueError):
            training.validate_resume_model_params(cfg,changed)

    def test_invalid_new_options_fail(self):
        for key,value in [('gamma_init',float('nan')),('gamma_init',-.1),('gamma_init',True),('temporal_skip2',1)]:
            cfg=config();cfg['mos_model_params'][key]=value
            with self.assertRaises(ValueError):
                build_mos_model(cfg)
        cfg=config();cfg['mos_model_params'].update(temporal_skip2=True,backbone_variant='legacy')
        with self.assertRaises(ValueError):
            build_mos_model(cfg)

    def test_sampler_chunks_equal_uninterrupted_order_and_ignore_model_rng(self):
        whole=list(FixedUpdateSampler(7,91,42))
        torch.randn(100)
        split=list(FixedUpdateSampler(7,40,42))+list(FixedUpdateSampler(7,51,42,offset=40))
        self.assertEqual(whole,split)
        for i in range(0,84,7):
            self.assertEqual(sorted(whole[i:i+7]),list(range(7)))

    def test_target_subset_preserves_original_history_paths_and_ids(self):
        class Original:
            samples=[dict(seq_id='00',frame_stem=f'{i:06d}',frame_index=i) for i in range(30)]
            sequence_map={'00':dict(paths=list(range(30)))}
            def __len__(self): return 30
            def __getitem__(self,index): return self.samples[index]
        original=Original()
        subset=target_subset(original,[dict(sequence='00',frame='000010'),dict(sequence='00',frame='000025')])
        self.assertIs(subset.dataset,original)
        self.assertEqual(subset[1]['frame_index'],25)
        self.assertEqual(subset.dataset.sequence_map['00']['paths'][25-8],17)

    def test_synthetic_pairs_have_identical_current_and_metadata_only_history_differs(self):
        dataset=SyntheticHistoryPairs(config(),pairs=4)
        for i in range(0,len(dataset),2):
            a,b=dataset[i],dataset[i+1]
            self.assertTrue(torch.equal(a[0][-1],b[0][-1]))
            self.assertTrue(torch.equal(a[1],b[1]))
            self.assertTrue(torch.equal(a[2],b[2]))
            self.assertEqual(a[-1]['frame_stem'],b[-1]['frame_stem'])
            self.assertFalse(torch.equal(a[0][0],b[0][0]))
            obj=a[-1]['object_mask']
            self.assertTrue((a[3][obj]==0).all())
            self.assertTrue((b[3][obj]==1).all())
            self.assertTrue(torch.equal(a[3][~obj],b[3][~obj]))

    def test_bypass_and_mask_remove_history_at_both_scales_and_real_gradients_reach_skip(self):
        cfg=config();cfg['mos_model_params'].update(VARIANTS['B2'])
        model=build_mos_model(cfg).train()
        x,valid,dt,y,_=next(iter(lab.loader(SyntheticHistoryPairs(cfg,2),2,0,torch.device('cpu'))))
        logits,bank=model(x,valid,dt,return_training_usage=True)
        criterion=training.make_criterion(cfg,torch.device('cpu'))
        stats=TemporalUsageStatistics(dict(enabled=True,every_n_batches=1),torch.device('cpu'))
        stats.watch(bank)
        recorder=FusionParameterGradients(model,period=1)
        criterion(logits,y).backward();stats.unwatch()
        gradients=recorder.finish()
        self.assertGreater(gradients['temporal_skip2.value.weight']['grad_rms'],0)
        result=stats.finish(model,criterion)
        self.assertGreater(result['usage_history_skip2_grad_rms'],0)
        model.eval()
        with torch.no_grad():
            normal,bank=model(x,valid,dt,return_feature_bank=True)
            clone=dict(bank)
            clone['encoded']=bank['encoded'].clone();clone['encoded'][:,:-1]+=10
            clone['temporal_skips']=tuple(s.clone() for s in bank['temporal_skips'])
            for skip in clone['temporal_skips']:
                skip[:,:-1]+=20
            for mode in ('mask_history','bypass_temporal','copy_current'):
                torch.testing.assert_close(model.feature_usage_probe(bank,mode),model.feature_usage_probe(clone,mode),rtol=0,atol=0)
            self.assertGreater(float((model.feature_usage_probe(clone,'full')-normal).abs().max()),0)
            # Eval probes must reuse raw features, never rerun the encoder.
            with patch.object(model.encoder,'forward',side_effect=AssertionError('Encoder reran')):
                model.feature_usage_probe(bank,'shuffle_history',torch.tensor([1,0]))
            # Full forward bypass also covers the temporal decoder skip.
            changed=x.clone();changed[:,0]+=5
            torch.testing.assert_close(model(x,valid,dt,disable_temporal_fusion=True),
                model(changed,valid,dt,disable_temporal_fusion=True),rtol=0,atol=0)

    def test_current_only_has_identical_predictions_for_synthetic_pair(self):
        cfg=config();model=lab.CurrentOnlyReference(build_mos_model(cfg)).eval()
        x,valid,dt,y,_=next(iter(lab.loader(SyntheticHistoryPairs(cfg,2),2,0,torch.device('cpu'))))
        with torch.no_grad():
            out=model(x,valid,dt)
        torch.testing.assert_close(out[0],out[1],rtol=0,atol=0)

    def test_current_only_training_is_independent_of_history_including_bn(self):
        cfg=config()
        dataset=SyntheticHistoryPairs(cfg,2)
        first=list(dataset[i] for i in range(2))
        second=copy.deepcopy(first)
        for sample in second:
            sample[0][0].add_(100)
        states=[]
        for samples in (first,second):
            training.seed_all(42,True)
            model=lab.CurrentOnlyReference(build_mos_model(cfg))
            optimizer=torch.optim.SGD((p for p in model.parameters() if p.requires_grad),lr=.01)
            result=training.run_phase(model,lab.loader(samples,2,0,torch.device('cpu')),
                training.make_criterion(cfg,torch.device('cpu')),torch.device('cpu'),optimizer,
                torch.amp.GradScaler('cuda',enabled=False),
                update_scheduler=lab.LMNetWarmup(optimizer,1000,.1,.99))
            self.assertEqual(result['optimizer_updates'],1)
            states.append(copy.deepcopy(model.state_dict()))
        for key,value in states[0].items():
            self.assertTrue(torch.equal(value,states[1][key]),key)

    def test_paired_bootstrap_uses_counts_not_mean_frame_ious(self):
        rows=[]
        for frame,tp,fn in [('000010',10,0),('000120',0,90)]:
            full=dict(tp_moving=tp,fp_moving=0,fn_moving=fn)
            masked=dict(tp_moving=0,fp_moving=0,fn_moving=tp+fn)
            rows.append(dict(sequence='08',frame=frame,full=full,mask_history=masked))
        result=paired_block_bootstrap(rows,repeats=100)
        self.assertAlmostEqual(result['iou_difference'],.1)
        self.assertEqual(result['blocks'],2)

    def test_separate_runner_writes_complete_update_limited_reloadable_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cfg=config();manifest_dir=root/'manifest';manifest_dir.mkdir()
            for split,sequence in [('train','00'),('val','08')]:
                write_json(manifest_dir/f'{split}.json',[dict(sequence=sequence,frame='000008',frame_index=8,offset=8,history_frame='000000')])
            manifest=dict(schema_version=1,base_config=cfg,splits={s:dict(file=s+'.json',sha256=file_sha256(manifest_dir/f'{s}.json'),count=1) for s in ('train','val')})
            write_json(manifest_dir/'manifest.json',manifest)
            args=lab.parser().parse_args(['--manifest',str(manifest_dir/'manifest.json'),'--output',str(root/'run'),
                '--device','cpu','--kind','synthetic','--variant','B2','--updates','2','--eval-every','1',
                '--batch-size','2','--accumulation','1','--eval-batch-size','2','--workers','0','--diagnostic-count','4',
                '--synthetic-pairs','2','--synthetic-val-pairs','2','--cache-dir',str(root/'cache')])
            lab.run(args)
            result=json.loads((root/'run/completion.json').read_text())
            self.assertEqual(result['updates'],2)
            self.assertEqual(result['validation_frames'],4)
            saved=torch.load(root/'run/checkpoints/last.pt',weights_only=False)
            self.assertEqual(saved['scheduler_state_dict']['completed_updates'],2)
            build_mos_model(saved['config']).load_state_dict(saved['model_state_dict'],strict=True)
            scores=json.loads((root/'run/evaluation/final.json').read_text())
            self.assertIn('object_metrics',scores['full'])
            self.assertEqual(scores['frames'],4)
            self.assertTrue((root/'run/source/tools/train_history_testbed.py').is_file())


if __name__=='__main__':
    unittest.main()
