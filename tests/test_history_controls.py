"""The v2 controls isolate supervision and cannot leak object labels to inputs."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from test_history_testbed import config
from helper.history_testbed import (SyntheticHistoryPairs,configure_loss_protocol,supervision_target,
    ObjectSupervision,RangeComparisonHead,FixedUpdateSampler,write_json,file_sha256)
import train_history_testbed as lab
import train_temporal_mos_e2e as training


def manifest(root):
    directory=root/'manifest';directory.mkdir()
    for split,sequence in [('train','00'),('val','08')]:
        write_json(directory/f'{split}.json',[dict(sequence=sequence,frame='000008',frame_index=8,offset=8,history_frame='000000')])
    write_json(directory/'manifest.json',dict(schema_version=1,base_config=config(),
        splits={s:dict(file=s+'.json',sha256=file_sha256(directory/f'{s}.json'),count=1) for s in ('train','val')}))
    return directory/'manifest.json'


class HistoryControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_protocols_change_only_weights_then_supervision_region(self):
        original=config();cfg=copy.deepcopy(original)
        spec=configure_loss_protocol(cfg,'baseline','synthetic')
        self.assertEqual(cfg,original)
        self.assertEqual(spec['supervision_region'],'full_frame')
        full=copy.deepcopy(original);obj=copy.deepcopy(original)
        configure_loss_protocol(full,'balanced_full','synthetic')
        info=configure_loss_protocol(obj,'balanced_object','synthetic')
        self.assertEqual(full,obj)
        self.assertEqual(info['class_weights'],[1.,1.])
        self.assertEqual(info['supervision_region'],'object')
        full['mos_train_params'].update({k:original['mos_train_params'][k] for k in ('static_class_weight','moving_class_weight')})
        self.assertEqual(full,original)
        for bad in ('typo','BALANCED'):
            with self.assertRaises(ValueError):configure_loss_protocol(copy.deepcopy(original),bad,'synthetic')
        with self.assertRaises(ValueError):configure_loss_protocol(copy.deepcopy(original),'balanced_full','real')

    def test_object_mask_affects_targets_only_and_both_losses_ignore_background(self):
        cfg=config();configure_loss_protocol(cfg,'balanced_object','synthetic')
        data=SyntheticHistoryPairs(cfg,2)
        wrapped=ObjectSupervision(data)
        first=data[1];masked=wrapped[1]
        for i in (0,1,2):torch.testing.assert_close(first[i],masked[i],rtol=0,atol=0)
        mask=first[-1]['object_mask']
        self.assertTrue((masked[3][~mask]==-1).all())
        torch.testing.assert_close(masked[3][mask],first[3][mask])
        self.assertTrue((data[1][3][~mask]==0).all())
        x,valid,dt,target,meta=next(iter(lab.loader(wrapped,2,0,torch.device('cpu'))))
        logits=torch.randn(2,2,*target.shape[-2:],requires_grad=True)
        criterion=training.make_criterion(cfg,torch.device('cpu'))
        loss=criterion(logits,target);loss.backward()
        background=(target==-1)[:,None].expand_as(logits)
        self.assertTrue((logits.grad[background]==0).all())
        self.assertGreater(float(logits.grad[~background].abs().sum()),0)
        changed=logits.detach().clone();changed[background]+=100
        torch.testing.assert_close(criterion(changed,target),loss.detach(),rtol=0,atol=0)

    def test_object_supervision_rejects_missing_empty_or_wrong_mask(self):
        target=torch.zeros(2,4,4,dtype=torch.long)
        for meta in ({},{'object_mask':torch.zeros_like(target,dtype=torch.bool)},
                     {'object_mask':torch.ones(4,4,dtype=torch.bool)}):
            with self.assertRaises(ValueError):supervision_target(target,meta,'balanced_object')

    def test_diagnostic_selection_keeps_whole_scene_pairs(self):
        for count in (2,7,8,64):
            indices=lab.diagnostic_indices(32,count,synthetic=True)
            self.assertLessEqual(len(indices),count)
            self.assertEqual(len(indices)%2,0)
            self.assertTrue(all(indices[i]%2==0 and indices[i+1]==indices[i]+1 for i in range(0,len(indices),2)))

    def test_range_control_uses_history_and_all_interventions_preserve_current(self):
        cfg=config();torch.manual_seed(42);model=RangeComparisonHead()
        x,valid,dt,_,_=next(iter(lab.loader(SyntheticHistoryPairs(cfg,2),4,0,torch.device('cpu'))))
        with torch.no_grad():
            out,bank=model(x,valid,dt,return_feature_bank=True)
            changed=dict(x=x.clone(),valid=valid.clone());changed['x'][:,0]+=100
            for mode in ('mask_history','copy_current','bypass_temporal'):
                torch.testing.assert_close(model.feature_usage_probe(bank,mode),
                    model.feature_usage_probe(changed,mode),rtol=0,atol=0)
            self.assertGreater(float((out-model.feature_usage_probe(changed,'full')).abs().max()),0)
            self.assertEqual(set(bank),{'x','valid'})

    def test_pair_metrics_distinguish_temporal_solution_from_all_moving_shortcut(self):
        class Oracle(RangeComparisonHead):
            def _predict(self,current,past,history_valid):
                past=torch.where(history_valid,past,current)
                moving=(current<(20-12.12)/12.32)&((current-past).abs()>1/12.32)
                return torch.stack((~moving,moving),dim=1).float()*10
        cfg=config();cfg['history_testbed']=dict(loss_protocol='balanced_object')
        configure_loss_protocol(cfg,'balanced_object','synthetic')
        result,rows=lab.evaluation(Oracle(),SyntheticHistoryPairs(cfg,4),cfg,torch.device('cpu'),4,bootstrap=True)
        self.assertEqual(result['full']['object_metrics']['pixel_accuracy'],1.)
        self.assertEqual(result['full']['object_metrics']['static_recall'],1.)
        self.assertEqual(result['full']['pair_metrics']['both_cases_correct_fraction'],1.)
        self.assertEqual(result['mask_history']['object_metrics']['pixel_accuracy'],.5)
        self.assertEqual(result['mask_history']['pair_metrics']['both_cases_correct_fraction'],0.)
        self.assertEqual(result['history_utility_object_accuracy_difference'],.5)
        self.assertEqual(result['paired_object_accuracy_bootstrap']['accuracy_difference'],.5)
        self.assertEqual(result['loss_supervision_region'],'object')
        self.assertEqual(result['full']['valid_pixels'],8*32*256)

    def test_control_protocols_keep_salsanext_initialization_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=manifest(Path(tmp));states=[]
            for protocol in ('baseline','balanced_full','balanced_object'):
                args=lab.parser().parse_args(['--manifest',str(path),'--kind','synthetic','--variant','B2',
                    '--loss-protocol',protocol,'--output',str(Path(tmp)/protocol)])
                cfg,_,_=lab.load_experiment(args)
                torch.manual_seed(42);states.append(lab.build_test_model(cfg,'B2').state_dict())
            for state in states[1:]:
                for key,value in states[0].items():self.assertTrue(torch.equal(value,state[key]),key)

    def test_positive_control_learns_heldout_object_motion_with_actual_loss_and_optimizer(self):
        cfg=config();configure_loss_protocol(cfg,'balanced_object','synthetic')
        training.seed_all(42,True);model=RangeComparisonHead()
        train=ObjectSupervision(SyntheticHistoryPairs(cfg,8,700))
        optimizer=lab.make_optimizer(model.parameters(),cfg['mos_train_params'])
        scheduler=lab.LMNetWarmup(optimizer,1000,.1,.99)
        batches=lab.loader(train,4,0,torch.device('cpu'),FixedUpdateSampler(len(train),500*8,42))
        training.run_phase(model,batches,training.make_criterion(cfg,torch.device('cpu')),torch.device('cpu'),
            optimizer,torch.amp.GradScaler('cuda',enabled=False),accumulation=2,clip=0.,update_scheduler=scheduler)
        cfg['history_testbed']=dict(loss_protocol='balanced_object')
        result,_=lab.evaluation(model,SyntheticHistoryPairs(cfg,8,100700),cfg,torch.device('cpu'),4)
        self.assertGreater(result['full']['object_metrics']['pixel_accuracy'],.9)
        self.assertGreater(result['full']['pair_metrics']['both_cases_correct_fraction'],.9)
        self.assertEqual(result['copy_current']['object_metrics']['pixel_accuracy'],.5)

    def test_v2_runner_writes_object_metrics_and_reloadable_models(self):
        for variant in ('B2','range_mlp'):
            with self.subTest(variant=variant),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);path=manifest(root)
                args=lab.parser().parse_args(['--manifest',str(path),'--output',str(root/'run'),
                    '--device','cpu','--kind','synthetic','--variant',variant,'--loss-protocol','balanced_object',
                    '--updates','2','--eval-every','1','--batch-size','2','--accumulation','1','--eval-batch-size','2',
                    '--workers','0','--diagnostic-count','4','--synthetic-pairs','2','--synthetic-val-pairs','2'])
                lab.run(args)
                saved=torch.load(root/'run/checkpoints/last.pt',weights_only=False)
                model=lab.build_test_model(saved['config'],variant)
                model.load_state_dict(saved['model_state_dict'],strict=True)
                final=json.loads((root/'run/evaluation/final.json').read_text())
                self.assertIn('pair_metrics',final['full'])
                self.assertEqual(final['full']['valid_pixels'],4*32*256)
                self.assertEqual(final['full']['object_metrics']['valid_pixels'],4*8*16)
                records=json.loads((root/'run/training.json').read_text())
                self.assertIn('val_pair_both_correct',records[-1])
                self.assertEqual(saved['config']['history_testbed_loss']['class_weights'],[1.,1.])

    def test_submission_preview_has_ten_independent_single_gpu_jobs(self):
        import os
        env=dict(os.environ,HISTORY_SUBMIT_DRY_RUN='1')
        result=subprocess.run(['bash',str(ROOT/'submit_history_controls.sh'),'all','42'],
            text=True,capture_output=True,check=True,env=env)
        lines=result.stdout.strip().splitlines()
        self.assertEqual(len(lines),10)
        self.assertEqual(sum(' range_mlp ' in s for s in lines),2)
        self.assertTrue(all('hpc/history_testbed_p2.slurm synthetic ' in s for s in lines))


if __name__=='__main__':
    unittest.main()
