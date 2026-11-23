"""Run B: pointwise fusion, both paths, monitoring, DDP and saved-config reload."""
import copy
import csv
import datetime
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from helper.temporal_fusion import temporal_fusion_settings
from helper.temporal_usage import TemporalUsageStatistics, paired_train_state
from models.bottleneck_concat_fusion import BottleneckConcatFusion
from models.range_view_local_temporal_attention import LocalHistoricalAttention
from mos_models import build_mos_model
from mos_models.salsanext_temporal_e2e import SalsaNextTemporalE2E
import train_temporal_mos_e2e as trainer
import evaluate_mos_benchmark as benchmark
from test_temporal_training_usage import (config as reference_config, loader, exercise_trajectory,
                                           assert_nested_equal, SETTINGS)


def config():
    cfg=reference_config()
    cfg['mos_model_params']['temporal_fusion']='concat_mlp'
    return cfg


def distributed_worker(rank,rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=2,
                            timeout=datetime.timedelta(seconds=90))
    try:
        off=exercise_trajectory(torch.device('cpu'),False,fusion='concat_mlp')
        on=exercise_trajectory(torch.device('cpu'),True,fusion='concat_mlp')
        for index in (0,1,2,5):
            assert_nested_equal(off[index],on[index])
        for key in ('loss','loss_ce','loss_lovasz','moving_iou'):
            assert off[4][key]==on[4][key]
        assert on[4]['usage_probe_batches']==6
        assert on[4]['usage_history_available_samples']==4
        assert on[4]['optimizer_updates']==2
        assert not any('attention' in key for key in on[4])
        digest=hashlib.sha256(b''.join(v.numpy().tobytes() for k,v in on[0].items()
                                     if not ('running_' in k or 'num_batches_tracked' in k))).hexdigest()
        digests=[None,None];dist.all_gather_object(digests,digest)
        assert digests[0]==digests[1]
    finally:
        dist.destroy_process_group()


class TemporalConcatFusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_new_config_differs_only_in_fusion_and_run_name(self):
        _,a=trainer.read_config(ROOT/'src/configs/mos_semanticKitti_temporal_e2e_mfmos_motion.yaml')
        _,b=trainer.read_config(ROOT/'src/configs/mos_semanticKitti_temporal_e2e_no_ca_mfmos_motion.yaml')
        self.assertEqual(b['mos_model_params'].pop('temporal_fusion'),'concat_mlp')
        self.assertNotEqual(a['mos_log_params']['run_name'],b['mos_log_params']['run_name'])
        b['mos_log_params']['run_name']=a['mos_log_params']['run_name']
        self.assertEqual(a,b)

    def test_invalid_options_and_temporal_lengths_are_rejected(self):
        self.assertEqual(temporal_fusion_settings({}),'cross_attention')
        cases=[]
        for value in ('none',False,None):
            cfg=config();cfg['mos_model_params']['temporal_fusion']=value;cases.append(cfg)
        for offsets in ([],[1,8],[True],['8']):
            cfg=config();cfg['mos_data_params']['previous_offsets']=offsets;cases.append(cfg)
        cfg=config();cfg['mos_model_params']['name']='salsanext_residual_stack';cases.append(cfg)
        cfg=config();cfg['mos_model_params']['num_classes']=5;cases.append(cfg)
        cfg=config();cfg['mos_data_params']['temporal_offset_sampling']=dict(
            enabled=True,offsets=[5,8,10],probabilities=[.3,.4,.3]);cases.append(cfg)
        for cfg in cases:
            with self.subTest(cfg=cfg),self.assertRaises(ValueError):
                build_mos_model(cfg)
        m=build_mos_model(config())
        with self.assertRaisesRegex(ValueError,'exactly one'):
            m(torch.rand(1,3,5,32,256),torch.ones(1,3,32,256,dtype=torch.bool),torch.tensor([[-1.,-.8,0.]]))

    def test_default_ca_initialization_state_and_outputs_are_unchanged(self):
        cfg=reference_config()
        torch.manual_seed(42);implicit=build_mos_model(cfg).eval();rng=torch.get_rng_state()
        cfg['mos_model_params']['temporal_fusion']='cross_attention'
        torch.manual_seed(42);explicit=build_mos_model(cfg).eval()
        assert_nested_equal(implicit.state_dict(),explicit.state_dict())
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        x,v,d,_,_=next(iter(loader(count=1)))
        with torch.inference_mode():
            self.assertTrue(torch.equal(implicit(x,v,d),explicit(x,v,d)))
        trainer.validate_resume_model_params(reference_config(),cfg)
        with self.assertRaisesRegex(ValueError,'Resume config mismatch'):
            trainer.validate_resume_model_params(cfg,config())
        with self.assertRaises(RuntimeError):
            build_mos_model(config()).load_state_dict(implicit.state_dict(),strict=True)

    def test_pointwise_formula_masks_gradients_and_no_spatial_matching(self):
        fusion=BottleneckConcatFusion(2)
        with torch.no_grad():
            for layer in (fusion.change[0],fusion.change[2]):
                layer.weight.fill_(.1);layer.bias.zero_()
            fusion.gamma.fill_(1.)
        current=torch.ones(1,2,2,3,requires_grad=True)
        history=torch.ones(1,1,2,2,3,requires_grad=True)
        cv=torch.ones(1,1,2,3,dtype=torch.bool);cv[:,:,-1,-1]=False
        hv=torch.ones(1,1,1,2,3,dtype=torch.bool);hv[:,:,:,0,0]=False
        dt=torch.tensor([[-.8]])
        out=fusion(current,history,cv,hv,dt)
        expected=current+fusion.gamma*fusion.change(torch.cat((current,history[:,0].masked_fill(~hv[:,0],0)),1))*cv
        torch.testing.assert_close(out,expected,atol=0,rtol=0)
        out.sum().backward()
        self.assertGreater(float(history.grad.abs().sum()),0)
        self.assertEqual(float(history.grad[:,:,:,0,0].abs().sum()),0)
        self.assertTrue(torch.equal(out[:,:,-1,-1],current[:,:,-1,-1]))
        changed=history.detach().clone();changed[:,:,:,0,0]=1000
        torch.testing.assert_close(fusion(current,changed,cv,hv,dt),out,atol=0,rtol=0)
        changed=history.detach().clone();changed[:,:,:,0,1]+=2
        difference=(fusion(current,changed,cv,hv,dt)-out).abs().sum(1)
        self.assertGreater(float(difference[0,0,1]),0)
        self.assertEqual(int(torch.count_nonzero(difference)),1)
        self.assertFalse(any(isinstance(layer,(LocalHistoricalAttention,torch.nn.Softmax)) for layer in fusion.modules()))
        self.assertTrue(torch.equal(BottleneckConcatFusion().gamma,LocalHistoricalAttention().gamma))

    def test_full_resolution_and_current_skips(self):
        cfg=config();model=build_mos_model(cfg).eval()
        self.assertIsInstance(model.temporal,BottleneckConcatFusion)
        self.assertFalse(any(isinstance(layer,LocalHistoricalAttention) for layer in model.modules()))
        inputs=[]
        handle=model.temporal.register_forward_pre_hook(lambda m,a:inputs.append(tuple(t.shape for t in a[:2])))
        with torch.inference_mode():
            logits=model(torch.zeros(1,2,5,64,2048),torch.ones(1,2,64,2048,dtype=torch.bool),torch.tensor([[-.8,0.]]))
        handle.remove()
        self.assertEqual(logits.shape,(1,2,64,2048))
        self.assertEqual(inputs[0],(torch.Size([1,256,4,8]),torch.Size([1,1,256,4,8])))
        x,v,d,_,_=next(iter(loader(count=1)))
        encoded=[];decoder=[]
        h1=model.encoder.register_forward_hook(lambda m,a,o:encoded.append(o))
        h2=model.decoder.register_forward_pre_hook(lambda m,a:decoder.append(a))
        with torch.inference_mode():model(x,v,d)
        h1.remove();h2.remove()
        for actual,all_frames in zip(decoder[0][1],encoded[0][1]):
            self.assertTrue(torch.equal(actual,all_frames.reshape(1,2,*all_frames.shape[1:])[:,-1]))
        with self.assertRaisesRegex(ValueError,'Attention diagnostics'):
            model(x,v,d,return_diagnostics=True)

    def test_training_probes_measure_both_paths_without_fake_attention(self):
        cfg=config();model=build_mos_model(cfg).train()
        model.temporal.gamma.data.fill_(1.)
        x,v,d,y,_=next(iter(loader(count=1)));criterion=trainer.make_criterion(cfg,torch.device('cpu'))
        logits,bank=model(x,v,d,return_training_usage=True)
        stats=TemporalUsageStatistics(SETTINGS,torch.device('cpu'));stats.watch(bank)
        criterion(logits,y).backward();stats.unwatch()
        with patch.object(model.encoder,'forward',side_effect=AssertionError('No second encoder')):
            stats.probe(model,bank,y,criterion)
        result=stats.finish(model,criterion)
        self.assertIsNone(bank['attention'])
        self.assertFalse(any('attention' in key for key in result))
        self.assertGreater(result['usage_fusion_update_relative_l2'],0)
        for branch in ('current_bottleneck','history_bottleneck','current_skip0','current_skip3'):
            self.assertGreater(result[f'usage_{branch}_grad_rms'],0)
        self.assertGreater(result['usage_probe_mask_history_moving_probability_change'],0)
        calls=[];handle=model.decoder.register_forward_pre_hook(lambda m,a:calls.append(a))
        with torch.no_grad(),paired_train_state(model):model.training_usage_probe(bank,'mask_current')
        handle.remove()
        self.assertTrue(all(torch.count_nonzero(skip)==0 for skip in calls[0][1]))

    def test_tracking_does_not_change_cpu_optimizer_or_rng(self):
        off=exercise_trajectory(torch.device('cpu'),False,fusion='concat_mlp')
        on=exercise_trajectory(torch.device('cpu'),True,fusion='concat_mlp')
        for i in (0,1,2,5):assert_nested_equal(off[i],on[i])
        for key in ('loss','moving_iou','optimizer_updates'):self.assertEqual(off[4][key],on[4][key])

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required for AMP trajectory test')
    def test_tracking_does_not_change_cuda_amp_optimizer_or_rng(self):
        off=exercise_trajectory(torch.device('cuda',0),False,amp=True,fusion='concat_mlp')
        on=exercise_trajectory(torch.device('cuda',0),True,amp=True,fusion='concat_mlp')
        for i in (0,1,2,3,5):assert_nested_equal(off[i],on[i])

    def test_trainer_workers_csv_checkpoint_resume_and_benchmark(self):
        from test_mfmos_residual import make_fixture
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);fixture,_=make_fixture(root/'dataset/sequences')
            cfg=config();cfg['dataset_path']=fixture['dataset_path']
            cfg['mos_data_params'].update(train_sequences=['00'],val_sequences=['08'],test_sequences=['11'])
            cfg['mos_train_params']['temporal_usage_tracking']=SETTINGS
            cfg['mos_log_params'].update(log_root=str(root/'runs'),use_tensorboard=False)
            path=root/'config.yaml';path.write_text(yaml.safe_dump(cfg))
            args=SimpleNamespace(cfg_path=str(path),log_root=None,device='cpu',dry_run=False,
                                 epochs=1,batch_size=1,num_workers=2,max_batches=2,resume=None)
            trainer.train(args,torch.device('cpu'))
            checkpoint=next((root/'runs').glob('*/checkpoints/last.pt'))
            saved=torch.load(checkpoint,weights_only=False)
            self.assertEqual(saved['config']['run_metadata']['temporal_fusion']['type'],'concat_mlp')
            with (checkpoint.parent.parent/'csv/epochs.csv').open() as f:row=next(csv.DictReader(f))
            self.assertIn('train_usage_probe_mask_history_loss_delta',row)
            self.assertNotIn('train_usage_attention_null_mass',row)
            self.assertGreater(float(row['train_temporal_parameter_count']),0)
            reloaded,_,_=benchmark.load_adapter(checkpoint,torch.device('cpu'))
            self.assertIsInstance(reloaded.temporal,BottleneckConcatFusion)
            self.assertIsNone(benchmark.temporal_gamma_metadata(reloaded))
            self.assertEqual(benchmark.temporal_fusion_metadata(reloaded)['type'],'concat_mlp')
            for mode in ('none','mask_history','bypass_temporal'):
                out=root/mode
                benchmark.main(['--checkpoint',str(checkpoint),'--dataset-root',str(root/'dataset'),
                    '--device','cpu','--mode','both','--postprocess','knn',
                    '--temporal-ablation',mode,'--max-frames','10','--output-dir',str(out)])
                metadata=yaml.safe_load((out/'benchmark_eval_config.yaml').read_text())
                self.assertIsNone(metadata['temporal_attention_gamma'])
                self.assertEqual(metadata['temporal_fusion']['type'],'concat_mlp')
                self.assertTrue((out/'pixel_metrics.csv').exists())
                self.assertTrue((out/'point_metrics.csv').exists())
            args.resume=str(checkpoint);args.log_root=str(root/'resumed');args.epochs=2
            trainer.train(args,torch.device('cpu'))
            resumed=torch.load(next((root/'resumed').glob('*/checkpoints/last.pt')),weights_only=False)
            self.assertEqual(resumed['epoch'],2)

    def test_two_rank_accumulation_monitoring_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(distributed_worker,args=(str(Path(directory)/'rendezvous'),),nprocs=2,join=True)


if __name__=='__main__':unittest.main()
