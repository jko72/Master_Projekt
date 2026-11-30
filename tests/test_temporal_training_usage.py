"""Train-mode path diagnostics must leave the actual optimizer trajectory intact."""
import copy
import csv
import datetime
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]
import train_temporal_mos_e2e as trainer
from helper.temporal_usage import usage_settings, TemporalUsageStatistics, paired_train_state
from mos_models import build_mos_model

SETTINGS = dict(enabled=True, every_n_batches=1)


def config():
    cfg = yaml.safe_load((ROOT/'src/configs/mos_semanticKitti_temporal_e2e_mfmos_motion.yaml').read_text())
    cfg['model_params'].update(grid_height=32, grid_width=256)
    cfg['mos_train_params'].update(batch_size=1, num_workers=0, gradient_accumulation=2)
    return cfg


def loader(seed=5, count=3):
    gen = torch.Generator().manual_seed(seed)
    samples = []
    for i in range(count):
        x = torch.randn(2, 5, 32, 256, generator=gen)
        valid = torch.ones(2, 32, 256, dtype=torch.bool)
        if i == 1:
            valid[0] = False
            x[0] = 0
        target = torch.randint(2, (32, 256), generator=gen)
        target[0] = -1
        samples.append((x, valid, torch.tensor([-.8, 0.]), target,
                        dict(seq_id='00', frame_stem=str(i))))
    return torch.utils.data.DataLoader(samples, batch_size=1,
                                      generator=torch.Generator().manual_seed(91))


def exercise_trajectory(device, tracking, amp=False, seed=9, fusion='cross_attention'):
    trainer.seed_all(seed, True)
    cfg = config()
    if fusion != 'cross_attention':
        cfg['mos_model_params']['temporal_fusion'] = fusion
    model = trainer.wrap_distributed(build_mos_model(cfg).to(device), device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=.99)
    criterion = trainer.make_criterion(cfg, device)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    result = trainer.run_phase(model, loader(seed=15+(dist.get_rank() if trainer.distributed() else 0)),
        criterion, device, optimizer, scaler, accumulation=2, clip=1., amp=amp, amp_dtype=torch.float16,
        update_scheduler=scheduler, temporal_usage=SETTINGS if tracking else None)
    state = {k: v.detach().cpu().clone() for k,v in trainer.unwrap_model(model).state_dict().items()}
    return (state, copy.deepcopy(optimizer.state_dict()), torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if device.type == 'cuda' else None, result, scaler.state_dict())


def assert_nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), 'Tensor changed by diagnostics'
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_nested_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x,y in zip(a,b):
            assert_nested_equal(x,y)
    else:
        assert a == b, (a,b)


def distributed_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://'+rendezvous, rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=90))
    try:
        off = exercise_trajectory(torch.device('cpu'), False)
        on = exercise_trajectory(torch.device('cpu'), True)
        for index in (0,1,2,5):
            assert_nested_equal(off[index], on[index])
        assert on[4]['usage_probe_batches'] == 6
        assert on[4]['usage_probe_samples'] == 6
        assert on[4]['usage_history_available_samples'] == 4
        assert on[4]['optimizer_updates'] == 2
        for key in ('loss', 'moving_iou', 'loss_ce', 'loss_lovasz'):
            assert off[4][key] == on[4][key]
    finally:
        dist.destroy_process_group()


class TemporalTrainingUsageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_opt_in_validation_and_reference_config(self):
        self.assertEqual(usage_settings({}), dict(enabled=False,every_n_batches=100))
        self.assertEqual(usage_settings(config()), dict(enabled=True,every_n_batches=100))
        for setting in ({'enabled':1}, {'every_n_batches':0}, {'every_n_batches':True},
                        {'extra':True}, None):
            cfg = config()
            cfg['mos_train_params']['temporal_usage_tracking'] = setting
            with self.assertRaises(ValueError):
                usage_settings(cfg)
        cfg = config()
        cfg['mos_model_params']['name'] = 'salsanext_residual_stack'
        with self.assertRaises(ValueError):
            usage_settings(cfg)

    def test_cpu_optimizer_bn_rng_accumulation_trajectory_is_bitwise_unchanged(self):
        off = exercise_trajectory(torch.device('cpu'), False)
        on = exercise_trajectory(torch.device('cpu'), True)
        for index in (0,1,2,5):
            assert_nested_equal(off[index], on[index])
        for key in ('loss','loss_ce','loss_lovasz','moving_iou','optimizer_updates'):
            self.assertEqual(off[4][key], on[4][key])
        self.assertEqual(on[4]['usage_probe_batches'],3)
        self.assertEqual(on[4]['usage_history_available_samples'],2)
        self.assertGreater(on[4]['usage_history_bottleneck_grad_rms'],0)
        self.assertGreater(on[4]['usage_current_skip0_grad_rms'],0)
        self.assertGreater(on[4]['usage_probe_mask_current_moving_probability_change'],0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for AMP/RNG trajectory test')
    def test_cuda_amp_trajectory_is_bitwise_unchanged(self):
        off = exercise_trajectory(torch.device('cuda',0),False,amp=True)
        on = exercise_trajectory(torch.device('cuda',0),True,amp=True)
        for index in (0,1,2,3,5):
            assert_nested_equal(off[index],on[index])
        self.assertEqual(off[4]['loss'], on[4]['loss'])
        self.assertGreater(on[4]['usage_probe_batches'],0)

    def test_gamma_zero_has_no_history_effect_despite_attention_mass(self):
        cfg = config()
        model = build_mos_model(cfg).train()
        model.temporal.gamma.data.zero_()
        x, valid, dt, target, _ = next(iter(loader(count=1)))
        criterion = trainer.make_criterion(cfg,torch.device('cpu'))
        logits,bank = model(x,valid,dt,return_training_usage=True)
        stats = TemporalUsageStatistics(SETTINGS,torch.device('cpu'))
        stats.watch(bank)
        criterion(logits,target).backward()
        stats.unwatch()
        with patch.object(model.encoder,'forward',side_effect=AssertionError('Encoder must not rerun')):
            stats.probe(model,bank,target,criterion)
        result = stats.finish(model,criterion)
        self.assertEqual(result['usage_history_bottleneck_grad_rms'],0)
        self.assertGreater(result['usage_attention_history_mass'],0)
        self.assertEqual(result['usage_attention_update_relative_l2'],0)
        for mode in ('mask_history','bypass_temporal'):
            self.assertEqual(result[f'usage_probe_{mode}_loss_delta'],0)
            self.assertEqual(result[f'usage_probe_{mode}_moving_probability_change'],0)

    def test_current_mask_includes_every_decoder_skip(self):
        model = build_mos_model(config()).train()
        x,valid,dt,_,_ = next(iter(loader(count=1)))
        _,bank = model(x,valid,dt,return_training_usage=True)
        calls=[]
        handle = model.decoder.register_forward_pre_hook(lambda module,args: calls.append(args))
        with torch.no_grad(), paired_train_state(model):
            model.training_usage_probe(bank,'mask_current')
        handle.remove()
        self.assertEqual(len(calls),1)
        self.assertTrue(all(torch.count_nonzero(s)==0 for s in calls[0][1]))

    def test_history_probe_detects_effect_and_missing_history(self):
        cfg=config(); model=build_mos_model(cfg).train()
        model.temporal.gamma.data.fill_(1.)
        criterion=trainer.make_criterion(cfg,torch.device('cpu'))
        x,valid,dt,target,_=next(iter(loader(count=1)))
        for available in (True,False):
            valid[:,0]=available
            model.zero_grad(set_to_none=True)
            logits,bank=model(x,valid,dt,return_training_usage=True)
            stats=TemporalUsageStatistics(SETTINGS,torch.device('cpu'))
            stats.watch(bank)
            criterion(logits,target).backward(); stats.unwatch()
            stats.probe(model,bank,target,criterion)
            result=stats.finish(model,criterion)
            if available:
                self.assertGreater(result['usage_history_bottleneck_grad_rms'],0)
                self.assertGreater(result['usage_probe_mask_history_moving_probability_change'],0)
            else:
                self.assertEqual(result['usage_history_bottleneck_grad_rms'],0)
                self.assertEqual(result['usage_probe_mask_history_moving_probability_change'],0)
                self.assertEqual(result['usage_history_available_ratio'],0)
                self.assertEqual(result['usage_attention_null_mass'],1)

    def test_no_moving_targets_and_ignored_pixels_count_consistently(self):
        cfg=config(); model=build_mos_model(cfg).train()
        criterion=trainer.make_criterion(cfg,torch.device('cpu'))
        x,valid,dt,target,_=next(iter(loader(count=1)))
        target[target!=-1]=0
        logits,bank=model(x,valid,dt,return_training_usage=True)
        criterion(logits,target).backward()
        stats=TemporalUsageStatistics(SETTINGS,torch.device('cpu'))
        stats.probe(model,bank,target,criterion)
        result=stats.finish(model,criterion)
        self.assertEqual(result['usage_probe_moving_target_pixels'],0)
        self.assertEqual(result['usage_probe_valid_pixels'],int((target!=-1).sum()))
        self.assertTrue(all(np.isfinite(v) for v in result.values()))

    def test_paired_state_restores_buffers_and_all_cpu_rng_on_exception(self):
        model = torch.nn.BatchNorm2d(2).train()
        buffers = copy.deepcopy(model.state_dict())
        torch_state = torch.get_rng_state()
        random_state = random.getstate()
        numpy_state = np.random.get_state()
        with self.assertRaisesRegex(RuntimeError,'probe failure'):
            with paired_train_state(model) as reset:
                one = torch.rand(4)
                random.random(); np.random.rand()
                model(torch.randn(2,2,4,4))
                reset()
                self.assertTrue(torch.equal(one,torch.rand(4)))
                raise RuntimeError('probe failure')
        assert_nested_equal(buffers,model.state_dict())
        self.assertTrue(torch.equal(torch_state,torch.get_rng_state()))
        self.assertEqual(random_state,random.getstate())
        np.testing.assert_equal(numpy_state,np.random.get_state())
        self.assertTrue(model.training)

    def test_sampling_and_validation_do_not_probe_all_batches(self):
        cfg=config()
        model=build_mos_model(cfg)
        criterion=trainer.make_criterion(cfg,torch.device('cpu'))
        optimizer=torch.optim.SGD(model.parameters(),lr=.001)
        result=trainer.run_phase(model,loader(),criterion,torch.device('cpu'),optimizer,
            torch.amp.GradScaler('cuda',enabled=False),temporal_usage=dict(enabled=True,every_n_batches=2))
        self.assertEqual(result['usage_probe_batches'],2)
        with patch.object(model,'training_usage_probe',side_effect=AssertionError('No eval probes')):
            val=trainer.run_phase(model,loader(count=1),criterion,torch.device('cpu'),temporal_usage=SETTINGS)
        self.assertFalse(any(k.startswith('usage_') for k in val))

    def test_nonfinite_probe_is_excluded_and_state_restored(self):
        cfg=config(); model=build_mos_model(cfg).train()
        x,valid,dt,target,_=next(iter(loader(count=1)))
        logits,bank=model(x,valid,dt,return_training_usage=True)
        criterion=trainer.make_criterion(cfg,torch.device('cpu'))
        criterion(logits,target).backward()
        before=copy.deepcopy(model.state_dict()); rng=torch.get_rng_state()
        stats=TemporalUsageStatistics(SETTINGS,torch.device('cpu'))
        original=model.training_usage_probe
        def probe(bank,mode):
            output=original(bank,mode)
            return output*float('nan') if mode=='mask_history' else output
        with patch.object(model,'training_usage_probe',side_effect=probe):
            stats.probe(model,bank,target,criterion)
        result=stats.finish(model,criterion)
        self.assertEqual(result['usage_probe_batches'],0)
        self.assertEqual(result['usage_probe_nonfinite_batches'],1)
        assert_nested_equal(before,model.state_dict())
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_full_trainer_writes_csv_metadata_and_reloadable_checkpoint(self):
        from test_mfmos_residual import make_fixture
        with tempfile.TemporaryDirectory() as directory:
            directory=Path(directory)
            fixture,_=make_fixture(directory/'data')
            cfg=config()
            cfg['dataset_path']=fixture['dataset_path']
            cfg['mos_data_params'].update(train_sequences=['00'],val_sequences=['08'],test_sequences=['11'])
            cfg['mos_log_params'].update(log_root=str(directory/'runs'),use_tensorboard=False)
            cfg['mos_train_params']['temporal_usage_tracking']=SETTINGS
            path=directory/'usage.yaml'; path.write_text(yaml.safe_dump(cfg))
            args=SimpleNamespace(cfg_path=str(path),log_root=None,device='cpu',dry_run=False,
                                 epochs=1,batch_size=1,num_workers=0,max_batches=2)
            trainer.train(args,torch.device('cpu'))
            run=next((directory/'runs').iterdir())
            with (run/'csv/epochs.csv').open() as handle:
                rows=list(csv.DictReader(handle))
            self.assertEqual(len(rows),1)
            self.assertEqual(float(rows[0]['train_usage_probe_batches']),2)
            self.assertNotIn('val_usage_probe_batches',rows[0])
            resolved=yaml.safe_load((run/'config.yaml').read_text())
            self.assertTrue(resolved['run_metadata']['temporal_usage_tracking']['preserve_rng_and_buffers'])
            checkpoint=torch.load(run/'checkpoints/last.pt',weights_only=False)
            build_mos_model(cfg).load_state_dict(checkpoint['model_state_dict'],strict=True)

    def test_two_rank_ddp_accumulation_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(distributed_worker,args=(str(Path(directory)/'rendezvous'),),nprocs=2,join=True)


if __name__=='__main__':
    unittest.main()
