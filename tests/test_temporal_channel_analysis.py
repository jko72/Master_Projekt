"""Check intervention isolation and correct pooled metric aggregation."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from helper.temporal_channel_analysis import intervention_names, intervene, iou_from_counts


class TemporalChannelTests(unittest.TestCase):
    def setUp(self):
        self.x=torch.arange(1,9).float().reshape(1,8,1,1).expand(1,8,3,5).clone()

    def test_interventions_preserve_original_and_unaffected_channels(self):
        source=self.x.clone()
        for name in intervention_names():
            y=intervene(self.x,name)
            self.assertEqual(y.shape,self.x.shape)
            self.assertTrue(torch.equal(self.x,source))
        for k in range(8):
            drop=intervene(self.x,f'drop_{k+1}')
            neighbor=intervene(self.x,f'neighbor_{k+1}')
            keep=[j for j in range(8) if j!=k]
            self.assertTrue(torch.equal(drop[:,keep],source[:,keep]))
            self.assertTrue(torch.equal(neighbor[:,keep],source[:,keep]))
            self.assertEqual(int(drop[:,k].count_nonzero()),0)
            donor=1 if k==0 else k-1
            self.assertTrue(torch.equal(neighbor[:,k],source[:,donor]))

    def test_group_controls(self):
        self.assertEqual(int(intervene(self.x,'only_4').count_nonzero()),15)
        self.assertEqual(int(intervene(self.x,'short_1_4')[:,4:].count_nonzero()),0)
        self.assertEqual(int(intervene(self.x,'long_5_8')[:,:4].count_nonzero()),0)
        self.assertTrue((intervene(self.x,'repeat_8')==8).all())
        self.assertEqual(int(intervene(self.x,'zero_all').count_nonzero()),0)
        with self.assertRaises(ValueError):
            intervene(self.x,'drop_9')

    def test_pool_counts_before_iou(self):
        counts=np.array([[1,0,0,100],[0,0,99,100]])
        self.assertAlmostEqual(float(iou_from_counts(counts.sum(0))),.01)
        self.assertNotAlmostEqual(float(np.mean(iou_from_counts(counts))),.01)

    def test_signed_gate_derivative_equals_signed_gradient_times_input(self):
        x=self.x.clone().requires_grad_()
        weights=torch.linspace(-.01,.01,8).reshape(1,8,1,1)
        score=((x*weights).sum(1).tanh()).mean()
        gradient=torch.autograd.grad(score,x)[0]
        gates=torch.ones((1,8,1,1),requires_grad=True)
        gated_score=((self.x*gates*weights).sum(1).tanh()).mean()
        gate_grad=torch.autograd.grad(gated_score,gates)[0].flatten()
        torch.testing.assert_close(gate_grad,(gradient*x.detach()).sum((0,2,3)))


if __name__=='__main__':
    unittest.main()
