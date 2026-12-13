"""Local learning, carry boundaries and fairness of the isolated writer study."""
from dataclasses import replace
import unittest

import torch

from serna.hybrid_comparison import panel, grade, predict as old_predict
from serna.hybrid_writer import HybridWriter
from serna import meta_sessions
from serna.metaplastic import MetaWriter
from serna.meta_study import _noisy, _read, freeze, grade_branches, mean_gates, practice_loss, predict


class TestMeta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(109)
            self.parent = HybridWriter()
            self.model = MetaWriter.from_hybrid(self.parent)
        self.a,self.k = panel(61,1,exam=True)
        self.b,self.other = panel(62,1,exam=True)
        self.args = self.a,self.b,_noisy(self.a,self.k)

    def test_graded_bcm_reverses_on_binary_teaching_signals(self):
        x,y = torch.ones(1,1,1), torch.ones(1,2,1)
        activity = torch.tensor([[[.1],[.8]]])
        result = self.model.drives(x,y,activity,y*.5)[3]
        self.assertLess(result[0,0,0],0)
        self.assertGreater(result[0,1,0],0)

    def test_sustained_contradiction_releases_stability(self):
        s = self.model.empty(1,2,1)
        s = replace(s,fast=torch.ones_like(s.fast),slow=torch.ones_like(s.slow),
                    protection=torch.full_like(s.fast,.92))
        y = torch.tensor([[-1.,1.]])
        first,_ = self.model.observe(s,torch.ones(1,1),y)
        second,_ = self.model.observe(first,torch.ones(1,1),y)
        self.assertGreater(first.protection[0,0,0]-second.protection[0,0,0],
                           s.protection[0,0,0]-first.protection[0,0,0])
        self.assertLess(second.protection[0,0,0],second.protection[0,1,0])
        self.assertLess(second.fast[0,0,0],second.fast[0,1,0])

    def test_only_bounded_summaries_survive_a_reset(self):
        empty = self.model.empty(4,12,79)
        state,_ = _read(self.model,empty,self.a.cues,self.a.observations,())
        carry = self.model.carry(state)
        for field in (carry.count,carry.trace,carry.evidence,carry.strategy[...,1:17]):
            self.assertFalse(field.any())
        self.assertTrue(torch.equal(carry.fast,state.slow))
        self.assertTrue((carry.protection<=state.protection).all())
        self.assertTrue(carry.strategy[...,17:].any())
        self.model.remember(state,"world")
        self.assertFalse(self.model.speech_profile.any())
        self.assertFalse(self.model.predictor_profile.any())
        new = self.model.prime(empty,"world")
        self.assertTrue(torch.equal(new.strategy[0],carry.strategy.mean(0)))
        self.assertFalse(new.fast.any())
        new.protection.zero_()
        self.assertTrue(self.model.world_profile[...,9:].any())
        with self.assertRaises(ValueError):
            self.model.prime(empty,"speech")

    def test_practice_trains_carry_and_keeps_profiles_clean(self):
        loss = practice_loss(self.model,91,3)
        loss.backward()
        for part in (self.model.controller,self.model.adaptation.gates,self.model.adaptation.persistence):
            grads = [p.grad for p in part.parameters()]
            self.assertTrue(all(g.isfinite().all() for g in grads))
            self.assertTrue(any(g.any() for g in grads))
        self.assertFalse(any(x.any() for x in self.model.buffers()))

    def test_control_reproduces_baseline_and_mean_hooks_restore(self):
        actual = grade_branches(predict(self.parent,*self.args),self.k,self.other)
        for k,v in grade(old_predict(self.a,writer=self.parent),self.k).items():
            torch.testing.assert_close(actual[k],v)
        before = predict(self.model,*self.args)
        with freeze(self.model,mean_gates(self.model,137)):
            fixed = predict(self.model,*self.args)
        self.assertFalse(torch.equal(fixed[0][0],before[0][0]))
        torch.testing.assert_close(before,predict(self.model,*self.args),rtol=0,atol=0)
        cold = grade_branches(predict(self.model,*self.args,reset=True),self.k,self.other)
        self.assertFalse(cold["history_gain_8"].any())

    def test_eight_resets_use_disjoint_inputs_and_preserve_unchanged_rules(self):
        (cues,labels,queries),key = meta_sessions.series(8765,2)
        for x in torch.cat((cues,queries),1):
            self.assertEqual(len(x.unique(dim=0)),56)
        a,b = labels.chunk(2)
        self.assertEqual((a!=b).sum((0,2)).tolist(),([0]*8+[len(a)]*8)*2)
        predictions = meta_sessions.run(self.model,cues,labels,queries)
        left,right = predictions.chunk(2)
        torch.testing.assert_close(left[:,:2],right[:,:2],atol=0,rtol=0)
        self.assertEqual(meta_sessions.grade(predictions,*key)["changed"].shape,(8,))
