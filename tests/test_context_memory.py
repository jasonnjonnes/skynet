"""Sensor-only memory inference, causal support and live integration."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serna.context_memory import HAZARD, infer
from serna.continuous_run import experience
from serna.learner_generations import Config, branch
from serna.continuous_worlds import SEEDS
from serna.memory_report import _revisit, summarize
from serna.subconscious import effect
from serna.world_value import fork
from tests.test_base import tiny_base


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_beta_posterior_and_no_periodic_restart(self):
        signs = torch.ones(2,53,5)
        signs[1,37:] = -1
        start = torch.zeros(2,0)
        post,lengths = infer(start,signs[:,:0],signs)
        self.assertTrue(torch.equal(lengths[0],torch.arange(1,54)))
        self.assertEqual(int(lengths[1,-1]),16)
        self.assertTrue(torch.allclose(post.exp().sum(1),torch.ones(2)))
        same = torch.ones(1,2,1)
        lp,_ = infer(start[:1],same[:,:0],same)
        self.assertAlmostEqual(float(lp[0,0].exp()),HAZARD*.5/(HAZARD*.5+(1-HAZARD)*.75))

    def test_partition_and_causality(self):
        rng = torch.Generator().manual_seed(441)
        signs = torch.randint(2,(3,43,7),generator=rng).float()*2-1
        start = torch.zeros(3,0)
        full,spans = infer(start,signs[:,:0],signs)
        lp,head = infer(start,signs[:,:0],signs[:,:19])
        rest,tail = infer(lp,signs[:,:19],signs[:,19:])
        torch.testing.assert_close(full,rest)
        self.assertTrue(torch.equal(spans,torch.cat((head,tail),1)))
        altered = signs.clone()
        altered[:,19:] *= -1
        _,other = infer(start,signs[:,:0],altered)
        self.assertTrue(torch.equal(head,other[:,:19]))

    def test_rate_only_evidence_can_miss_rule_reversals(self):
        # Positive and negative effects remain equally likely. The input
        # relationship reverses after 40 samples but the rate model misses it.
        cues = torch.tensor([1.,-1.]).repeat(40).view(1,80,1)
        effects = cues.clone()
        effects[:,40:] *= -1
        _,spans = infer(torch.empty(1,0),effects[:,:0],effects)
        self.assertEqual(int(spans[0,-1]),80)

    def model(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(6814)
            base = tiny_base(Path("."))
            base.upgrade_writer()
            base.upgrade_plasticity()
            branch(base,32,Config(),0)
            return base

    def test_support_preserves_history_and_forks_per_lane(self):
        base = self.model()
        net = base.net
        rng = torch.Generator().manual_seed(51)
        x = torch.randint(2,(2,34,7),generator=rng).float()*2-1
        y = x.clone()
        y[1,21:] *= -1
        state = net.empty(2,infer_context=True)
        cues = []
        for start,stop in ((0,9),(9,16),(16,25),(25,34)):
            cues.append(net.cues(x[:,start:stop],base.table,state.context))
            state,_ = net.observe(state,x[:,start:stop],y[:,start:stop],base.table)
        self.assertEqual(state.working.count.flatten().tolist(),[34,13])
        self.assertTrue(torch.equal(state.experience.x,x))
        self.assertTrue(torch.equal(state.experience.y,y))
        self.assertTrue((state.memory.count==34).all())
        all_cues = torch.cat(cues,1)
        torch.testing.assert_close(state.memory.evidence,effect(x,y).mT@all_cues,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(state.working.evidence[1],effect(x,y)[1,21:].T@all_cues[1,21:])
        cloned = fork(state,torch.tensor([1,0,1]))
        self.assertEqual(cloned.working.count.flatten().tolist(),[13,34,13])
        cloned.working.cues.zero_()
        self.assertGreater(float(state.working.cues.abs().sum()),0.)

    def test_hidden_questions_cannot_change_updates(self):
        x = torch.randint(2,(3,48,7),generator=torch.Generator().manual_seed(811)).float()*2-1
        def learn(q):
            base = self.model()
            net = base.net
            net.writer.requires_grad_(True)
            opt = torch.optim.AdamW(net.writer.parameters(),lr=.0007,weight_decay=0.)
            state,scores,_ = experience(net,base.table,net.empty(3,infer_context=True),
                                        x[:,:16],-x[:,:16],q,opt)
            return net.writer.state_dict(),state,scores
        one,a,sa = learn(x[:,16:])
        two,b,sb = learn(-x[:,16:])
        self.assertFalse(torch.equal(sa,sb))
        torch.testing.assert_close(one,two,atol=0,rtol=0)
        torch.testing.assert_close(a.working.log_prob,b.working.log_prob)
        torch.testing.assert_close(a.memory.fast,b.memory.fast)

    def test_reminders_grade_only_the_chosen_output(self):
        truth = torch.ones(2,32,7)
        active = torch.tensor([[2,3,4],[4,3,2]])
        scores = -torch.ones(2,2,32,7)
        scores[0,1,:,2] = 1
        scores[1,1,:,4] = 1
        self.assertEqual(_revisit(scores,SimpleNamespace(active=active,truth=truth)),[0.,1.])

    def test_pool_only_distinct_sequences_on_same_plan(self):
        def study(offset):
            plan = dict(parent="test",seeds=list(SEEDS[offset:offset+3]))
            runs = {}
            for mode,score in (("lifetime",.5),("inferred",.625)):
                rounds = [dict(curve=[.5]+[score]*5,early=score,lift=score-.5,final=score,
                               constant_rate=0.,constant_count=0,task_count=6) for _ in range(6)]
                for row in rounds[:5]:
                    row.update(uncued=.5,reminded=.75)
                runs[mode] = [dict(analog=rounds,source=rounds,challenge=rounds) for _ in range(3)]
            return plan,runs
        with patch("serna.memory_report._runs",side_effect=study):
            with self.assertRaises(ValueError):
                summarize(0,0)
            combined = summarize(0,3)
        self.assertEqual(combined["metrics"]["inferred"]["analog"]["last"]["task_count"],72)
        self.assertEqual(combined["late_paired"]["analog"]["lift"],[.125]*6)
        self.assertEqual(combined["retention"]["inferred"]["analog"]["reminded"],.75)
