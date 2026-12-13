"""Live-state identity and causality checks for uninterrupted learning."""
from dataclasses import is_dataclass,fields
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from serna.continuous_run import experience,detach
from serna.continuous_report import _repeat
from serna.continuous_worlds import PAIRS
from serna.learner_generations import branch, Config
from serna.uncapped_study import fingerprint
from tests.test_base import tiny_base


def check_detach(test,old,new):
    if is_dataclass(old):
        for f in fields(old):
            check_detach(test,getattr(old,f.name),getattr(new,f.name))
    elif isinstance(old,torch.Tensor):
        test.assertFalse(new.requires_grad)
        test.assertEqual(old.data_ptr(),new.data_ptr())
    else:
        test.assertEqual(old,new)


class ContinuousRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        rng = torch.Generator().manual_seed(33123)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(91)
            base = tiny_base(Path("."))
            base.upgrade_writer()
            base.upgrade_plasticity()
            self.base = base
        self.writer = branch(base,32,Config(),0)
        x = torch.randint(2,(2,64,7),generator=rng).float()*2-1
        y = x[:,:32].clone()
        y[:,:,1] *= -x[:,:32,2]
        y[:,:,3] *= -x[:,:32,4]*x[:,:32,5]
        self.x,self.y,self.q = x[:,:32],y,x[:,32:]

    def test_boundaries_keep_state_and_optimizer(self):
        net,table = self.base.net,self.base.table
        state = net.empty(2)
        self.writer.requires_grad_(True)
        opt = torch.optim.AdamW(self.writer.parameters(),lr=.0007,weight_decay=0.)
        before = fingerprint(self.writer)
        with patch.object(net,"empty",side_effect=AssertionError("unexpected reset")), \
             patch.object(self.writer,"carry",side_effect=AssertionError("unexpected reset")):
            for block in range(2):
                sl = slice(16*block,16*block+16)
                old = state
                state,scores,record = experience(net,table,state,self.x[:,sl],self.y[:,sl],self.q,opt)
                check_detach(self,state,detach(state))
                self.assertEqual(record["adam_step"],block+1)
                self.assertEqual(state.events,(block+1)*5)
                self.assertTrue((state.memory.count==16*(block+1)).all())
                self.assertTrue(torch.equal(state.experience.x,self.x[:,:16*(block+1)]))
                if block:
                    self.assertTrue(torch.equal(scores[:,0],previous))
                    self.assertTrue(old.native.recurrence.any())
                previous = scores[:,-1]
        self.assertNotEqual(fingerprint(self.writer),before)

    def test_probes_cannot_change_learning(self):
        net,table = self.base.net,self.base.table
        initial = fingerprint(self.writer)
        def run(y,q):
            return experience(net,table,net.empty(2),self.x[:,:16],y,q,None)
        y = self.y[:,:16]
        state,a,_ = run(y,self.q)
        other,b,_ = run(y,-self.q)
        for old,new in zip(state.memory.tensors(),other.memory.tensors(),strict=True):
            self.assertTrue(torch.equal(old,new))
        self.assertTrue(torch.equal(state.monitor.hidden,other.monitor.hidden))
        self.assertTrue(torch.equal(state.native.recurrence,other.native.recurrence))
        self.assertFalse(torch.equal(a,b))
        changed = y.clone()
        changed[:,8:] *= -1
        _,c,_ = run(changed,self.q)
        self.assertTrue(torch.equal(a[:,:5],c[:,:5]))
        self.assertEqual(initial,fingerprint(self.writer))

    def test_repetition_adjusts_for_starting_knowledge(self):
        def row(v):
            return dict(curve=[v]*6,early=v,lift=0.,learn=0.,side=[.5]*6,exact=[0.]*6,
                        reached75=0.,examples75=17.,below75_count=3,
                        below75_examples75=17.,below75_reached75=0.)
        value = _repeat([[{k:row(.6 if i>=3 else .5) for _,_,k in PAIRS} for i in range(6)]])
        self.assertAlmostEqual(value["all"]["changes"]["early"]["mean"],.1)
        self.assertAlmostEqual(value["all"]["changes"]["lift"]["mean"],0.)
