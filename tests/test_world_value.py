from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from serna.circuit_panels import panels
from serna.custom import CustomSerena, SerenaConfig
from serna.world_value import beliefs, fork, objective
from serna.world_value_exam import compare, histories, load_policy
from serna.world_value_train import alternatives, collect, train_values
from serna.wide_world_train import save_writer


class ValueExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(731)
            model = CustomSerena(replace(SerenaConfig.tiny(),width=96)).attach_verifier()
            model.eval().requires_grad_(False)
            model.verifier.ready.fill_(True)
            model.enable_batched()
            cls.net = model.world_learner(64).eval().requires_grad_(False)
            cls.table = cls.net.encoder.base.cues
            panel = panels("cpu",worlds=1,offset=96000,variable=True)
            cls.x = panel.x[0,:4,:20]
            cls.y = panel.y[0,:4,:20]
            cls.q = panel.q[0,:4]
            cls.history = histories(panel,96000)
            cls.target = -cls.q*panel.truth[0,:4]
            cls.priorities = torch.rand(4,16)
            data = collect(cls.net,cls.table,7,1,4)
            cls.policies = train_values(*data,7,2)

    def test_forks_share_no_writable_memory(self):
        base,_ = self.net.observe(self.net.empty(4),self.x[:,:4],self.y[:,:4],self.table)
        b = fork(base,torch.tensor([0,0,1]))
        for t in (b.monitor.hidden,b.monitor.regions,b.memory.fast,b.native.recurrence[0],
                  b.native.fast_weights,b.context,b.relation):
            t[0].add_(1)
            self.assertFalse(torch.equal(t[0],t[1]))
        self.assertTrue(torch.equal(b.monitor.hidden[1],base.monitor.hidden[0]))
        self.assertTrue(torch.equal(b.monitor.regions[1],base.monitor.regions[0]))
        self.assertTrue(torch.equal(b.memory.fast[1],base.memory.fast[0]))
        self.assertTrue(torch.equal(b.native.recurrence[:,1],base.native.recurrence[:,0]))

    def test_practice_probes_only_affect_labels(self):
        base,_ = self.net.observe(self.net.empty(4),self.x[:,:4],self.y[:,:4],self.table)
        x,y = self.x[:,4:7],self.y[:,4:7]
        inputs,labels = alternatives(self.net,self.table,base,x,y,self.q,self.target)
        flipped,changed = alternatives(self.net,self.table,base,x,y,self.q,-self.target)
        self.assertTrue(torch.equal(inputs,flipped))
        self.assertFalse(torch.equal(labels,changed))
        before = ((self.net.predict(base,self.q,self.table)>0)==(self.target>0)).all(-1)
        for i in range(3):
            start = fork(base,torch.arange(4))
            state,_ = self.net.observe(start,x[:,i:i+1],y[:,i:i+1],self.table)
            after = ((self.net.predict(state,self.q,self.table)>0)==(self.target>0)).all(-1)
            torch.testing.assert_close(labels[:,i],after.float().mean(1)-before.float().mean(1))

    def test_ranking_rewards_right_order_and_ignores_ties(self):
        truth = torch.tensor([[.1,.2,.3]])
        same = torch.zeros_like(truth)
        self.assertLess(objective(truth,truth,True),objective(truth.flip(1),truth,True))
        self.assertEqual(objective(truth,same,True),objective(truth,same,False))

    def test_audit_does_not_change_choices_and_scores_are_blind(self):
        init = self.net.empty(4)
        net = self.net
        history = (self.y,None,None)
        a = compare(net,self.table,self.policies,self.x,history,self.q,self.priorities,audit=True)
        b = compare(net,self.table,self.policies,self.x,history,self.q.flip(1),self.priorities)
        for key in ("original","pointwise","ranked","uncertainty","random","matched","elective"):
            self.assertTrue(torch.equal(a[key],b[key].flip(1)))
        for key in ("original","pointwise","ranked","uncertainty"):
            picks = a[key+"_choices"]
            self.assertTrue(torch.equal(a["audit/"+key].argmax(1)+4,picks[:,0]))
            self.assertTrue(all(len(set(row))==4 for row in picks.tolist()))
        self.assertEqual(a["audit/predictions"].shape,(4,16,128))
        self.assertTrue(torch.equal(a["retention_before"],a["retention_after"]))
        state,_ = net.observe(init,self.x[:,:4],self.y[:,:4],self.table)
        values = beliefs(net,state,self.x[:,4:],self.table)
        torch.testing.assert_close(self.policies["ranked"](values)-.001,a["audit/ranked"])
        self.assertTrue(torch.equal(self.history["drift"][0][:4],self.y))
        self.assertTrue(((self.history["drift"][2]>=4)&(self.history["drift"][2]<8)).all())

    def test_policy_can_be_loaded_without_altering_original_writer(self):
        state = self.net.empty(4)
        original = self.net.options(state,self.x,self.table)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            save_writer(root,"ranked-7",self.policies["ranked"])
            self.net.inquiry_value = load_policy(root,7,"ranked","cpu")
            try:
                scores = self.net.options(state,self.x,self.table)
                self.assertFalse(torch.equal(original[1],scores[1]))
                self.assertEqual(int(scores[0][:,-1].count_nonzero()),0)
            finally:
                del self.net.inquiry_value
        self.assertTrue(torch.equal(original[1],self.net.options(state,self.x,self.table)[1]))
