"""Whole-model credit, stream continuity, and independence of private tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from serna.base import load_base
from serna import continuous_banks as banks
from serna.continuous_unlocked import unlocked, experience, _snapshot
from serna.custom import REGIONS
from serna.grouped import grouped_signal
from serna.learner_generations import branch, Config
from tests.test_base import tiny_base


class UnlockedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def model(self, *, checkpoint=False):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(233)
            base = tiny_base(Path("."))
            if checkpoint:
                base.sleep(updates=1,seed=7)
            base.upgrade_writer()
            base.upgrade_plasticity()
            branch(base,32,Config(),0)
        return base

    def test_deferred_matches_direct_gradients(self):
        core = self.model().core
        block = core.blocks[0]
        block.requires_grad_(True)
        block.plastic_indices = tuple(range(len(block.skills)))
        inputs = []
        for n in (2,4,7):
            x = torch.randn(3,n,len(REGIONS),core.config.width//len(REGIONS),requires_grad=True)
            a = torch.randn(3,n,len(REGIONS),core.config.skills).relu()
            a[:,:,1,0] = 0.
            inputs.append((x,a.requires_grad_(),torch.randn_like(x)))
        def run():
            sum((grouped_signal(block,x,a)*go).sum() for x,a,go in inputs).backward()
        run()
        expected = [torch.stack([unit[i].weight.grad for unit in block.skills]) for i in (0,2)]
        upstream = [(x.grad.clone(),a.grad.clone()) for x,a,_ in inputs]
        block.zero_grad(set_to_none=True)
        for x,a,_ in inputs:
            x.grad = a.grad = None
        with banks.capture(core) as records:
            run()
        self.assertFalse(hasattr(block,"collect_glu"))
        actual = banks.gradients(block,records[0])
        for got,want in zip(actual,expected,strict=True):
            torch.testing.assert_close(got,want,atol=3e-6,rtol=1e-5)
        for (x,a,_),(dx,da) in zip(inputs,upstream,strict=True):
            torch.testing.assert_close(x.grad,dx)
            torch.testing.assert_close(a.grad,da)

    def batch(self):
        rng = torch.Generator().manual_seed(6199)
        x,y,q = torch.randint(2,(3,3,32,7),generator=rng).float()*2-1
        return x,y,q

    def test_all_regions_and_delayed_updates(self):
        base = self.model(checkpoint=True)
        x,y,q = self.batch()
        cue = base.table.clone()
        with unlocked(base) as learner:
            net = base.net
            state = net.empty(len(x))
            self.assertEqual(sum(learner.sizes.values()),sum(p.numel() for p in
                             set(base.core.parameters()) | set(net.parameters())))
            for i in range(2):
                batch = slice(i*16,i*16+16)
                state,_,info = experience(base,state,x[:,batch],y[:,batch],q,learner)
                self.assertEqual(info["adam_step"],i+1)
                self.assertTrue(all(n>0 for n in info["changed"].values()))
                self.assertTrue((torch.tensor(info["regional"]).sum((0,2))>0).all())
                self.assertTrue(torch.equal(state.experience.x,x[:,:(i+1)*16]))
            self.assertEqual(state.events,10)
            self.assertFalse(torch.equal(cue,base.table))
            self.assertTrue(learner.moments)
        self.assertFalse(any(p.requires_grad for p in base.core.parameters()))
        with TemporaryDirectory() as tmp:
            identity = _snapshot(base,Path(tmp),state,learner)
            endpoint = load_base(Path(tmp)/"endpoint",device="cpu")
            self.assertEqual(identity,endpoint.identity)
            torch.testing.assert_close(base.core.state_dict(),endpoint.core.state_dict(),rtol=0,atol=0)
            torch.testing.assert_close(base.net.state_dict(),endpoint.net.state_dict(),rtol=0,atol=0)
            torch.testing.assert_close(base.table,endpoint.table,rtol=0,atol=0)

    def test_probe_settings_do_not_train(self):
        x,y,q = self.batch()
        def perform(probes):
            base = self.model()
            with unlocked(base) as learner:
                state,scores,_ = experience(base,base.net.empty(len(x)),x[:,:16],y[:,:16],probes,learner)
            return scores, state, list(base.core.parameters())+list(base.net.parameters())
        a,u,one = perform(q)
        b,v,two = perform(-q)
        self.assertFalse(torch.equal(a,b))
        self.assertTrue(torch.equal(u.memory.fast,v.memory.fast))
        self.assertTrue(all(torch.equal(p,r) for p,r in zip(one,two,strict=True)))
