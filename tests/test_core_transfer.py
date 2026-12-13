from copy import deepcopy
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import torch

from serna.circuit_panels import pack
from serna.core_transfer import BUDGETS, GROUPS, _domain, _exam, _outcome, compare, evaluate, study
from serna.custom import CustomSerena, SerenaConfig


class Unassisted(torch.nn.Module):
    """Predict no change, while checking exactly what reaches the model."""
    def __init__(self):
        super().__init__()
        self.skills = object()
        self.frozen = torch.nn.Linear(3,1).eval()
        self.calls = []

    def empty(self,n):
        assert self.skills is None
        return 0

    def predict(self,state,q,table):
        assert self.skills is None and not torch.is_grad_enabled() and not self.training
        self.calls.append(("predict",state,q.clone()))
        return torch.zeros_like(q)

    def observe(self,state,x,y,table):
        assert self.skills is None and not torch.is_grad_enabled() and not self.training
        self.calls.append(("observe",state,x.clone(),y.clone()))
        return state+x.size(1),None


class CoreTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_disjoint_inputs_fixed_law_and_no_rng_side_effects(self):
        original = torch.random.get_rng_state()
        seed = 991
        order,signs,_ = _domain(seed)
        def apply(x):
            return _outcome(x,order[:5].expand(len(x),-1),signs.expand(len(x),-1),
                            order[9:].expand(len(x),-1))
        seen = []
        for cycle in range(1,5):
            x,y,q,t = study(seed=seed,cycle=cycle)
            self.assertEqual(x.shape,(12,32,12))
            self.assertEqual(q.shape,(12,16,12))
            self.assertTrue(torch.equal(y,apply(x)))
            self.assertTrue(torch.equal(t,apply(q)))
            self.assertTrue(torch.equal(x[:3],study(seed=seed,cycle=cycle,batch=3)[0]))
            seen.extend([pack(x).flatten(),pack(q).flatten()])
        x,y,q,t,_ = _exam(seed,8)
        self.assertTrue(torch.equal(y[:8],apply(x[:8])))
        self.assertTrue(torch.equal(t[:8],apply(q[:8])))
        seen.extend([pack(x).flatten(),pack(q).flatten()])
        self.assertEqual(torch.cat(seen).unique().numel(),4*12*48+5*8*40)
        self.assertTrue(torch.equal(original,torch.random.get_rng_state()))
        self.assertFalse(torch.equal(x,_exam(seed+1,8)[0]))
        for cycle,batch in [(0,2),(5,2),(1,0),(1,13)]:
            with self.assertRaises(ValueError):
                study(seed=seed,cycle=cycle,batch=batch)
        with self.assertRaises(ValueError):
            _exam(seed,9)

    def test_changed_rules_and_moved_destinations_with_identical_inputs(self):
        # Reuse one input panel to inspect all the hidden laws.
        seed = 103
        order,signs,_ = _domain(seed)
        # Use broader coverage than the first contiguous forty states.
        codes = torch.randperm(4096,generator=torch.Generator().manual_seed(18))[:40]
        with patch("serna.core_transfer._domain",return_value=(order,signs,codes.repeat(103)[:4096])):
            x,y,q,t,focus = _exam(seed,1)
        states = torch.cat((x,q),1)
        self.assertTrue(torch.equal(states,states[0].expand_as(states)))
        bits = torch.cat((y,t),1) != states
        old = order[9:]
        moved = focus[2][0]
        self.assertFalse(torch.isin(old,moved).any())
        self.assertTrue(torch.equal(bits[0,:,old], bits[2,:,moved]))
        for idx in (1,3):
            self.assertEqual(focus[idx][0].tolist(),old[2:].tolist())
            self.assertTrue(torch.equal(bits[0,:,old[:2]],bits[idx,:,old[:2]]))
            self.assertFalse(torch.equal(bits[0,:,old[2]],bits[idx,:,old[2]]))
        self.assertTrue((bits[0,:,old]!=bits[4,:,old]).any(0).all())
        signed = states[3,:,order[:5]] * signs
        expected = torch.where(signed[:,0]>0,signed[:,1],signed[:,3])>0
        self.assertTrue(torch.equal(expected,bits[3,:,old[2]]))

    def test_paired_fresh_streams_and_no_answers_for_model(self):
        seed,n = 651,2
        net = Unassisted()
        bank,table = net.skills,torch.zeros(1)
        a = evaluate(net,table,seed=seed,n=n)
        self.assertIs(net.skills,bank)
        self.assertTrue(net.training)
        self.assertFalse(net.frozen.training)
        self.assertEqual([r[1] for r in net.calls if r[0]=="predict"],list(BUDGETS))
        for key in GROUPS:
            self.assertEqual(a[key]["accuracy"],[a[key]["no_change"]]*5)
            self.assertEqual(a[key]["target_accuracy"],[a[key]["target_no_change"]]*5)
            self.assertAlmostEqual(a[key]["auc"],a[key]["no_change"])
            self.assertAlmostEqual(a[key]["logscore"][0],-.69314718)
        x,y,q,t,focus = _exam(seed,n)
        rows = torch.cat([r[2] for r in net.calls if r[0]=="observe"],1)
        self.assertTrue(torch.equal(pack(rows).flatten().sort().values,pack(x).flatten().sort().values))
        self.assertTrue(torch.equal(pack(net.calls[0][2]).flatten().sort().values,
                                    pack(q).flatten().sort().values))
        with patch("serna.core_transfer._exam",return_value=(x,y,q,-t,focus)):
            b = evaluate(net,table,seed=seed,n=n)
        self.assertNotEqual(a["repeat"]["accuracy"],b["repeat"]["accuracy"])
        self.assertEqual(len(net.calls),18)
        for initial,later in zip(net.calls[:9],net.calls[9:],strict=True):
            self.assertEqual(initial[:2],later[:2])
            self.assertTrue(all(torch.equal(u,v) for u,v in zip(initial[2:],later[2:],strict=True)))
        with self.assertRaisesRegex(ValueError,"identical"):
            compare(a,b)
        with patch.object(net,"predict",side_effect=RuntimeError("timeout")):
            with self.assertRaisesRegex(RuntimeError,"timeout"):
                evaluate(net,table,seed=seed,n=1)
        self.assertIs(net.skills,bank)
        self.assertTrue(net.training)
        self.assertFalse(net.frozen.training)

    def test_paired_wins_and_losses(self):
        a = evaluate(Unassisted(),torch.zeros(1),seed=173,n=1)
        b = deepcopy(a)
        a["repeat"]["correct"][0] = [0b1010]
        b["repeat"]["correct"][0] = [0b0011]
        b["extension"]["target_auc"] -= .25
        diff = compare(a,b)
        self.assertEqual(diff["repeat"]["wins"],[1,0,0,0,0])
        self.assertEqual(diff["repeat"]["losses"],[1,0,0,0,0])
        self.assertEqual(diff["extension"]["target_auc"],-.25)
        json.dumps(diff,allow_nan=False)

    def test_real_tiny_learner_leaves_weights_and_library_intact(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(621)
            core = CustomSerena(replace(SerenaConfig.tiny(),width=96))
            core.attach_verifier().eval().requires_grad_(False)
            core.verifier.ready.fill_(True)
            core.enable_batched()
            net = core.world_learner(64).eval().requires_grad_(False)
            table = net.encoder.base.cues
            bank = net.bind_library(table)
            w = torch.randn(1,12,79)
            bank.library.store("memory","fixture",w.flatten(),w)
            orig = deepcopy(net.state_dict())
            with patch.object(bank,"auto_recall",side_effect=AssertionError("unexpected recall")):
                a = evaluate(net,table,seed=171,n=2)
            self.assertIs(net.skills,bank)
            self.assertEqual(len(bank.library),1)
            net.skills = None
            b = evaluate(net,table,seed=171,n=2)
            self.assertEqual(a,b)
            self.assertIsNone(net.skills)
            for k,v in orig.items():
                self.assertTrue(torch.equal(net.state_dict()[k],v))
            json.dumps(a,allow_nan=False)


if __name__=="__main__":
    unittest.main()
