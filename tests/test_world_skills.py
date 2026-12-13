"""Mechanical checks with prescribed weights and confidence, not a learning benchmark."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from serna.custom import CustomSerena, SerenaConfig
from serna.subconscious import effect
from serna.skill_circuits import cooperation
from serna.subconscious import features


def learner():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(54921)
        core = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
        core.verifier.ready.fill_(True)
        core.enable_batched()
        net = core.world_learner(64, bits=6).eval().requires_grad_(False)
    # Fix the advisory confidence independently of the examiner's observations.
    for p in net.verifier.answer.parameters():
        p.zero_()
    net.verifier.correction.weight.zero_()
    net.verifier.correction.bias.fill_(4.)
    return net, net.encoder.base.cues


def outcome(x, output=2, sensor=0):
    """Flip one output when the specified sensor is positive."""
    y = x.clone()
    y[...,output] = -x[...,output]*x[...,sensor]
    return y


class WorldSkillsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.net, self.table = learner()
        self.bank = self.net.bind_library(self.table)
        # Four disjoint panels for lessons, promotion, fresh support and exam.
        # Vary every sensor. Holding the high bits constant makes unrelated
        # products on those bits indistinguishable from the desired switch.
        ids = torch.tensor([*range(16),23,52,45,58,55,50,24,57,*range(32,40)])[:,None]
        x = 2*((ids >> torch.arange(self.net.bits)) & 1).float()-1
        self.x, self.q, self.support, self.exam = x[None].split(8,1)

    def candidate(self):
        state, _ = self.net.observe(self.net.empty(1), self.x, outcome(self.x), self.table)
        # The fixture supplies a known correct matrix after the writer's step.
        # Index 0 is the intercept, and index 1 is the first sensor.
        w = torch.zeros_like(state.memory.slow)
        # A zero logit has no margin. A provisional read leaves the live
        # writer in control there. Supply explicit evidence for no change.
        w[:,:,0] = -2.
        w[:,2,0] = 0.
        w[:,2,1] = 2.
        memory = replace(state.memory, fast=w.clone(), slow=w)
        return replace(state, memory=memory, relation=torch.zeros_like(w))

    def mixed_support(self):
        # Same rule, move the output, or require a different sensor entirely.
        x = self.support.expand(3,-1,-1)
        y = torch.cat([outcome(self.support),outcome(self.support,4),outcome(self.support,4,1)])
        return x, y

    def test_promote_reload_and_automatically_rebind_without_exam_feedback(self):
        state = self.candidate()
        report = self.net.promote(state,self.table,self.q,outcome(self.q))
        self.assertEqual((report["memory"],report["skill"]), (1,1))
        self.assertTrue(torch.equal(state.experience.x, self.x))
        self.assertTrue(torch.equal(state.experience.y, outcome(self.x)))
        with TemporaryDirectory() as directory:
            path = Path(directory)/"bank.safetensors"
            self.bank.save(path)
            # New learner and stream, no shared state or retained support.
            net, table = learner()
            with self.assertRaises(ValueError):
                net.bind_library(table+.01, path=path)
            bank = net.bind_library(table, path=path)
        self.assertEqual(len(bank.library),2)
        fresh = net.empty(3)
        self.assertEqual(fresh.experience.x.size(1),0)
        self.assertFalse(fresh.memory.fast.count_nonzero())
        x,y = self.mixed_support()
        partial,_ = net.observe(fresh,x[:,:4],y[:,:4],table)
        self.assertIsNotNone(partial.retrieval)
        recalled,_ = net.observe(partial,x[:,4:],y[:,4:],table)
        self.assertEqual(recalled.retrieval.memories.tolist(), [True,False,False])
        self.assertEqual(recalled.retrieval.skills.nonzero().tolist(), [[1,4]])
        self.assertTrue(torch.equal(recalled.experience.x, x))
        self.assertTrue(torch.equal(recalled.experience.y, y))
        weights = recalled.retrieval.weights
        self.assertTrue(torch.equal(weights[0],state.memory.slow[0]))
        self.assertTrue(torch.equal(weights[1,4],state.memory.slow[0,2]))
        self.assertFalse(torch.equal(recalled.memory.slow[0],weights[0]))
        self.assertTrue((recalled.retrieval.strength<1).all())
        pred = net.predict(recalled,self.exam.expand(3,-1,-1),table)
        target = effect(self.exam,outcome(self.exam)) > 0
        self.assertTrue(torch.equal(pred[0]>0,target[0]))
        self.assertTrue(torch.equal(pred[1,:,4]>0,target[0,:,2]))
        self.assertEqual(recalled.experience.x.size(1),8)
        self.assertEqual(len(bank.library),2)

    def test_provisional_recall_preserves_writer_gradients(self):
        self.net.promote(self.candidate(),self.table,self.q,outcome(self.q))
        x,y = self.mixed_support()
        fresh = self.net.empty(3)
        fresh.memory.fast.requires_grad_()
        fresh.memory.slow.requires_grad_()
        # Capture the real pre-retrieval tensors, including the writer update.
        with patch.object(self.bank,"retrieve",wraps=self.bank.retrieve) as retrieve:
            after,_ = self.net.observe(fresh,x,y,self.table)
        before = retrieve.call_args.args[1]
        expected = torch.ones_like(before.memory.fast)
        for old, new in ((before.memory.fast, after.memory.fast),
                         (before.memory.slow, after.memory.slow),
                         (before.relation, after.relation)):
            self.assertTrue(new.requires_grad)
            grad, = torch.autograd.grad(new.sum(),old,retain_graph=True)
            self.assertTrue(torch.equal(grad,expected))
        # The actual read still exposes the original retrieved-row gradient.
        grad, = torch.autograd.grad(self.net.matrix(after).sum(),before.memory.fast)
        self.assertTrue((grad>0).all())
        self.assertTrue((grad[0]<1).all())

    def test_duplicate_evidence_does_not_unlock_recall(self):
        self.net.promote(self.candidate(),self.table,self.q,outcome(self.q))
        repeated = self.support[:,1:2].expand_as(self.support)
        x = torch.cat([self.support,repeated])
        state,_ = self.net.observe(self.net.empty(2),x,outcome(x),self.table)
        self.assertEqual(state.retrieval.memories.tolist(),[True,False])
        self.assertFalse(state.retrieval.skills.any())
        more = self.support.expand(2,-1,-1)
        state,_ = self.net.observe(state,more,outcome(more),self.table)
        self.assertEqual(state.retrieval.memories.tolist(),[True,True])

    def test_confident_wrong_slow_weights_are_held(self):
        state = self.candidate()
        wrong = replace(state,memory=replace(state.memory,slow=-state.memory.slow))
        report = self.net.promote(wrong,self.table,self.q,outcome(self.q))
        self.assertEqual(report["memory_held"],1)
        self.assertEqual(len(self.bank.library),0)

    def test_good_response_survives_a_bad_parent_and_is_deduplicated(self):
        state = self.candidate()
        bad = state.memory.slow.clone()
        bad[:,4,0] = 1.
        broken = replace(state,memory=replace(state.memory,slow=bad))
        result = self.net.promote(broken,self.table,self.q,outcome(self.q))
        self.assertEqual((result["memory_held"],result["partial"],result["skill_new"]),(1,1,1))
        self.assertEqual(len(self.bank.library),1)
        # Same function, different coefficient scale.
        self.net.promote(replace(broken,memory=replace(broken.memory,slow=bad*1.1)),
                         self.table,self.q,outcome(self.q))
        self.assertEqual(len(self.bank.library),1)

    def test_contradiction_revokes_recall_without_reverting_live_learning(self):
        self.net.promote(self.candidate(),self.table,self.q,outcome(self.q))
        x,y = self.mixed_support()
        state,_ = self.net.observe(self.net.empty(3),x,y,self.table)
        self.assertTrue(state.retrieval.skills[1,4])
        feedback = self.exam[:,:1].expand(3,-1,-1)
        correction = outcome(feedback,4)
        correction[:,:,4].neg_()
        live,_ = self.net.observe(state,feedback,correction,self.table)
        self.assertFalse(live.retrieval.skills[1,4])
        self.assertEqual(float(live.retrieval.strength[1,4]),0.)
        self.assertEqual(live.memory.count[1].item(),9)
        self.assertEqual(len(self.bank.library),2)

    def test_group_discovers_combination_and_gate_learns(self):
        x = 2*((torch.arange(64)[:,None]>>torch.arange(6))&1).float()-1
        x = x[torch.randperm(64,generator=torch.Generator().manual_seed(133))][None]
        y = x.clone()
        y[...,4] *= torch.where((x[...,0]>0)&(x[...,1]<0),-1.,1.)
        w,single,residual = cooperation(features(x[:,:48]),effect(x,y)[:,:48])
        self.assertGreater(single[0,4],residual[0,4]+.1)
        pred = (w @ features(x[:,48:]).mT).mT
        self.assertTrue(torch.equal(pred.sign(),effect(x,y)[:,48:]))
        self.net.circuits.requires_grad_(True)
        state,_ = self.net.observe(self.net.empty(1),x[:,:24],y[:,:24],self.table)
        state.memory.slow.sum().backward()
        self.assertTrue(self.net.circuits.group.weight.grad.count_nonzero())

    def test_recall_target_trains_gate_without_optimizing_stored_weights(self):
        self.net.promote(self.candidate(),self.table,self.q,outcome(self.q))
        self.net.circuits.requires_grad_(True)
        x,y = self.mixed_support()
        state,_ = self.net.observe(self.net.empty(3),x,y,self.table)
        target = effect(x,y)
        loss = self.net.recall_loss(state,-target,target,target)
        loss.backward()
        self.assertLess(self.net.circuits.recall.bias.grad.item(),0)
        self.assertFalse(state.retrieval.weights.requires_grad)

    def test_new_skill_must_disambiguate_competing_signals(self):
        self.net.promote(self.candidate(),self.table,self.q,outcome(self.q))
        # This support is consistent with both sensor 0 and its product
        # with sensor 5 (constant here). No actual exam labels are available.
        ambiguous = self.x
        state,_ = self.net.observe(self.net.empty(1),ambiguous,outcome(ambiguous,4),self.table)
        self.assertFalse(state.retrieval.skills.any())

    def test_nearby_memories_cooperate_but_different_outputs_require_more_evidence(self):
        # Study support never has six positive bits. The nearby revision
        # changes one unseen case, so it is not functionally redundant.
        table = self.table
        self.net.sensory_mix.fill_(-40.)
        w = self.candidate().memory.slow.clone()
        w[:,3,1:7] = 1.
        for bias in (-6.5,-5.5):
            w[:,3,0] = bias
            self.bank.library.store("memory",str(bias),w.flatten(),w)
        x = self.support
        def observe():
            state,_ = self.net.observe(self.net.empty(1),x,outcome(x),table)
            return state
        self.bank.consensus = False
        self.assertFalse(observe().retrieval.memories.item())
        self.bank.consensus = True
        consensus = observe()
        self.assertTrue(consensus.retrieval.memories.item())
        self.assertEqual(float(consensus.retrieval.weights[0,3,0]),-6.)
        # A different outcome fits the same observations. Agreement on
        # the other outputs cannot override this conflict.
        w[:,3,1:7] = -1.
        self.bank.library.store("memory","opposite",w.flatten(),w)
        unresolved = observe()
        self.assertFalse(unresolved.retrieval.memories.item())
        self.assertTrue((unresolved.retrieval.strength==0).all())
        disputed = torch.ones(1,1,6)
        scores = self.net.disagreement(unresolved,disputed,table)
        self.assertGreater(scores.item(),0.)

    def test_training_sidecar_is_bound_to_the_post_sleep_learner(self):
        self.net.promote(self.candidate(),self.table,self.q,outcome(self.q))
        with TemporaryDirectory() as directory:
            path = Path(directory)/"skills.safetensors"
            self.net.sensory_mix.add_(.003)
            updated = self.net.save_library(self.table,path)
            self.assertNotEqual(updated,self.bank.space)
            net,table = learner()
            with self.assertRaisesRegex(ValueError,"Incompatible"):
                net.bind_library(table,path=path)
            net.load_state_dict(self.net.state_dict())
            loaded = net.bind_library(table,path=path)
            self.assertEqual(updated,loaded.space)
            self.assertEqual(len(loaded.library),2)
            with self.assertRaises(FileExistsError):
                net.save_library(table,path)
            state,_ = net.observe(net.empty(1),self.support,outcome(self.support),table)
            self.assertTrue(state.retrieval.memories.item())

    def test_recall_alone_cannot_certify_portable_skill(self):
        observed = outcome(self.q)
        observed[:,:4,2].neg_()  # Only the independent transfer checks fail.
        report = self.net.promote(self.candidate(),self.table,self.q,observed)
        self.assertEqual((report["memory"],report["skill_held"]),(1,1))
        self.assertFalse(self.bank.library.entries("skill"))

    def test_overlapping_support_and_probes_fail_before_any_write(self):
        state = self.candidate()
        repeated = self.x.clone()
        repeated[:,1] = repeated[:,0]
        duplicate,_ = self.net.observe(self.net.empty(1),repeated,outcome(repeated),self.table)
        for stream, q in ((state,self.x), (state,self.q[:,:4].repeat(1,2,1)), (duplicate,self.q)):
            with self.assertRaisesRegex(ValueError,"Repeated|overlapping"):
                self.net.promote(stream,self.table,q,outcome(q))
            self.assertEqual(len(self.bank.library),0)
