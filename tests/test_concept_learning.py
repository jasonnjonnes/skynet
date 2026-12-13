"""CPU checks of native forecast consolidation and advisory credit."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from serna.concept_learning import PredictionEdit
from serna.core_transfer import evaluate, study
from serna.custom import CustomSerena, SerenaConfig
from serna.subconscious import effect
from serna.world_skills import Experience
from serna.world_value_train import alternatives


class ConceptLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(13047)
            self.core = CustomSerena(replace(SerenaConfig.tiny(), width=96))
            self.core.attach_verifier().eval().requires_grad_(False)
            self.core.verifier.ready.fill_(True)
            self.core.enable_batched()
            self.net = self.core.world_learner(64).eval().requires_grad_(False)
        self.table = self.net.encoder.base.cues
        self.bank = self.net.bind_library(self.table)
        self.coach = self.net.enable_core_learning()
        self.data = study(seed=816, cycle=1, batch=2)

    def test_only_commit_changes_native_projection_and_protects_other_axes(self):
        coach = self.coach
        self.assertIs(self.net.enable_core_learning(),coach)
        before = coach.weights()
        original = deepcopy(self.core.state_dict())
        with patch.object(coach,"reinforce",wraps=coach.reinforce) as reinforce:
            result = coach.practice(self.net,self.table,*self.data,guided=True)
        change = coach.weights()-before
        self.assertGreater(result["weights"],0)
        self.assertEqual(result["weights"],int(change.count_nonzero()))
        self.assertGreater(result["live_max"],0)
        self.assertGreater(result["sleep_max"],0)
        self.assertLessEqual(result["live_max"],.000251)
        self.assertLessEqual(result["sleep_max"],.002001)
        self.assertTrue(torch.equal(self.core.predictor[-1].weight,coach.weights()))
        changed = {k for k,t in self.core.state_dict().items() if not torch.equal(t,original[k])}
        self.assertEqual(changed,{"predictor.2.weight"})
        self.assertEqual(len(coach.replay),1)
        axes = coach.axes
        torch.testing.assert_close(axes.T@axes,torch.eye(12))
        torch.testing.assert_close(change,axes@(axes.T@change),atol=1.e-6,rtol=1.e-5)
        reinforce.assert_called_once()
        _,credit = reinforce.call_args.args
        self.assertEqual(result["positive"],int((credit>0).sum()))
        self.assertEqual(result["negative"],int((credit<0).sum()))
        self.assertTrue(torch.equal(coach.stability.any(1),credit.mean(0)>0))
        # Repeating an experience must fail before any new forecast write.
        saved = coach.weights()
        with self.assertRaisesRegex(ValueError,"Repeated"):
            coach.practice(self.net,self.table,*self.data)
        self.assertTrue(torch.equal(saved,coach.weights()))
        next_lesson = study(seed=816,cycle=2,batch=2)
        following = coach.practice(self.net,self.table,*next_lesson,guided=True)
        self.assertEqual(following["replay_batches"],1)

    def test_observation_speculation_and_exams_never_commit(self):
        before = self.coach.weights()
        policy = deepcopy(self.coach.policy.state_dict())
        x,y,q,t = self.data
        state,_ = self.net.observe(self.net.empty(2),x[:,:4],y[:,:4],self.table)
        alternatives(self.net,self.table,state,x[:,4:7],y[:,4:7],q,effect(q,t))
        self.assertEqual(state.experience.x.shape[1],4)
        evaluate(self.net,self.table,seed=816,n=1)
        self.assertTrue(torch.equal(before,self.coach.weights()))
        self.assertFalse(self.coach.replay)
        self.assertEqual(len(self.bank.library),0)
        self.assertFalse(self.coach.stability.any())
        for k,v in self.coach.policy.state_dict().items():
            self.assertTrue(torch.equal(v,policy[k]))

    def test_empty_stream_reads_core_without_library_policy_or_local_draft(self):
        coach = self.coach
        q = self.data[2]
        initial = self.net.predict(self.net.empty(2),q,self.table)
        coach.practice(self.net,self.table,*self.data,guided=True)
        self.net.skills = None
        fresh = self.net.empty(2)
        predicted = self.net.predict(fresh,q,self.table)
        self.assertFalse(torch.equal(initial,predicted))
        self.assertEqual(fresh.experience.x.size(1),0)
        coach.replay.clear()
        coach.stability.fill_(1.)
        with torch.no_grad():
            for p in coach.policy.parameters():
                p.zero_()
        # Without observed evidence even hostile local and contextual
        # projections cannot affect the zero-observation prior.
        fresh.memory.fast.fill_(5.)
        fresh.memory.slow.fill_(-10.)
        fresh.relation.fill_(2.)
        fresh.context.fill_(1.)
        self.assertTrue(torch.equal(self.net.predict(fresh,q,self.table),predicted))
        self.assertFalse(torch.equal(self.net.predict(fresh,q,self.table,core=False),predicted))
        self.assertTrue(torch.equal(self.net.predict(self.net.empty(2),q,self.table),predicted))

    def test_contradiction_reduces_only_the_disputed_output(self):
        x,_,q,_ = self.data
        visible = x[:,:4]
        label = torch.where(self.coach.raw(visible)>0,-visible,visible)
        disputed = label.clone()
        disputed[:,:,4].neg_()
        ref = replace(self.net.empty(2),experience=Experience(visible,label))
        alt = replace(ref,experience=Experience(visible,disputed))
        previous = self.net.predict(ref,q,self.table)
        current = self.net.predict(alt,q,self.table)
        self.assertLess(float(current[:,:,4].norm()),float(previous[:,:,4].norm()))
        keep = torch.arange(12)!=4
        self.assertTrue(torch.equal(previous[:,:,keep],current[:,:,keep]))

    def test_stability_reduces_writes_in_a_protected_direction(self):
        coach = self.coach
        record = coach.lesson(self.net,self.table,*self.data)
        before = coach.weights()
        _,raw = coach._step([record],.12,True)
        PredictionEdit(before,coach.weights()).undo(self.core)
        coach.stability[3].fill_(8.)
        _,protected = coach._step([record],.12,True)
        self.assertGreater(float(raw[3].norm()),0.)
        self.assertLess(float(protected[3].norm()),float(raw[3].norm()))
        keep = torch.arange(12)!=3
        torch.testing.assert_close(raw[keep],protected[keep])

    def test_credit_sign_controls_the_policy_and_no_credit_is_neutral(self):
        coach = self.coach
        features = torch.ones(2,12,10)
        original = deepcopy(coach.policy.state_dict())
        start = coach.policy(features).detach()
        for sign in (1.,-1.,0.):
            coach.policy.load_state_dict(original)
            coach.reinforce(features,torch.full((2,12),sign))
            delta = coach.policy(features).detach()-start
            self.assertTrue((delta.sign()==sign).all())

    def test_final_checks_only_change_feedback_not_the_proposal(self):
        x,y,q,truth = self.data
        changed = truth.clone()
        changed[:,q.size(1)//2:].neg_()
        original = self.coach.lesson(self.net,self.table,x,y,q,truth)
        modified = self.coach.lesson(self.net,self.table,x,y,q,changed)
        self.assertTrue(torch.equal(original["signs"],modified["signs"]))
        self.assertTrue(torch.equal(original["signals"],modified["signals"]))
        self.assertTrue(torch.equal(original["correct"],-modified["correct"]))
        overlap = q.clone()
        overlap[:,0] = x[:,0]
        with self.assertRaisesRegex(ValueError,"disjoint"):
            self.coach.lesson(self.net,self.table,x,y,overlap,truth)

    def test_prediction_edit_round_trip_stale_parent_and_interruption(self):
        before = self.coach.weights()
        after = before.clone()
        after[0,1] += .001
        edit = PredictionEdit(before,after)
        self.assertEqual(edit.size,1)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"edit.safetensors"
            edit.save(path)
            with self.assertRaises(FileExistsError):
                edit.save(path)
            loaded = PredictionEdit.load(path)
            bad = Path(directory)/"bad.safetensors"
            save_file({"before":before},bad)
            with self.assertRaises(ValueError):
                PredictionEdit.load(bad)
        with self.assertRaisesRegex(RuntimeError,"interruption"):
            with loaded.preview(self.core):
                self.assertTrue(torch.equal(self.coach.weights(),after))
                with self.assertRaisesRegex(ValueError,"parent"):
                    loaded.apply(self.core)
                raise RuntimeError("interruption")
        self.assertTrue(torch.equal(self.coach.weights(),before))
        with self.assertRaisesRegex(ValueError,"parent"):
            loaded.undo(self.core)
        with self.assertRaises(ValueError):
            PredictionEdit(before,torch.full_like(before,float("nan")))
        self.assertTrue(torch.equal(self.coach.weights(),before))
