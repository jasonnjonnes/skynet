"""Credit isolation and restart checks on small CPU learners."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from serna.continual_sleep import generation, prepare
from serna.custom import CustomSerena, SerenaConfig
from serna.sleep_checkpoint import load_sleep, save_sleep
from serna.world_development import Review, development_checks, examples, logscore, practice
from serna.world_skills import Retrieval
from serna.world_value import ReadingValue
from serna.writer_replay import ReplayBatch


def learner():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(66073)
        core = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
        core.verifier.ready.fill_(True)
        core.enable_batched()
        net = core.world_learner(64,bits=7)
        net.bind_library(net.encoder.base.cues)
        inquiry,opt = prepare(net,ReadingValue(),deploy=True)
        return net,inquiry,opt


class SleepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_compound_practice_contains_signed_conjunctions(self):
        x,_,q,t,_,checked = examples(19035,96,7,"cpu","compound",checked=True)
        inputs = torch.cat((x,q),1)
        targets = torch.cat((checked,t),1)
        i,j = torch.triu_indices(7,7,offset=1)
        for a,b in ((1,1),(1,-1),(-1,1),(-1,-1)):
            conjunction = (inputs[:,:,i]==a) & (inputs[:,:,j]==b)
            fits = (conjunction[:,:,:,None]==(targets[:,:,None,:]>0)).all(1)
            self.assertTrue(fits.any())

    def test_write_target_ignores_recall_and_replay_uses_training_probes(self):
        net,_,opt = learner()
        table = net.encoder.base.cues
        observations, collected = [], []
        def override(model,state,cues):
            w = torch.zeros_like(state.memory.fast)
            w[:,:,0] = 12.
            m = torch.ones(len(w),dtype=torch.bool)
            hit = Retrieval(m,torch.zeros_like(w[:,:,0],dtype=torch.bool),w,
                            torch.ones_like(w[:,:,0]))
            return replace(state,retrieval=hit)
        def record(state,draft,assisted,targets):
            self.assertFalse(draft.requires_grad or assisted.requires_grad or targets.requires_grad)
            observations.append((logscore(draft,targets),logscore(assisted,targets)))
            return draft.new_zeros(())
        key = 124128
        with patch.object(net.skills,"auto_recall",side_effect=override), \
             patch.object(net,"recall_loss",side_effect=record):
            _,visits,_,_ = practice(net,opt,table,key,4,replay=torch.arange(4).expand(4,-1),
                                    promotions={},collect=collected,mode="compound")
        self.assertEqual(len(observations),7)
        self.assertEqual(len(visits),4)
        x,_,q,t,_ = examples(key,4,7,"cpu","compound")
        self.assertFalse((x[:,:,None]==q[:,None]).all(-1).any())
        for i,visit in enumerate(visits):
            self.assertTrue(torch.equal(visit[-1],observations[i+1][0]-observations[i][0]))
            self.assertFalse(torch.equal(visit[-1],observations[i+1][1]-observations[i][1]))
            self.assertTrue(torch.equal(collected[i].targets,t[:,:16]))
            self.assertFalse(collected[i].priority.requires_grad)
        active = ReplayBatch.join(collected)
        active = replace(active,priority=torch.arange(16).float())
        selective = active.select(6,111,"selective")
        uniform = active.select(6,111,"uniform")
        self.assertEqual(selective.priority[:3].tolist(),[15.,14.,13.])
        self.assertEqual(len(selective.priority.unique()),len(uniform.priority))
        self.assertFalse(torch.equal(selective.priority,uniform.priority))

    def test_delayed_feedback_uses_unassisted_performance(self):
        net,_,_ = learner()
        table = net.encoder.base.cues
        x,y,q,t,_ = examples(3251,4,7,"cpu","stable")
        first = development_checks(net,table,4,retention=(x,y,q,t))
        self.assertTrue(torch.equal(first.retained,first.unassisted))
        self.assertEqual(first.retained.shape,first.injected.shape)
        with self.assertRaisesRegex(ValueError,"disjoint"):
            development_checks(net,table,4,retention=(x,y,x,-x*y))
        review = Review(first)
        improved = replace(first,efficiency=1.,transfer=1.,retained=torch.ones_like(first.retained))
        for i in range(3):
            _,overall = review.update(improved,i)
        self.assertGreater(overall.credit,0.)
        self.assertEqual(review.pending,(0,0.))

    def test_selective_replay_rewards_confident_errors_and_successful_combinations(self):
        net,_,_ = learner()
        memory = net.empty(4).memory
        zero = torch.zeros(4)
        cue = torch.zeros_like(memory.fast[:,0])
        seen = torch.ones_like(memory.fast[...,0])
        batch = ReplayBatch.capture((memory,cue,seen),cue[:,None],seen[:,None],
                zero,zero,zero,confidence=torch.tensor([.1,.9,.9,.9])[:,None,None],
                correct=torch.tensor([0.,0.,1.,1.])[:,None,None],gained=zero,
                disagreement=zero,novelty=zero,grouped=torch.tensor([0.,0.,0.,.2]))
        self.assertGreater(batch.priority[1],batch.priority[0])
        self.assertGreater(batch.priority[3],batch.priority[2])

    def test_cold_retention_replays_without_any_previous_recall(self):
        net,_,_ = learner()
        table = net.encoder.base.cues
        bank = net.skills
        x,_,q,_,_ = examples(219,4,7,"cpu","stable")
        w = torch.zeros_like(net.empty(1).memory.fast)
        w[:,:,0] = 6.
        bank.library.store("memory","fixture",w.flatten(),w)
        def retrieve(model,state,cues):
            b = len(state.context)
            full = torch.ones(b,dtype=torch.bool)
            strength = torch.ones(b,net.bits)
            hit = Retrieval(full,torch.zeros_like(strength,dtype=torch.bool),w.expand(b,-1,-1),strength)
            return replace(state,retrieval=hit)
        with patch.object(bank,"auto_recall",side_effect=retrieve):
            first = development_checks(net,table,4,retention=(x,-x,q,torch.ones_like(q)))
            after = development_checks(net,table,4,first)
        self.assertTrue(after.retained.all())
        self.assertFalse(after.unassisted.all())
        self.assertTrue(torch.equal(after.unassisted,first.unassisted))
        self.assertIs(net.skills,bank)

    def test_continuation_matches_uninterrupted_fourth_generation(self):
        net,inquiry,opt = learner()
        table = net.encoder.base.cues
        review = Review(development_checks(net,table,4))
        def run(model,policy,optimizer,tracker,cycle):
            return generation(model,optimizer,policy,tracker,model.encoder.base,seed=7,cycle=cycle,
                              generation_seed=4100+cycle,updates=1,batch=4)
        for cycle in range(1,4):
            _,records,_,stats = run(net,inquiry,opt,review,cycle)
            self.assertIsNone(stats["credit_used"])
            self.assertEqual(stats["replay"]["selected"],0 if cycle==1 else 4)
            review.update(development_checks(net,table,4,review.initial),records)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"sleep.safetensors"
            bank = Path(directory)/"library.safetensors"
            space = net.save_library(table,bank)
            save_sleep(path,review,inquiry,opt,space=space,cycle=3)
            fresh,policy,other = learner()
            fresh.load_state_dict(net.state_dict())
            fresh.bind_library(table,path=bank)
            with self.assertRaisesRegex(ValueError,"Incompatible"):
                load_sleep(path,policy,other,space="different")
            restored,cycle = load_sleep(path,policy,other,space=space)
        self.assertEqual(cycle,3)
        self.assertEqual(len(policy.replay),3)
        self.assertEqual(len(policy.history),3)
        self.assertEqual(review.pending[1],restored.pending[1])
        a,_,moves,stats = run(net,inquiry,opt,review,4)
        b,_,resumed,reloaded = run(fresh,policy,other,restored,4)
        self.assertIsNotNone(stats["credit_used"])
        self.assertEqual(stats,reloaded)
        self.assertTrue(torch.equal(moves,resumed))
        self.assertTrue(torch.equal(a.after,b.after))
        torch.testing.assert_close(net.state_dict(),fresh.state_dict(),atol=0,rtol=0)
