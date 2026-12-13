from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serna.custom import CustomSerena, SerenaConfig
from serna.wide_world_core import CircuitEncoder
from serna.wide_world_train import save_writer
from serna.world_development import Checks, Review, development_checks, examples, practice
from serna.world_generations import train
from serna.world_generations_exam import lock
from serna.world_generations_score import score


def core(width=48):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(9213)
        cfg = replace(SerenaConfig.tiny(), width=width)
        model = CustomSerena(cfg).attach_verifier().eval().requires_grad_(False)
    model.verifier.ready.fill_(True)
    model.enable_batched()
    return model


class Generations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_recovered_answers_get_credit_only_once(self):
        first = Checks(.5,.5,torch.ones(20,dtype=torch.bool),.2,torch.zeros(1))
        dip = replace(first,retained=torch.arange(20)>0)
        review = Review(first)
        self.assertAlmostEqual(review.update(dip,1)[0].recovery,-.05)
        self.assertAlmostEqual(review.update(first,2)[0].recovery,.05)
        self.assertEqual(review.update(first,3)[0].recovery,0.)
        self.assertEqual(review.pending[0],1)
        self.assertEqual(review.update(first,4)[0].recovery,0.)
        self.assertEqual(review.pending[0],2)

    def test_history_persists_only_within_rows_and_cannot_see_queries(self):
        model = core()
        net = model.world_learner(64,bits=7)
        table = net.encoder.base.cues
        x,y,q,_,_ = examples(90,4,7,table.device,"mixed")
        for a,b in zip(x,q):
            self.assertFalse((a[:,None]==b).all(-1).any())
        old,_ = net.observe(net.empty(4),x[:,:4],y[:,:4],table)
        snapshot = old.native.snapshot()
        a = net.predict(old,q,table)
        b = net.predict(old,q.flip(1),table)
        torch.testing.assert_close(a,b.flip(1))
        self.assertEqual(old.native.snapshot(),snapshot)
        start = net.empty(4)
        control = replace(old,native=start.native,monitor=start.monitor)
        observed,_ = net.observe(old,x[:,4:8],y[:,4:8],table)
        reset,_ = net.observe(control,x[:,4:8],y[:,4:8],table)
        self.assertFalse(torch.equal(observed.context,reset.context))
        self.assertFalse(torch.equal(net.predict(observed,q,table),net.predict(reset,q,table)))
        self.assertFalse(net.empty(4).concepts.count_nonzero())

    def test_sleep_trains_every_component_and_retains_no_core_graph(self):
        model = core()
        net = model.world_learner(64,bits=7)
        values = net.encoder.base.cues
        opt = torch.optim.AdamW(net.parameters(),lr=.001)
        first = development_checks(net,values,4)
        review = Review(first)
        for i in range(4):
            grad,record,actions,_ = practice(net,opt,values,971+i,4,delayed=review.pending)
            self.assertTrue(grad.count_nonzero())
            self.assertTrue(all(len(set(row))==4 for row in actions.tolist()))
            self.assertEqual(len(record),4)
            review.update(first,record)
        for module in (net.concepts,net.communication,net.drive,net.writer.critic):
            self.assertTrue(any(t.grad is not None and t.grad.count_nonzero()
                                for t in module.parameters()))
        self.assertTrue(all(t.grad is None for t in model.parameters()))

    def test_live_stop_never_requests_an_unused_reading(self):
        net = core().world_learner(64,bits=7).eval()
        options = examples(90,4,7,torch.device("cpu"),"stable")[0][0,:2]
        seen = []
        def read(x):
            seen.append(x)
            return -x
        scripted = [(torch.tensor([[1.,2.,0.]]),None),(torch.tensor([[-1.,0.]]),None)]
        with patch.object(net,"options",side_effect=scripted):
            state, moves, stopped = net.investigate(net.empty(1), options, read,
                                                    table=net.encoder.base.cues, budget=2)
        self.assertEqual(moves,[1])
        self.assertTrue(stopped)
        self.assertEqual(len(seen),1)
        self.assertTrue(torch.equal(seen[0],options[1]))
        self.assertEqual(state.events,1)

    def test_paired_practice_replay_and_separate_grader(self):
        model = core(96)
        original = {k:v.clone() for k,v in model.state_dict().items()}
        tok = SimpleNamespace(get_vocab_size=lambda:64)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save_writer(root,"writer-7-1000",model.native_writer)
            args = SimpleNamespace(store=root/"trial",checkpoint=root,source=root,cycles=4,
                                   seeds=[7],batch=4,language=root,worlds=1,updates=1,exam=False)
            with patch("serna.world_generations.load",return_value=(model,tok)), \
                 patch("serna.world_generations._stories",return_value=[]), \
                 patch("serna.world_generations._windows",return_value=torch.zeros(2,2)), \
                 patch("serna.world_generations.language_guard",
                       side_effect=lambda *_:(torch.ones(1,dtype=torch.bool),{})):
                train(args)
            with self.assertRaises(RuntimeError):
                score(args.store)
            for arm in ("joint","matched"):
                for i in (1,2,3,4):
                    v = json.loads((args.store/f"cycle-7-{arm}-{i}.json").read_text())
                    self.assertEqual(v["credit_used"] is not None, arm=="joint" and i==4)
            lock(args.store,72,encoder=CircuitEncoder(model.verified_learner(64)))
            result = score(args.store)
            self.assertEqual(result["worlds"],3)
            self.assertIn("matched",result["joint_minus"])
            self.assertEqual(sum(result["inquiry"]["joint"]["step_counts"]),72)
        self.assertTrue(all(torch.equal(t, original[k]) for k,t in model.state_dict().items()))
