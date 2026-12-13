import unittest

import torch
from torch.nn import functional as F

from serna.latent_world import World, SIZE, ACTIONS
from serna.world_exam import hit, evaluate, prepare_probes, retention, correction
from serna.world_experience import Experience, EDGES
from serna.world_followup import replay
from serna.world_revisit import repeat_loss
from serna.world_memory import PlasticWriter
from serna.world_walk import play, score, BUDGETS


def sample(seed):
    gen = torch.Generator().manual_seed(seed)
    a = F.normalize(torch.randn(2,ACTIONS,32,generator=gen),dim=-1)
    s = F.normalize(torch.randn(2,SIZE,32,generator=gen),dim=-1)
    order = torch.stack([torch.randperm(EDGES,generator=gen) for _ in range(2)])
    table = torch.tensor([World("mirror",seed).signature(),World("grid",seed+10).signature()])
    return Experience(s,a,order,table.gather(1,order))


class WorldPipelineTests(unittest.TestCase):
    def test_exact_ties_score_uniformly(self):
        p = torch.tensor([[[0.,0.,0.],[.3,.3,.2],[1.,0.,0.]]])
        torch.testing.assert_close(hit(p,torch.tensor([[1,0,2]])),torch.tensor([[1/3,.5,0.]]))

    @torch.inference_mode()
    def test_unseen_events_cannot_influence_an_earlier_write(self):
        ex = sample(5)
        probes,oracle = prepare_probes(ex)
        scores,mem = evaluate("ridge",ex,probes)
        # Keep grading questions identical. Change only future observations.
        altered = ex.observed.clone()
        altered[:,12:] = (altered[:,12:]+1)%SIZE
        changed = Experience(ex.states,ex.actions,ex.order,altered)
        other,new = evaluate("ridge",changed,probes)
        torch.testing.assert_close(scores[:,:5],other[:,:5])
        self.assertFalse(torch.equal(mem.weights,new.weights))
        self.assertTrue(oracle[:,-1,:,0].eq(1).all())
        self.assertTrue(oracle[:,-1,:,2].eq(1).all())
        torch.testing.assert_close(oracle[:,0,:,0],torch.full((2,4),1/SIZE))

    @torch.inference_mode()
    def test_counterfactual_and_retention_do_not_mutate_shared_snapshot(self):
        ex = sample(43)
        probes,_ = prepare_probes(ex)
        _,mem = evaluate("delta",ex,probes)
        copy = mem.weights.clone()
        ret = retention("delta",ex,sample(19),mem)
        change = correction("delta",ex,mem)
        self.assertEqual(ret.shape,(2,3,4))
        self.assertTrue((change[:,1]+change[:,3]==SIZE*ACTIONS**2).all())
        torch.testing.assert_close(mem.weights,copy)

    def test_repeated_visits_are_differentiable_only_in_sleep(self):
        model = PlasticWriter(hidden=7)
        cost = repeat_loss(model,sample(12),946)
        cost.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(sum(p.grad.norm().item() for p in model.parameters()),0)

    @torch.inference_mode()
    def test_same_walk_can_be_replayed_without_further_interaction(self):
        x = sample(63)
        worlds = [World("mirror",91),World("grid",109)]
        writer = PlasticWriter(hidden=8).eval()
        traces,actual = play(writer,worlds,x.states,x.actions,torch.tensor([0,2]),"curious")
        replayed = replay(writer,x.states,x.actions,traces)
        skipped = replay(writer,x.states,x.actions,traces,skip=True)
        for i in BUDGETS:
            torch.testing.assert_close(replayed[i].weights,actual[i].weights)
        counts = skipped[max(BUDGETS)].trace.diagonal(dim1=1,dim2=2).sum(1)
        self.assertTrue((counts<=EDGES+1e-4).all())

    @torch.inference_mode()
    def test_autonomous_walk_uses_no_hidden_table_or_resets(self):
        class Observer:
            def __init__(self,family,seed):
                self.env = World(family,seed)
                self.resets = self.steps = 0

            def reset(self,start):
                self.resets += 1
                return self.env.reset(start)

            def step(self,action):
                self.steps += 1
                return self.env.step(action)

        x = sample(6)
        specs = [("grid",9),("mirror",216)]
        live = [Observer(*s) for s in specs]
        history,memories = play("delta",live,x.states,x.actions,torch.tensor([0,3]),"curious")
        self.assertTrue(all(w.resets==1 and w.steps==max(BUDGETS) for w in live))
        for left,right in zip(history,history[1:]):
            self.assertTrue(torch.equal(left[2],right[0]))
        result = score(specs,x.states,x.actions,history,memories)
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue((result[:,:,0].diff()>=0).all())
        self.assertTrue((result[:,:,0]<=EDGES).all())
