"""A cue can reinstate local weights without replay, query feedback or a reset."""
from dataclasses import replace
from pathlib import Path
import unittest

import torch

from serna.continuous_worlds import curriculum
from serna.cue_pilot import MODES, reminders
from serna.cue_report import collate
from serna.learner_generations import branch, Config
from serna.sensory_links import SensoryLinks
from tests.test_base import tiny_base


class AssociativeRecallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_repeated_exposure_and_conflicting_associations(self):
        weights = torch.randn(2,7,29)
        x = torch.ones(2,1,7)
        count = torch.ones(2,1,1)
        links = SensoryLinks.empty(weights,256)
        self.assertEqual(float(links.evoke(x).strength.sum()),0.)
        first = links.bind(x,count,weights)
        again = first.bind(x,count,weights)
        self.assertTrue((again.evoke(x).strength>first.evoke(x).strength).all())
        torch.testing.assert_close(again.evoke(x).weights,.75*weights)
        other = first.bind(x,count,-weights)
        # The same cue can be familiar while its associated content changes.
        torch.testing.assert_close(other.evoke(x).weights,-.25*weights)
        torch.testing.assert_close(other.evoke(x).strength,again.evoke(x).strength)
        self.assertEqual(float(again.evoke(x*0).strength.sum()),0.)

    def test_no_cross_lane_binding_or_unrelated_history(self):
        rng = torch.Generator().manual_seed(71)
        x = torch.randint(2,(3,8,7),generator=rng).float()*2-1
        w = torch.randn(3,7,29,generator=rng)
        links = SensoryLinks.empty(w,256)
        counts = torch.tensor([1,5,8]).view(3,1,1)
        learned = links.bind(x,counts,w)
        for j,n in enumerate((1,5,8)):
            lane = torch.tensor([j])
            short = links.fork(lane).bind(x[lane,-n:],counts[lane],w[lane])
            torch.testing.assert_close(short.links,learned.links[lane])
        self.assertFalse(links.links.any())

    def test_sensory_read_is_temporary_and_history_independent(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(233)
            base = tiny_base(Path("."))
            base.upgrade_writer()
            base.upgrade_plasticity()
            branch(base,32,Config(),0)
        net = base.net
        state = net.empty(2,infer_context=True,associate=True)
        x = torch.randint(2,(2,12,7)).float()*2-1
        state,_ = net.observe(state,x,-x,base.table)
        old = net.matrix(state).clone()
        stripped = replace(state,experience=None,working=replace(state.working,cues=None))
        cue = x[:,:1]
        a,strength = net.observe(stripped,cue,None,base.table)
        b,_ = net.observe(state,cue,None,base.table)
        torch.testing.assert_close(net.matrix(a),net.matrix(b))
        self.assertGreater(float(strength.sum()),0.)
        self.assertIs(state.memory,b.memory)
        self.assertEqual(state.events,b.events)
        self.assertTrue(torch.equal(net.matrix(state),old))
        self.assertIsNone(state.working.recalled)
        net.predict(b,x,base.table)
        net.predict(b,-x,base.table)
        torch.testing.assert_close(net.matrix(a),net.matrix(b))
        next_state,_ = net.observe(b,x[:,:2],x[:,:2],base.table)
        self.assertIsNone(next_state.working.recalled)

    def test_reminders_and_blind_grading(self):
        data = curriculum(0,lanes=6)
        cues = reminders(data,0)
        self.assertTrue(((cues["partial"]==0).sum(-1)==2).all())
        self.assertTrue(torch.equal(cues["wrong"],cues["partial"].roll(3,0)))
        altered = [replace(w,y=-w.y,truth=-w.truth,active=w.active.flip(-1),q=-w.q) for w in data]
        torch.testing.assert_close(cues,reminders(altered,0))
        truth = torch.stack([w.truth for w in data[:2]])[None]
        active = torch.stack([w.active for w in data[:2]])[None]
        pred = truth[:,:,None].repeat(1,1,len(MODES),1,1,1)
        pred[:,:,0].neg_()
        report = collate(pred,truth,truth,active,torch.ones(pred.shape[:4]))
        self.assertEqual(report["partial"]["paired"],[1.])
        self.assertEqual(report["partial"]["changed"],1.)
        self.assertEqual(report["none"]["agreement"],0.)
