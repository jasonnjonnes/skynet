"""Counterfactual controls, isolation and measurement of relay learning."""
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from serna.pathway_exam import _arm
from serna.relay_exam import _read, _restart, _probe
from serna.relay_followup import intervention, measure
from serna.relay_report import controls
from serna.relay_score import grade
from serna.relay_world import panel, LAYOUTS
from serna.subconscious import effect
from tests.test_base import tiny_base


class RelayWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_new_scenes_balanced_without_overlap(self):
        p = panel(13,6)
        self.assertTrue(torch.equal(panel(13,6).queries,p.queries))
        self.assertFalse(torch.equal(panel(14,6).queries,p.queries))
        for i in range(len(p.active)):
            rows = torch.cat([p.queries[i],p.target_x[i],*[p.source[k][0][i] for k in LAYOUTS]])
            self.assertEqual(len(rows.unique(dim=0)),len(rows))
            org,part,full = [p.roles[k][i].tolist() for k in LAYOUTS]
            self.assertEqual(org[2:],part[2:])
            self.assertTrue(set(org).isdisjoint(part[:2]))
            self.assertTrue(set(org).isdisjoint(full))
            for k,(x,y) in p.source.items():
                bit = p.roles[k][i,3]
                changes = effect(x[i],y[i])
                self.assertTrue((changes[:,:,bit].reshape(2,3,8).sum(-1)==0).all())
                self.assertEqual(int((changes>0).sum()),24)
                self.assertEqual(int((y[i,0]!=y[i,1]).sum()),12)

    def test_keys_are_hidden_until_the_last_eight(self):
        p = panel(31,4)
        self.assertTrue(torch.equal(p.target_y[:,0,:8],p.target_y[:,1,:8]))
        self.assertTrue(((p.target_y[:,0,8:]!=p.target_y[:,1,8:]).sum(-1)==1).all())
        self.assertTrue(((p.queries[:,:16:2]!=p.queries[:,1:16:2]).sum(-1)==1).all())
        self.assertEqual(grade(p.truth,p.truth,p.active)["primary"],1.)
        for scores in controls(p).values():
            for k in ("empty.0","empty.1","empty.2","empty.4","empty.8"):
                self.assertEqual(grade(scores[k],p.truth,p.active)["primary"],.5)

    def test_factorial_probes_change_only_the_named_sensor(self):
        p = panel(778,3)
        q,key = intervention(p,778)
        for i in range(3):
            rows = torch.cat([q[i],p.queries[i],p.target_x[i],*[a[0][i] for a in p.source.values()]])
            self.assertEqual(len(rows.unique(dim=0)),len(rows))
        ideal = measure(key,key)
        self.assertEqual(ideal["complete"],ideal["total"])
        self.assertEqual(ideal["old_flip"],0.)
        self.assertEqual(ideal["new_flip"],.5)
        old = q[torch.arange(3),:,p.roles["new_inlets"][:,0]]
        stale = measure(old[:,None].repeat(1,2,1),key)
        self.assertEqual(stale["old_flip"],.5)
        self.assertEqual(stale["new_flip"],0.)
        self.assertEqual(stale["complete"],0)

    def test_only_synapses_cross_boundary_and_core_masks_initial_prediction(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(319)
            base = tiny_base(Path("."))
            base.upgrade_writer()
            base.upgrade_plasticity()
            base.remove_plasticity_ceiling()
            base.enable_group_writer()
            net = base.net
            x = torch.randint(2,(2,24,7)).float()*2-1
            y = x.clone()
            y[:,:,0] *= -x[:,:,1]
            q = torch.randint(2,(2,32,7)).float()*2-1
        bank = net.skills
        with _arm(base,True,True),torch.no_grad(),patch.object(
                net.writer,"remember",side_effect=AssertionError("persistent change")):
            slow,_ = _read(net,base.table,x,y,q)
            self.assertTrue(slow.any())
            snapshot = slow.clone()
            clean,restored = net.empty(2),_restart(net,slow)
            self.assertTrue(torch.equal(restored.memory.fast,slow))
            self.assertTrue(torch.equal(restored.memory.slow,slow))
            for old,new in zip(clean.memory.tensors()[2:],restored.memory.tensors()[2:],strict=True):
                torch.testing.assert_close(old,new,atol=0,rtol=0)
            self.assertIsNone(restored.binding)
            self.assertEqual(restored.experience.x.numel(),0)
            self.assertEqual(restored.events,0)
            for key,value in vars(clean.native).items():
                torch.testing.assert_close(value,getattr(restored.native,key),atol=0,rtol=0)
            learned = _probe(net,base.table,slow,x,y,q)
            blank = _probe(net,base.table,torch.zeros_like(slow),x,y,q)
            self.assertTrue(torch.equal(slow,snapshot))
            self.assertTrue(torch.equal(learned["0"],blank["0"]))
            self.assertFalse(torch.equal(learned["local"],blank["local"]))
        self.assertIs(net.skills,bank)
        base._check()
