import unittest

import torch

from serna.circuit_panels import pack
from serna.learner_worlds import NOVEL, PRACTICE, _law, panel
from serna.subconscious import effect


class LearnerWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_input_partition_and_answer_contract(self):
        partition = torch.randperm(4096,generator=torch.Generator().manual_seed(325979))
        for exam,allowed in enumerate(partition.chunk(2)):
            p = panel(728,4,exam=bool(exam))
            kinds = NOVEL + PRACTICE if exam else PRACTICE
            self.assertEqual(p.families,tuple(k for k in kinds for _ in range(4)))
            count = len(kinds)*4
            self.assertEqual(p.active.shape,(count,3))
            self.assertEqual(p.active.dtype,torch.long)
            for t,n in ((p.x,16),(p.y,16),(p.q,32),(p.truth,32)):
                self.assertEqual(t.shape,(count,n,12))
                self.assertEqual(t.device.type,"cpu")
                self.assertEqual(t.dtype,torch.float32)
                self.assertTrue((t.abs()==1).all())
            inputs = pack(torch.cat((p.x,p.q),1))
            self.assertTrue(torch.isin(inputs,allowed).all())
            self.assertTrue(all(len(row.unique())==48 for row in inputs))
            for i,active in enumerate(p.active):
                self.assertEqual(len(active.unique()),3)
                other = ~torch.isin(torch.arange(12),active)
                self.assertTrue((effect(p.x[i],p.y[i])[:,other]==-1).all())
                self.assertTrue((p.truth[i,:,other]==-1).all())
                bits = (p.truth[i,:,active]>0).long()
                counts = torch.bincount(bits@torch.tensor([1,2,4]),minlength=8)
                self.assertTrue((counts==4).all())

    def test_deterministic_local_randomness_and_fresh_wirings(self):
        before = torch.get_rng_state()
        p = panel(9177,3,exam=True)
        same = panel(9177,3,exam=True)
        other = panel(9178,3,exam=True)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        for attr in ("x","y","q","truth","active"):
            a = getattr(p,attr)
            self.assertTrue(torch.equal(a,getattr(same,attr)))
            self.assertFalse(torch.equal(a,getattr(other,attr)))

    def test_novel_laws_rely_on_every_input_and_are_balanced(self):
        self.assertFalse(set(NOVEL) & set(PRACTICE))
        values = torch.tensor([-1.,1.])
        rows = torch.cartesian_prod(values,values,values)
        for family in NOVEL+PRACTICE:
            changes = _law(family,*rows.T)
            self.assertEqual(int(changes.sum()),0)
            if family in NOVEL:
                for i in range(3):
                    toggled = rows.clone()
                    toggled[:,i] *= -1
                    self.assertTrue((changes!=_law(family,*toggled.T)).any())

    def test_reject_invalid_requests(self):
        for args in ((1,0,False),(1,True,True),(1,2,1),(None,2,True)):
            with self.assertRaises(ValueError):
                panel(args[0],args[1],exam=args[2])
