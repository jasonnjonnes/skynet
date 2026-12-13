"""Contract and leakage checks for paired source/target environments."""
from collections import Counter
import unittest

import torch

from serna.subconscious import effect
from serna.transfer_panels import CONDITIONS, FAMILIES, _cycle, _law, panel


class TransferPanels(unittest.TestCase):
    def test_worlds_are_paired_and_every_condition_sees_same_target(self):
        n = 10
        data = panel(451, n, exam=True)
        self.assertEqual(data.conditions, tuple(c for c in CONDITIONS for _ in range(n)))
        self.assertEqual(Counter(data.families[:n]), {f: 2 for f in FAMILIES})
        self.assertEqual(data.families, data.families[:n]*5)
        for name, length in (("source_x",24),("target_x",16),("target_y",16),
                             ("queries",24),("truth",24),("active",None)):
            field = getattr(data, name)
            self.assertEqual(field.shape, (5*n,length,12) if length else (5*n,3))
            for block in field.split(n):
                self.assertTrue(torch.equal(block, field[:n]))
        self.assertTrue(torch.equal(data.truth[n:2*n], data.original_truth[n:2*n]))
        self.assertFalse((data.original_truth[3*n:4*n] == data.truth[3*n:4*n]).all((1,2)).any())
        self.assertFalse((data.original_truth[:n] == data.truth[:n]).all((1,2)).any())
        # All three assigned outputs share the target law. Other bits persist.
        active = torch.zeros(5*n,12,dtype=torch.bool).scatter_(1,data.active,True)
        self.assertTrue((active.sum(1)==3).all())
        self.assertTrue((data.truth.mT[~active] == -1.).all())
        self.assertTrue((data.target_y.mT[~active] == data.target_x.mT[~active]).all())

    def test_split_is_disjoint_even_at_smallest_width(self):
        for width in (7,12):
            pools = []
            for exam in (False,True):
                panel_rows = set()
                for seed in (190,207):
                    data = panel(seed,4,exam=exam,bits=width)
                    rows = torch.cat((data.source_x,data.target_x,data.queries),1)
                    ids = ((rows>0).long() << torch.arange(width)).sum(-1)
                    for batch in ids:
                        self.assertEqual(batch.unique().numel(),64)
                    panel_rows.update(ids.flatten().tolist())
                pools.append(panel_rows)
            self.assertTrue(pools[0].isdisjoint(pools[1]))

    def test_controls_shuffle_effects_or_replace_the_operator(self):
        data = panel(7473,10,exam=False)
        effects = effect(data.source_x,data.source_y)
        shuffled = effect(data.source_x,data.shuffled_y)
        self.assertFalse((effects==shuffled).all((1,2)).any())
        def histogram(values):
            return ((values>0).long() << torch.arange(12)).sum(-1).sort(1).values
        self.assertTrue(torch.equal(histogram(effects),histogram(shuffled)))
        remapped,identical,partial,misleading,unrelated = effects.chunk(5)
        bad = effect(data.source_x,data.unrelated_y)
        self.assertTrue(torch.equal(bad,torch.cat((unrelated,misleading,unrelated,misleading,unrelated))))
        self.assertTrue(((remapped!=partial).any(1).sum(-1)==1).all())
        self.assertTrue(((partial!=unrelated).any(1).sum(-1)==2).all())
        self.assertTrue(((identical!=misleading).any(1).sum(-1)==3).all())

    def test_operators_distinct_and_invariant_to_role_relabeling(self):
        generator = torch.Generator().manual_seed(103)
        count = len(FAMILIES)
        x = ((torch.arange(512)[:,None] >> torch.arange(9)) & 1).float()*2-1
        x = x[None].expand(count,-1,-1)
        roles = torch.arange(9)[None].expand(count,-1)
        moved = _cycle(count,9,generator)
        self.assertTrue((roles!=moved).all())
        shuffled = torch.zeros_like(x).scatter_(2,moved[:,None].expand_as(x),x)
        operations = torch.arange(count)[:,None].expand(-1,3)
        for sign in (-torch.ones(count),torch.ones(count)):
            original = _law(x,roles,operations,sign)
            new = _law(shuffled,moved,operations,sign)
            self.assertTrue(torch.equal(original,new.gather(2,moved[:,None].expand_as(x))))
            self.assertEqual(original.unique(dim=0).size(0),count)

    def test_reproducible_cpu_draw_without_global_rng_changes(self):
        before = torch.random.get_rng_state()
        first = panel(875,2,exam=True)
        second = panel(875,2,exam=True)
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        for key,field in vars(first).items():
            if isinstance(field,torch.Tensor):
                self.assertEqual(field.device.type,"cpu")
                if key!="active":
                    self.assertTrue((field.abs()==1.).all())
                self.assertTrue(torch.equal(field,getattr(second,key)))
        for kwargs in (dict(n=0,exam=False),dict(n=1,exam=1),dict(n=2,exam=True,bits=6)):
            with self.assertRaises(ValueError):
                panel(7,**kwargs)
