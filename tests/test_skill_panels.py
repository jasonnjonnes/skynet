from dataclasses import replace
from itertools import combinations
import json
import unittest

import torch

from serna.circuit_panels import pack
from serna.skill_panels import BUTTONS, FAMILIES, LENGTHS, _laws, controls, panels, score, stats


class SkillPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.seed, cls.worlds = 92130, 3
        cls.panels = panels(cls.seed, cls.worlds, "cpu")

    def test_disjoint_pools_shuffled_rows_and_exact_transition_semantics(self):
        laws = _laws(self.seed, self.worlds)
        pools = []
        repeated = panels(self.seed, self.worlds, "cpu")
        for name, ep in self.panels.items():
            key = (ep.world * len(FAMILIES) + ep.family) * BUTTONS + ep.button
            index = key.argsort()
            self.assertEqual(torch.equal(key, torch.arange(72)), name == "train")
            self.assertTrue(torch.equal(ep.q, repeated[name].q))
            self.assertTrue(torch.equal(ep.y, repeated[name].y))
            for x,y,n in ((ep.x,ep.y,LENGTHS[name][0]), (ep.q,ep.truth,LENGTHS[name][1])):
                self.assertEqual(x.shape, (72,n,12))
                self.assertEqual(x.dtype, torch.float32)
                self.assertTrue(((x.abs() == 1) & (y.abs() == 1)).all())
                codes = pack(x[index])
                pools.append(set(codes.flatten().tolist()))
                for group in codes.reshape(-1, BUTTONS*n):
                    self.assertEqual(len(set(group.tolist())), len(group))
                actual = pack(y[index])
                for i, law in enumerate(laws[name]):
                    expected = []
                    for start in codes[i].tolist():
                        dest = start
                        for out,mask,a,b in law:
                            if start & mask in (a,b):
                                dest ^= out
                        expected.append(dest)
                    self.assertEqual(expected, actual[i].tolist())
        self.assertTrue(all(not (a & b) for a,b in combinations(pools, 2)))

    def test_sources_holdouts_and_feature_polarities(self):
        seed, worlds = 77517, 9
        laws = _laws(seed, worlds)
        self.assertEqual(laws["train"], laws["repeat"])
        count = worlds * BUTTONS * 3
        self.assertEqual(len(set(laws["train"]+laws["remix"]+laws["novel"])), 3*count)
        study = {r[1:] for law in laws["train"] for r in law}
        remix = {r[1:] for law in laws["remix"] for r in law}
        unseen = {r[1:] for law in laws["novel"] for r in law}
        self.assertFalse(unseen & (study | remix))
        for name in ("train", "remix", "novel"):
            for i, law in enumerate(laws[name]):
                self.assertEqual(len({r[0] for r in law}), 3)
                self.assertEqual(len({r[1] for r in law}), 3)
                for out,mask,a,b in law:
                    self.assertEqual(out & mask, 0)
                    kind = FAMILIES[i//BUTTONS % 3]
                    self.assertEqual(mask.bit_count(), 1 if kind == "switch" else 2)
                    self.assertEqual(a ^ b, mask if kind == "parity" else 0)
                if name == "remix":
                    source = laws["train"][i]
                    dest = {r[0] for r in law}
                    known = {r[1:] for r in law} & study
                    self.assertEqual(len(known), 2)
                    self.assertFalse(dest & {r[0] for r in source})
                    choices = laws["train"][i//8*8:i//8*8+8]
                    self.assertTrue(any(
                        not dest & {r[0] for r in donor}
                        and any({a[1:], b[1:]} == known for a in source for b in donor)
                        for donor in choices if donor != source))
        # Every polarity is represented in these study worlds.
        self.assertEqual(len(study), 6*2 + 33*2 + 33*4)
        report = stats(seed, worlds)
        self.assertEqual(report["remix"]["study_conditions"], 2*count)
        self.assertEqual(report["novel"]["study_conditions"], 0)
        self.assertEqual(report["repeat"]["study_laws"], count)
        json.dumps(report, allow_nan=False)

    def test_tables_use_prefix_only(self):
        ep = self.panels["novel"]
        first = controls(ep)
        self.assertEqual(set(first), {"lookup", "nearest", "local"})
        self.assertTrue(torch.equal(first["lookup"], ep.q))
        revised = replace(ep, y=torch.cat((ep.y[:, :8], -ep.y[:, 8:]), 1),
                          truth=-ep.truth, family=ep.family.flip(0))
        for name, value in controls(revised, 8).items():
            self.assertTrue(torch.equal(value, first[name]))
        with self.assertRaises(ValueError):
            controls(ep, 17)

    def test_scoring_uses_world_as_independent_unit(self):
        ep = self.panels["repeat"]
        partial = ep.truth.clone()
        partial[ep.world == 1, :, 0] *= -1
        result = score(ep, {"reference":partial,"winner":ep.truth}, baseline="reference")
        self.assertEqual(result["reference"]["per_world"], [1.,0.,1.])
        self.assertEqual(result["winner"]["interval"], [0., 1.])
        self.assertEqual(result["winner"]["delta"], 1/3)
        self.assertEqual(result["winner"]["accuracy"], 1.)
        self.assertEqual(result["reference"]["families"], dict.fromkeys(FAMILIES, 2/3))
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            score(ep, {"empty":ep.truth*0})
        with self.assertRaises(ValueError):
            score(ep, {"empty":ep.truth.long()})
        with self.assertRaises(ValueError):
            score(ep, {"empty":ep.truth[:, :8]})


if __name__ == "__main__":
    unittest.main()
