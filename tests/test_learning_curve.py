from collections import Counter
import unittest

import torch

from serna.learning_curve import BUDGETS, curve, design, hits, recalibrated


def relation(rows):
    for line in rows:
        if " is " in line:
            return line.split()[3]
    raise ValueError("Missing link")


def verbs(stream):
    return [next(line.split()[1] for line in triple if not line.startswith("A ")) for triple in stream]


class LearningCurveTests(unittest.TestCase):
    def test_disjoint_rules_balanced_evaluation_and_nested_examples(self):
        data = design()
        practiced = {relation(r["clean"][0]) for b in data["practice"] for r in b}
        self.assertEqual(len(practiced), 128)
        seen = set()
        for i, r in enumerate(data["study"]):
            target = relation(r["clean"][0])
            self.assertNotIn(target, practiced | seen)
            seen.add(target)
            self.assertEqual(relation(data["repeat"][i][0]), target)
            self.assertEqual(len(r["clean"]), BUDGETS[-1])
            self.assertEqual(verbs(r["clean"]), verbs(r["noisy"]))
            self.assertEqual(sorted(Counter(verbs(r["clean"])).values()), [2]*4)
            self.assertEqual(sum(a != b for a, b in zip(r["clean"], r["noisy"])), 2)
            a, b = data["facts"][2*i:2*i+2]
            self.assertEqual(relation(a), target)
            self.assertCountEqual(" ".join(a).split(), " ".join(b).split())
            self.assertEqual(data["questions"][2*i], data["questions"][2*i+1])
        self.assertEqual(len(seen), 64)
        self.assertEqual(sum(r["positive"] for r in data["key"]), 32)

    def test_abstaining_cannot_beat_half(self):
        key = design(blocks=1)["key"]
        predicted = [[["unknown"]*3]*2]*len(key)
        self.assertEqual(hits(predicted, key)["positive"], 0)
        result = curve([predicted]*len(BUDGETS), key)
        self.assertEqual(result["area"], .5)
        self.assertIsNone(result["sustained_90"])

    def test_reference_needs_consistency_and_never_modifies_input(self):
        evidence = torch.tensor([[1., 1.], [1., 0.]])
        activity = torch.eye(4)[None]
        history = torch.tensor([[[1.], [0.], [1.], [1.]]])
        out = recalibrated(history, activity, evidence, activity[0, :2])
        self.assertTrue(torch.all(out[:, -1] > .5))
        self.assertTrue(torch.equal(evidence[:, -1], torch.tensor([1., 0.])))
        reversed_out = recalibrated(history, activity, evidence, activity[0, :2].flip(0))
        self.assertTrue(torch.all(reversed_out[:, -1] < .5))
