import unittest

import torch

from serna.circuit_score import bootstrap, metrics


class ScoringTests(unittest.TestCase):
    def test_pair_requires_two_correct_and_an_effect_change(self):
        x = torch.tensor([[[0, 1, 2, 3, 4, 5]]])
        y = torch.tensor([[[0, 3, 2, 1, 6, 7]]])
        p = torch.tensor([[[0, 3, 2, 3, 6, 7]]])
        scores = metrics(x, y, p)
        self.assertAlmostEqual(float(scores["exact"]), 5 / 6)
        self.assertEqual(float(scores["pairs"]), .5)
        self.assertEqual(float(scores["changed"]), .75)
        self.assertEqual(float(scores["precision"]), 1.)
        self.assertEqual(float(scores["recall"]), .75)
        copied = metrics(x, y, x)
        self.assertEqual(float(copied["changed"]), 0.)
        self.assertTrue(copied["precision"].isnan().all())
        self.assertTrue(metrics(x, x, x)["pairs"].isnan().all())

    def test_resampling_preserves_family_balance(self):
        values = torch.tensor([.5, 0., -.5] * 4, dtype=torch.float64)
        self.assertEqual(bootstrap(values, draws=70)["interval"], [0., 0.])
