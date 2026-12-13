"""Per-world learning speed, retention, censoring and paired seed checks."""
from dataclasses import replace
import json
import unittest

import torch

from serna.learner_metrics import BUDGETS, contrast, grade
from serna.learner_worlds import NOVEL, PRACTICE, panel


class LearnerMetricsTests(unittest.TestCase):
    def setUp(self):
        self.data = panel(223, 2, exam=True)
        self.scores = self.data.truth[:, None].repeat(1, len(BUDGETS), 1, 1)

    def test_balanced_active_bits_and_exact_rows(self):
        idle = grade({"scores": torch.zeros_like(self.scores)}, self.data)
        self.assertEqual(set(idle), {"novel", "familiar", *NOVEL, *PRACTICE})
        for row in idle.values():
            self.assertEqual(row["curve"], [.5] * 5)
            self.assertEqual(row["exact"], [1/8] * 5)
            self.assertEqual(row["early"], .5)
            self.assertEqual(row["reached75"], 0.)
            self.assertEqual(row["examples75"], 17.)
            self.assertNotIn("slow", row)
        for i, active in enumerate(self.data.active):
            inactive = next(j for j in range(12) if j not in active)
            self.scores[i, :, :, inactive] *= -1
        scores = grade({"scores": self.scores, "slow": self.data.truth,
                        "interference": -self.data.truth}, self.data)
        for row in scores.values():
            self.assertEqual(row["early"], 1.)
            self.assertEqual(row["exact"], [0.] * 5)
            self.assertEqual(row["reached75"], 1.)
            self.assertEqual(row["examples75"], 1.)
            self.assertEqual((row["slow"], row["interference"]), (1., 0.))
        json.dumps(scores, allow_nan=False)

    def test_late_regression_and_sustained_threshold(self):
        # First world's scores are 1, 0, .75, .75, 1. The second world
        # fails only at the last budget, so it stays in the restricted mean.
        self.scores[0, 1] *= -1
        self.scores[0, 2:4, :8] *= -1
        self.scores[1, 4] *= -1
        result = grade({"scores": self.scores}, self.data)
        row = result[NOVEL[0]]
        self.assertEqual(row["curve"], [1., .5, .875, .875, .5])
        self.assertEqual(row["per_world"], [.625, 1.])
        self.assertEqual(row["early"], .8125)
        self.assertEqual(row["reached75"], .5)
        self.assertEqual(row["examples75"], (4 + 17) / 2)
        self.assertEqual(result["novel"]["per_world"], [.625] + [1.] * 5)
        self.assertEqual(result["familiar"]["per_world"], [1.] * 4)

    def test_bad_forecasts_and_repeated_active(self):
        with self.assertRaises(ValueError):
            grade({"scores": self.scores[:, :-1]}, self.data)
        with self.assertRaises(ValueError):
            grade({"scores": self.scores, "slow": self.data.truth * float("nan")}, self.data)
        with self.assertRaises(ValueError):
            grade({"scores": self.scores}, replace(self.data, active=self.data.active * 0))

    def test_paired_seed_intervals(self):
        before = torch.random.get_rng_state()
        self.assertEqual(contrast([.75, .25], (.25, .5)),
                         dict(mean=.125, by_seed=[.5, -.25], low=-.25, high=.5))
        self.assertEqual(contrast([.5, 1.], [.25, .75]),
                         dict(mean=.25, by_seed=[.25, .25], low=.25, high=.25))
        self.assertEqual(contrast([0.], [.5]),
                         dict(mean=-.5, by_seed=[-.5], low=-.5, high=-.5))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        for a, b in (([], []), ([0.], [.5, 1.]), ([float("nan")], [0.])):
            with self.assertRaises(ValueError):
                contrast(a, b)
