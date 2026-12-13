"""Measure transfer at arrival separately from learning and later stability."""
import json
import unittest

import torch

from serna.continuous_metrics import BUDGETS, grade


class ContinuousMetricsTests(unittest.TestCase):
    def setUp(self):
        self.active = torch.tensor([[7, 0, 2], [1, 9, 4]])
        self.truth = -torch.ones(2, 32, 12)
        for i, columns in enumerate(self.active):
            for j, column in enumerate(columns):
                self.truth[i, :, column] = ((torch.arange(32) >> j) & 1) * 2 - 1
        self.scores = self.truth[:, None].repeat(1, len(BUDGETS), 1, 1)

    def test_arrival_and_ties(self):
        self.assertEqual(BUDGETS, (0, 1, 2, 4, 8, 16))
        result = grade(self.scores, self.truth, self.active)
        self.assertEqual(result["curve"], [1.] * 6)
        self.assertEqual(result["lift"], 0.)
        self.assertEqual(result["learn"], 0.)
        self.assertEqual(result["examples75"], 0.)
        self.assertEqual(result["reached75"], 1.)
        self.assertEqual(result["below75_count"], 0)
        self.assertIsNone(result["below75_examples75"])
        self.assertIsNone(result["below75_reached75"])
        json.dumps(result, allow_nan=False)
        ties = grade(self.scores * 0, self.truth, self.active)
        self.assertEqual(ties["early"], .5)
        self.assertEqual(ties["side"], [.5] * 6)
        self.assertEqual(ties["exact"], [.125] * 6)
        self.assertEqual(ties["examples75"], 17.)

    def test_correct_sensor_and_budget_selection(self):
        for lane, (focal, side, _) in enumerate(self.active):
            for j, misses in enumerate((16, 20, 12, 8, 4, 0)):
                self.scores[lane, j, :misses, focal] *= -1
            self.scores[lane, 4, :, side] *= -1
            self.scores[lane, 5, :, 11] *= -1  # Unused sensor.
        result = grade(self.scores, self.truth, self.active)
        self.assertEqual(result["curve"], [.5, .375, .625, .75, .875, 1.])
        self.assertEqual(result["early"], .65625)
        self.assertEqual(result["lift"], .15625)
        self.assertEqual(result["learn"], .375)
        self.assertEqual(result["examples75"], 4.)
        self.assertEqual(result["side"], [1., 1., 1., 1., .5, 1.])
        self.assertEqual(result["exact"], [.5, .375, .625, .75, 0., 0.])

    def test_sustained_threshold_and_conditional_censoring(self):
        self.scores[0, 0, :8, 7] *= -1  # Starts exactly at the threshold.
        self.scores[0, 3, :9, 7] *= -1  # Only sustained from eight onward.
        self.scores[1, 0, :9, 1] *= -1
        self.scores[1, 5, :9, 1] *= -1  # Fails to sustain through sixteen.
        result = grade(self.scores, self.truth, self.active)
        self.assertEqual(result["examples75"], (8 + 17) / 2)
        self.assertEqual(result["reached75"], .5)
        self.assertEqual(result["below75_count"], 1)
        self.assertEqual(result["below75_examples75"], 17.)
        self.assertEqual(result["below75_reached75"], 0.)

    def test_rejects_bad_keys_and_forecasts(self):
        x, y, a = self.scores, self.truth, self.active
        for bad in ((x[:, 1:], y, a), (x.long(), y, a), (x * float("nan"), y, a),
                    (x[:0], y[:0], a[:0]), (x, y * 0, a), (x, y, a.int()),
                    (x, y, a * 0), (x, y, a + 12), (x, y, a - 1)):
            with self.assertRaises(ValueError):
                grade(*bad)
