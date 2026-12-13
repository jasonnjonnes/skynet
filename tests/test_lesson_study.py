"""Isolation checks for the paired learning comparison."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from serna.learner_generations import Config, branch
from serna.lesson_grade import summarize
from serna.lesson_study import learn, practice_choices, recall, RecallPolicy
from serna.recall_lessons import lessons
from tests.test_base import tiny_base


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_no_backprop_in_natural_condition_and_no_writer_in_adam(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(713)
            base = tiny_base(Path("."))
            base.upgrade_writer()
            base.upgrade_plasticity()
            branch(base, 32, Config(), 0)
        net, table = base.net, base.table
        net.skills.compose = False
        # A seven-bit fixture exercises the same read and write paths.
        w = lessons(89, lanes=2)[0]
        hidden = torch.zeros(2, 7, dtype=torch.bool)
        hidden[:, (0, 2, 5)] = True
        w = replace(w, x=w.x[..., :7], y=w.y[..., :7], q=w.q[..., :7], hidden=hidden)
        altered = replace(w, truth=-w.truth, q=-w.q, active=w.active.flip(-1))
        with patch("torch.autograd.backward", side_effect=AssertionError("Unexpected backprop")):
            links, first = learn(net, table, [w], None)
            changed, _ = learn(net, table, [altered], None)
        torch.testing.assert_close(links.links, changed.links, rtol=0, atol=0)
        torch.testing.assert_close(practice_choices(net, table, links, [w]),
                                   practice_choices(net, table, links, [altered]))
        policy = RecallPolicy()
        rows = recall(net, table, links, [w], policy, 91, None)
        with patch.object(net.writer, "forward", side_effect=AssertionError("Natural writer ran")):
            other, second = learn(net, table, [w], .03)
        torch.testing.assert_close(first[:, :, 0], second[:, :, 0])
        self.assertFalse(torch.equal(other.links, links.links))
        self.assertTrue((rows["actions"] == 7).all())
        torch.testing.assert_close(rows["recall"][:, :, 1], rows["replay"])

    def test_grader_counts_only_private_focal_channel_and_detects_bad_controls(self):
        worlds = lessons(47)
        truth = torch.stack([w.truth for w in worlds])[None]
        actions = torch.full((1, 6, 6), 12)
        scores = truth.unsqueeze(3).repeat(1, 1, 1, 6, 1, 1)
        scores[..., 0, :, :] = 0.
        data = dict(curve=scores, recall=scores, replay=truth,
                    actions=actions, random=actions, shared=actions)
        result = summarize({"natural": data}, (47,))["arms"]["natural"]
        self.assertEqual(result["final"]["mean"], 1.)
        self.assertEqual(result["curve_0"]["mean"], .5)
        with self.assertRaises(ValueError):
            summarize({"natural": data, "backprop": dict(data, curve=scores+1)}, (47,))
        with self.assertRaises(ValueError):
            summarize({"natural": dict(data, random=actions-1)}, (47,))
