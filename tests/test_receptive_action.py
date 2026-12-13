"""Delayed comprehension feedback updates only the native action heads."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import torch

from serna.custom import Action, CustomSerena, Event, SerenaConfig
from serna.receptive_action import teach_actions


class ReceptiveActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(612)
            self.core = CustomSerena(SerenaConfig.tiny()).eval().requires_grad_(False)

    def question(self, ids=(3, 5, 6)):
        return self.core.observe(torch.tensor([ids]), torch.tensor([Event.MESSAGE]),
                                 self.core.initial_state(1))

    def test_preferences_depend_on_outcome_without_forcing_an_action(self):
        with torch.inference_mode():
            step = self.question()
        original = step.action.clone(), step.action_logits.clone()
        outcomes = {}
        for margin in (1., 0., -1.):
            model = deepcopy(self.core)
            with torch.no_grad(), patch.object(model, "observe", side_effect=AssertionError("New input")):
                report = teach_actions(model, [(step, margin)])
            json.dumps(report, allow_nan=False)
            before, after = report["probabilities_before"], report["probabilities_after"]
            self.assertLess(report["loss_after"], report["loss_before"])
            self.assertAlmostEqual(sum(after.values()), 1., places=6)
            self.assertTrue(all(0 < p < 1 for p in after.values()))
            self.assertLess(max(abs(after[k] - before[k]) for k in after), .05)
            self.assertEqual(report["mean_utility"], margin)
            outcomes[margin] = {k: after[k] - before[k] for k in before}
        self.assertGreater(outcomes[1.]["SPEAK"], 0)
        self.assertLess(outcomes[-1.]["SPEAK"], 0)
        self.assertGreater(outcomes[0.]["ASK"], 0)
        self.assertGreater(outcomes[0.]["REFLECT"], 0)
        self.assertGreater(outcomes[-1.]["WAIT"], 0)
        torch.testing.assert_close((step.action, step.action_logits), original, rtol=0, atol=0)

    def test_replay_matches_original_decision_and_preserves_other_gradients(self):
        # Even a graph-bearing observation must be detached at the boundary.
        predictor = self.core.predictor[0].weight.requires_grad_(True)
        predictor.grad = torch.ones_like(predictor)
        self.core.tokens.weight.requires_grad_(True)
        step = self.question()
        self.assertTrue(step.hidden.requires_grad)
        before = {k: p.detach().clone() for k, p in self.core.named_parameters()}
        params = dict(self.core.named_parameters())
        flags = {k: p.requires_grad for k, p in params.items()}
        hook = predictor.register_hook(lambda grad: self.fail("Predictor received a gradient"))
        try:
            report = teach_actions(self.core, [(step, .8)])
        finally:
            hook.remove()
        self.assertFalse(self.core.training)
        torch.testing.assert_close(predictor.grad, torch.ones_like(predictor))
        self.assertIsNone(self.core.tokens.weight.grad)
        for name, p in self.core.named_parameters():
            self.assertIs(p, params[name])
            self.assertEqual(flags[name], p.requires_grad)
            if name.split(".")[0] not in ("action_policy", "action_embedding", "monitor"):
                torch.testing.assert_close(p, before[name], atol=0, rtol=0)
        for key, decision in (("probabilities_before", step), ("probabilities_after", self.question())):
            probabilities = decision.action_logits[0].detach().softmax(-1)
            for action in Action:
                self.assertAlmostEqual(report[key][action.name], float(probabilities[action]), places=6)

    def test_mixed_precision_counts_committed_coordinates_and_keeps_core_frozen(self):
        heads = ("action_policy", "action_embedding", "monitor")
        for name in heads:
            getattr(self.core, name).bfloat16()
        before = {k: p.clone() for k, p in self.core.named_parameters()}
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            examples = [(self.question(), .9), (self.question((9,)), -.35)]
            report = teach_actions(self.core, examples)
        self.assertEqual(report["examples"], 2)
        counts = dict.fromkeys(heads, 0)
        for k, p in self.core.named_parameters():
            self.assertIsNone(p.grad)
            self.assertFalse(p.requires_grad)
            head = k.split(".")[0]
            if head in counts:
                self.assertEqual(p.dtype, torch.bfloat16)
                counts[head] += int((p != before[k]).sum())
            else:
                torch.testing.assert_close(p, before[k], rtol=0, atol=0)
        self.assertTrue(all(counts.values()))
        self.assertEqual(report["changed_by_head"], counts)
        self.assertEqual(report["changed"], sum(counts.values()))

    def test_identical_paired_questions_cannot_train_a_generic_ask_bias(self):
        step = self.question()
        report = teach_actions(self.core, [(step, 0.), (step, 0.)])
        self.assertEqual(report["changed"], 0)

    def test_invalid_or_absent_feedback_cannot_change_heads(self):
        step = self.question()
        before = deepcopy(self.core.state_dict())
        self.assertEqual(teach_actions(self.core, [])["changed"], 0)
        for bad in (float("nan"), 1.1, -1.1):
            with self.assertRaises(ValueError):
                teach_actions(self.core, [(step, .5), (step, bad)])
        with self.assertRaises(FloatingPointError):
            teach_actions(self.core, [(replace(step, action_logits=step.action_logits * float("nan")), .6)])
        with self.assertRaises(ValueError):
            teach_actions(self.core, [(replace(step, hidden=step.hidden.repeat(2, 1, 1)), .9)])
        torch.testing.assert_close(self.core.state_dict(), before, atol=0, rtol=0)
