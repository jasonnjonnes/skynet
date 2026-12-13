"""CPU checks for learning on matched local weight matrices."""
from dataclasses import replace
import unittest

import torch
from torch.nn import functional as F

from serna.gradient_control import GradientControl
from serna.subconscious import Synapses


def blank(lanes=2):
    w = torch.zeros(lanes, 12, 79)
    return Synapses(*(w.clone() for _ in range(5)),
                    torch.zeros(lanes, 12, 24), torch.zeros(lanes, 1, 1))


class GradientControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        rng = torch.Generator().manual_seed(5829)
        self.x = torch.randn(2, 4, 79, generator=rng)
        self.y = 2 * torch.randint(2, (2, 4, 12), generator=rng).float() - 1

    def test_sgd_gradient_and_input_isolation(self):
        memory = blank()
        memory.fast.requires_grad_()
        x = self.x[:, :1].requires_grad_()
        y = self.y[:, :1].requires_grad_()
        with torch.no_grad():
            result, gain = GradientControl(.12, "sgd")(memory, x, y)
        expected = y.mT @ x
        for w in (result.fast, result.slow):
            torch.testing.assert_close(w, .12 * .5 * expected / 12)
            self.assertFalse(w.requires_grad)
        self.assertFalse(memory.fast.any())
        self.assertFalse(memory.slow.any())
        self.assertIsNone(x.grad)
        self.assertIsNone(y.grad)
        self.assertIsNone(memory.fast.grad)
        torch.testing.assert_close(result.evidence, expected)
        torch.testing.assert_close(result.count, torch.ones(2, 1, 1))
        torch.testing.assert_close(gain, torch.zeros(2))

    def test_adam_resumes_after_verifier_and_does_not_mutate_old_states(self):
        control = GradientControl(.01, steps=2)
        with torch.inference_mode():
            first, _ = control(blank(), self.x[:, :2], self.y[:, :2])
            saved = first.fast.clone()
            accepted = replace(first, fast=first.fast * .60, slow=first.slow * .85)
            last, _ = control(accepted, self.x[:, 2:], self.y[:, 2:])
        torch.testing.assert_close(first.fast, saved)
        self.assertEqual((control.updates, control.readings), (8, 4))
        torch.testing.assert_close(last.evidence, self.y.mT @ self.x)
        torch.testing.assert_close(last.count, torch.full((2, 1, 1), 4.))
        # Reference updates with a distinct optimizer per lane and head.
        for row in range(2):
            for rate, actual in ((.60, last.fast), (.85, last.slow)):
                w = torch.nn.Parameter(torch.zeros(12, 79))
                opt = torch.optim.Adam([w], lr=.01)
                for i in range(4):
                    if i == 2:
                        with torch.no_grad():
                            w.mul_(rate)
                    for _ in range(2):
                        opt.zero_grad(set_to_none=True)
                        loss = F.binary_cross_entropy_with_logits(
                            w @ self.x[row, i], (self.y[row, i] + 1) / 2)
                        loss.backward()
                        opt.step()
                torch.testing.assert_close(actual[row], w)

    def test_invalid_configuration_and_misaligned_inputs(self):
        for args in ((.01, "other"), (0,), (.1, "adam", 0)):
            with self.assertRaises(ValueError):
                GradientControl(*args)
        control = GradientControl(.01)
        for bad in (self.y * 0, self.y[:, 1:], self.y[..., :8]):
            with self.assertRaises(ValueError):
                control(blank(), self.x, bad)
        result, _ = control(blank(), self.x, self.y.long())
        expected = torch.zeros_like(result.evidence)
        for i in range(4):
            expected += self.x[:, i, None, :] * self.y[:, i, :, None]
        self.assertTrue(torch.equal(result.evidence, expected))
        with self.assertRaises(ValueError):
            control(blank(1), self.x[:1], self.y[:1])
