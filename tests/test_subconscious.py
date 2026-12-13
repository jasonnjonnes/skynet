"""CPU checks for the online writer and its differentiable replay path."""
import unittest

import torch
from torch.nn import functional as F

from serna.subconscious import Subconscious, effect, features, forecast


class SubconsciousTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(297)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(809)
            self.net = Subconscious(width=12, context=7)

    def sample(self, *shape):
        return torch.randn(*shape, generator=self.rng)

    def test_binary_observation_basis_and_signed_effect(self):
        x = torch.tensor([[[1., -1., -1.], [-1., 1., -1.]]])
        expected = torch.tensor([[[1., 1., -1., -1., -1., -1., 1.],
                                  [1., -1., 1., -1., -1., 1., -1.]]])
        torch.testing.assert_close(features(x), expected)
        torch.testing.assert_close(features(x[..., :1]), expected[..., :2])
        y = torch.tensor([[[1., 1., -1.], [1., -1., 1.]]])
        changed = torch.tensor([[[-1., 1., -1.], [1., 1., 1.]]])
        torch.testing.assert_close(effect(x, y), changed)
        torch.testing.assert_close(-x * effect(x, y), y)

    def test_same_writer_accepts_different_matrix_widths(self):
        for batch, outputs, inputs in ((1, 1, 1), (3, 8, 12), (2, 5, 37)):
            with self.subTest(shape=(batch, outputs, inputs)):
                state = self.net.empty(batch, outputs, inputs)
                cue, target = self.sample(batch, inputs), self.sample(batch, outputs)
                updated, decision = self.net.observe(state, cue, target)
                self.assertEqual(updated.fast.shape, (batch, outputs, inputs))
                self.assertEqual(updated.strategy.shape, (batch, outputs, self.net.context))
                self.assertEqual(decision.expected_gain.shape, (batch, outputs))
                self.assertTrue((decision.expected_gain.abs() <= 1).all())
                for gate in (decision.strength, decision.protection, decision.priority):
                    self.assertEqual(gate.shape, updated.fast.shape)
                    self.assertTrue(((gate >= 0) & (gate <= 1)).all())
                probes = self.sample(batch, 4, inputs)
                expected = torch.einsum("bti,boi->bto", probes, updated.fast)
                torch.testing.assert_close(forecast(updated.fast, probes), expected)
                torch.testing.assert_close(updated.evidence, target[..., None] * cue[:, None, :])
                self.assertTrue(all(v.count_nonzero() == 0 for v in state.tensors()))
        with self.assertRaises(ValueError):
            self.net(self.net.empty(2, 3, 5), self.sample(2, 6), self.sample(2, 3))

    def test_no_grad_online_observation_matches_replay_step_for_step(self):
        online = replay = self.net.empty(3, 4, 6)
        before = {k: v.clone() for k, v in self.net.state_dict().items()}
        for _ in range(4):
            cue = self.sample(3, 6).requires_grad_()
            outcome = self.sample(3, 4).requires_grad_()
            replay, planned = self.net(replay, cue, outcome)
            online, actual = self.net.observe(online, cue, outcome)
            torch.testing.assert_close(online.tensors(), replay.tensors(), rtol=0, atol=0)
            torch.testing.assert_close(vars(actual), vars(planned), rtol=0, atol=0)
            self.assertTrue(replay.fast.requires_grad)
            self.assertFalse(any(v.requires_grad for v in (*online.tensors(), *vars(actual).values())))
        self.assertTrue(all(p.grad is None for p in self.net.parameters()))
        torch.testing.assert_close(self.net.state_dict(), before, rtol=0, atol=0)

    @torch.no_grad()
    def test_input_column_permutation_and_independent_batch_rows(self):
        order = torch.tensor([3, 0, 1, 4, 2])
        regular = permuted = self.net.empty(3, 2, 5)
        alone = self.net.empty(1, 2, 5)
        for _ in range(4):
            x, y = self.sample(3, 5), self.sample(3, 2)
            regular, a = self.net(regular, x, y)
            permuted, b = self.net(permuted, x[:, order], y)
            alone, c = self.net(alone, x[1:2], y[1:2])
            regular = self.net.consolidate(regular, a)
            permuted = self.net.consolidate(permuted, b)
            alone = self.net.consolidate(alone, c)
            for left, right, single in ((regular, permuted, alone), (a, b, c)):
                for name, value in vars(left).items():
                    expected = value if name in ("count", "strategy", "expected_gain") else value[..., order]
                    torch.testing.assert_close(getattr(right, name), expected)
                    torch.testing.assert_close(getattr(single, name), value[1:2])

    def test_reset_discards_everything_except_consolidated_matrix(self):
        state = self.net.empty(2, 3, 5)
        state, decision = self.net(state, self.sample(2, 5), self.sample(2, 3))
        self.assertEqual(state.reset_to_slow().fast.count_nonzero(), 0)
        committed = self.net.consolidate(state, decision)
        self.assertGreater(committed.slow.count_nonzero(), 0)
        self.assertFalse(torch.equal(committed.slow, committed.fast))
        reset = committed.reset_to_slow()
        self.assertTrue(torch.equal(reset.fast, committed.slow))
        self.assertTrue(torch.equal(reset.slow, committed.slow))
        for field in ("protection", "trace", "evidence", "strategy", "count"):
            self.assertGreater(getattr(committed, field).count_nonzero(), 0)
            self.assertEqual(getattr(reset, field).count_nonzero(), 0)
        frozen = reset.detached()
        torch.testing.assert_close(frozen.tensors(), reset.tensors())
        self.assertFalse(any(v.requires_grad for v in frozen.tensors()))

    def test_critic_cannot_see_future_inputs(self):
        cues = self.sample(5, 2, 4).requires_grad_()
        outcomes = self.sample(5, 2, 3)

        def predict(xs, ys):
            state = self.net.empty(2, 3, 4)
            gains = []
            for x, y in zip(xs, ys):
                state, decision = self.net(state, x, y)
                gains.append(decision.expected_gain)
            return torch.stack(gains)

        gains = predict(cues, outcomes)
        alternate = predict(torch.cat((cues[:3], -cues[3:])), torch.cat((outcomes[:3], -outcomes[3:])))
        torch.testing.assert_close(gains[:3], alternate[:3], rtol=0, atol=0)
        self.assertFalse(torch.equal(gains[3:], alternate[3:]))
        derivative, = torch.autograd.grad(gains[2].sum(), cues)
        self.assertGreater(derivative[:3].abs().sum(), 0.)
        self.assertEqual(derivative[3:].count_nonzero(), 0)

    def test_delayed_queries_consolidation_and_gain_train_all_heads(self):
        state = self.net.empty(3, 4, 6)
        observations = self.sample(5, 3, 4).requires_grad_()
        losses = []
        for outcome in observations:
            previous = state
            state, decision = self.net(previous, self.sample(3, 6), outcome)
            # Independent future probes stay outside the writer's inputs.
            query, target = self.sample(3, 2, 6), self.sample(3, 2, 4)
            old = (forecast(previous.fast, query) - target).square().mean(1)
            new = (forecast(state.fast, query) - target).square().mean(1)
            gain = (old - new).detach().tanh()
            losses.extend((new.mean(), F.mse_loss(decision.expected_gain, gain)))
            state = self.net.consolidate(state, decision)
            durable = forecast(state.reset_to_slow().fast, query)
            losses.append(F.mse_loss(durable, target))
        torch.stack(losses).mean().backward()
        self.assertIsNone(observations.grad)
        for name, parameter in self.net.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0., name)
        # Check every output row, including protection, replay priority and trace rate.
        for head in (self.net.critic, self.net.plasticity, self.net.commit):
            self.assertTrue((head[-1].weight.grad.abs().sum(1) > 0).all())
