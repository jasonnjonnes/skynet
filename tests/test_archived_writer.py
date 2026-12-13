"""Reproduction tests for the archived serena-hybrid-1 generation."""
from dataclasses import replace
import unittest

import torch
from torch.nn import functional as F

from serna.archived_writer import ArchivedWriter
from serna.subconscious import Subconscious, forecast


class ArchivedWriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(365)
            self.original = Subconscious(width=19, context=7)
            self.writer = ArchivedWriter.from_writer(self.original)
        self.rng = torch.Generator().manual_seed(26)

    def sample(self, *size):
        return torch.randn(*size, generator=self.rng).tanh()

    def test_import_strict_meta_and_reproduces_parent(self):
        old, new = self.original, self.writer
        self.assertEqual(list(new.state_dict())[:len(old.state_dict())], list(old.state_dict()))
        self.assertIsNot(old.strategy.weight_ih, new.strategy.weight_ih)
        with torch.device("meta"):
            loaded = ArchivedWriter(width=19, context=7)
        loaded.load_state_dict(new.state_dict(), assign=True)
        self.assertEqual(loaded.mode, "hybrid")
        loaded.mode = "legacy"
        a = b = old.empty(2, 3, 8)
        for _ in range(5):
            x, y = self.sample(2, 8), self.sample(2, 3)
            a, left = old.observe(a, x, y)
            b, right = loaded.observe(b, x, y)
            a = old.consolidate(a, left)
            b = loaded.consolidate(b, right)
            torch.testing.assert_close(a.tensors(), b.tensors(), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            new.mode = "typo"

    def test_all_modes_work_without_gradients_across_matrix_sizes(self):
        writer = self.writer
        before = {k:v.clone() for k, v in writer.state_dict().items()}
        for shape in ((1,1,1), (6,8,12), (4,12,79)):
            b, o, i = shape
            x, y = self.sample(b, i), self.sample(b, o)
            final = {}
            for mode in ArchivedWriter.MODES:
                writer.mode = mode
                with torch.inference_mode():
                    old = writer.empty(*shape)
                    updated, d = writer.observe(old, x, y)
                    state = writer.feedback(updated, self.sample(b, 1))
                    result = writer.consolidate(state, d)
                    self.assertFalse(any(t.requires_grad for t in result.tensors()))
                    self.assertTrue(all(t.isfinite().all() for t in result.tensors()))
                    self.assertTrue(result.slow.count_nonzero())
                    self.assertFalse(old.fast.count_nonzero())
                    for v in (d.strength, d.priority, d.protection):
                        self.assertEqual(v.shape, shape)
                        self.assertTrue(((v >= 0) & (v <= 1)).all())
                    final[writer.mode] = updated.fast.clone()
            for mode in ("fixed", "legacy", "neural"):
                self.assertFalse(torch.equal(final["hybrid"], final[mode]))
        torch.testing.assert_close(writer.state_dict(), before, rtol=0, atol=0)

    @torch.no_grad()
    def test_fixed_is_parameter_free_and_neural_has_no_handcrafted_branch(self):
        writer = self.writer
        x, y = self.sample(2, 9), self.sample(2, 4)
        def run():
            state = writer.empty(2, 4, 9)
            for _ in range(3):
                state, d = writer(state, x, y)
                state = writer.feedback(state, y)
                state = writer.consolidate(state, d)
            return state
        writer.mode = "neural"
        original = run()
        # The five proposal coefficients have no effect in the neural arm.
        writer.controller.mix[-1].bias[:5].add_(torch.arange(5.))
        torch.testing.assert_close(run().tensors(), original.tensors(), rtol=0, atol=0)
        writer.mode = "fixed"
        original = run()
        for p in writer.parameters():
            p.fill_(123)
        torch.testing.assert_close(run().tensors(), original.tensors(), rtol=0, atol=0)

    def test_circuit_context_is_shared_between_outputs_but_private_to_stream(self):
        writer = self.writer
        state = writer.empty(2, 4, 9)
        x, y = self.sample(2, 9), self.sample(2, 4)
        a, _ = writer.observe(state, x, y)
        y[0, 0] = 1.
        b, _ = writer.observe(state, x, y)
        self.assertGreater(int((a.fast[0,1:] != b.fast[0,1:]).sum()), 0)
        torch.testing.assert_close(a.fast[1], b.fast[1], rtol=0, atol=0)
        order = [2,3,1,0]
        c, _ = writer.observe(state, x, y[:,order])
        torch.testing.assert_close(c.fast, b.fast[:, order])

    def test_feedback_affects_only_eligible_unprotected_connections(self):
        writer = self.writer
        state = writer.empty(2, 3, 4)
        state.trace.fill_(1.)
        state.protection[0, 1, 0] = 1.
        old_trace = torch.zeros_like(state.fast)
        old_trace[0, 1, :2] = 1.
        positive = writer.feedback(state, torch.ones(2, 1), trace=old_trace)
        negative = writer.feedback(state, -torch.ones(2, 3), trace=old_trace)
        self.assertEqual(positive.fast.count_nonzero(), 1)
        self.assertGreater(positive.fast[0,1,1], 0.)
        self.assertTrue(torch.equal(positive.fast, -negative.fast))
        self.assertTrue(torch.equal(positive.slow, state.slow))
        self.assertTrue(torch.equal(state.fast, torch.zeros_like(state.fast)))
        state.fast[1].fill_(7.)
        untouched = writer.feedback(state, torch.ones(2, 1), trace=old_trace)
        self.assertTrue(torch.equal(untouched.fast[1], state.fast[1]))
        with self.assertRaises(ValueError):
            writer.feedback(state, torch.ones(2, 2))
        with self.assertRaises(ValueError):
            writer.feedback(state, torch.ones(2, 1), trace=old_trace[:1])

    def test_hybrid_sleep_replays_live_transitions_and_trains_mixture(self):
        writer = self.writer
        training = live = writer.empty(2, 5, 12)
        for _ in range(5):
            x, y, reward = (self.sample(2, width).requires_grad_() for width in (12,5,5))
            training, d = writer(training, x, y)
            training = writer.feedback(training, reward)
            training = writer.consolidate(training, d)
            with torch.no_grad():
                live, d = writer.observe(live, x, y)
                live = writer.feedback(live, reward)
                live = writer.consolidate(live, d)
            torch.testing.assert_close(training.tensors(), live.tensors(), rtol=0, atol=0)
        # The sleep target is available only after all transitions.
        heldout, truth = self.sample(2, 11, 12), self.sample(2, 11, 5)
        loss = F.mse_loss(forecast(training.fast, heldout), truth)
        loss += F.mse_loss(forecast(training.slow, heldout), truth)
        loss.backward()
        self.assertIsNone(reward.grad)
        self.assertIsNone(y.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        for name, p in writer.controller.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(float(p.grad.norm()), 0., name)
        self.assertTrue((writer.controller.mix[-1].weight.grad.norm(dim=1)>0).all())

    def test_history_changes_rates_and_reset_forgets_context(self):
        writer = self.writer
        state = writer.empty(1, 3, 5)
        other = replace(state, strategy=self.sample(1, 3, 7))
        x, y = self.sample(1,5), self.sample(1,3)
        updated, d = writer.observe(state, x, y)
        historical, e = writer.observe(other, x, y)
        self.assertFalse(torch.equal(d.strength, e.strength))
        self.assertFalse(torch.equal(updated.trace, historical.trace))
        reset = writer.consolidate(historical, e).reset_to_slow()
        self.assertEqual(reset.strategy.count_nonzero(), 0)
        self.assertEqual(reset.trace.count_nonzero(), 0)
        self.assertTrue(torch.equal(reset.fast, reset.slow))
