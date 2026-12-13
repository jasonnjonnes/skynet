"""Live and replay behavior of the local plasticity controller on CPU."""
from contextlib import ExitStack
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from serna.hybrid_writer import HybridWriter
from serna.archived_writer import ArchivedWriter
from serna.subconscious import Subconscious, forecast


class HybridWriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(365)
            self.writer = HybridWriter(width=19, context=7)
        self.rng = torch.Generator().manual_seed(26)

    def sample(self, *size):
        return torch.randn(*size, generator=self.rng).tanh()

    def test_no_parent_modules_or_equations_during_live_or_sleep(self):
        new = self.writer
        self.assertFalse(any(isinstance(m, Subconscious) for m in new.modules()))
        self.assertTrue(all(k.startswith("controller.") for k in new.state_dict()))
        with torch.device("meta"):
            loaded = HybridWriter(width=19, context=7)
        loaded.load_state_dict(new.state_dict(), assign=True)
        for mode in ("legacy","neural","typo"):
            with self.assertRaises(ValueError):
                new.mode = mode
        with ExitStack() as stack:
            for cls in (ArchivedWriter,Subconscious):
                for name in ("__init__","empty","observe","forward","consolidate","feedback"):
                    if hasattr(cls,name):
                        stack.enter_context(patch.object(cls,name,side_effect=AssertionError(name)))
            a = b = new.empty(2,3,8)
            for _ in range(4):
                x,y = self.sample(2,8), self.sample(2,3)
                a, left = new.observe(a,x,y)
                b, right = loaded(b,x,y)
                a = new.consolidate(new.feedback(a,y),left)
                b = loaded.consolidate(loaded.feedback(b,y),right)
                torch.testing.assert_close(a.tensors(), b.tensors(), rtol=0, atol=0)
            self.assertGreater(b.slow.count_nonzero(),0)
            b.slow.square().mean().backward()
            self.assertGreater(loaded.controller.mix[-1].weight.grad.norm(),0)

    def test_all_modes_work_without_gradients_across_matrix_sizes(self):
        writer = self.writer
        before = {k:v.clone() for k, v in writer.state_dict().items()}
        for shape in ((1,1,1), (6,8,12), (4,12,79)):
            b, o, i = shape
            x, y = self.sample(b, i), self.sample(b, o)
            final = {}
            for mode in HybridWriter.MODES:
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
            self.assertFalse(torch.equal(final["hybrid"], final["fixed"]))
        torch.testing.assert_close(writer.state_dict(), before, rtol=0, atol=0)

    @torch.no_grad()
    def test_fixed_uses_same_local_rules_with_constant_modulation(self):
        writer = self.writer
        x, y = self.sample(2, 9), self.sample(2, 4)
        def run():
            state = writer.empty(2, 4, 9)
            for _ in range(3):
                state, d = writer(state, x, y)
                state = writer.feedback(state, y)
                state = writer.consolidate(state, d)
            return state
        writer.mode = "fixed"
        original = run()
        for p in writer.parameters():
            p.fill_(123)
        torch.testing.assert_close(run().tensors(), original.tensors(), rtol=0, atol=0)
        for p in writer.parameters():
            p.zero_()
        writer.mode = "hybrid"
        torch.testing.assert_close(run().tensors(), original.tensors(), rtol=0, atol=0)

    def test_first_write_exact_formula_and_zero_drives_remove_all_writes(self):
        w = self.writer
        w.mode = "fixed"
        x, y = torch.tensor([[1.,-1.]]), torch.tensor([[1.]])
        state = w.empty(1,1,2)
        one,d = w.observe(state,x,y)
        # Equal gates. Hebb=1, competition=0, error=.5, BCM=1.
        # Gain .5 with two equally active afferents.
        torch.testing.assert_close(one.fast, x[:,None]*.15625)
        slow = w.consolidate(one,d)
        expected = 1.-torch.exp(-2.*one.trace.abs()*.5*(1.-one.protection))
        torch.testing.assert_close(slow.slow, one.fast*expected)
        self.assertFalse(w.consolidate(replace(one,trace=one.trace*0),d).slow.count_nonzero())
        w.mode = "hybrid"
        with patch.object(w,"drives", return_value=(torch.zeros_like(one.fast),)*4):
            blank,d = w.observe(state,x,y)
            self.assertFalse(blank.fast.count_nonzero())
            self.assertFalse(w.consolidate(blank,d).slow.count_nonzero())

    def test_activity_drives_and_sliding_threshold(self):
        x = torch.tensor([[[1.,0.,-1.]]])
        y = torch.tensor([[[.4]]])
        prediction = torch.tensor([[[.7]]])
        hebb,anti,error,bcm = self.writer.drives(x,y,prediction,y*.5)
        torch.testing.assert_close(hebb,.4*x)
        torch.testing.assert_close(anti,-.105*x)
        torch.testing.assert_close(error,-.15*x)
        torch.testing.assert_close(bcm,.08*x)
        self.assertLess(self.writer.drives(x,y,prediction,y*2)[3][0,0,0],0.)
        state = self.writer.empty(1,1,3)
        state.fast[0,0,0] = 1.
        updated,_ = self.writer.observe(state,x[:,0],y[:,0])
        self.assertGreater(updated.strategy[...,0],0.)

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
            gain = d.expected_gain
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
        (loss+gain.square().mean()).backward()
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
