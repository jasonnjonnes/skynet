"""The world and predictor learn only from the new, committed support."""
from copy import deepcopy
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from serna import continual_sleep
from serna.hybrid_core import forecast_delta
from serna.subconscious import effect
from serna.world_development import development_checks
from serna.world_value_train import alternatives
from tests.test_base import tiny_base


def lesson(index=0):
    """Two streams with globally disjoint support and checks across lessons."""
    ids = torch.randperm(128, generator=torch.Generator().manual_seed(907))
    bits = ((ids[:, None] >> torch.arange(7)) & 1).float() * 2 - 1
    x, q = bits.reshape(4, 2, 2, 8, 7)[index]
    def answer(rows):
        result = rows.clone()
        result[..., 0] = -rows[..., 0] * rows[..., 1]
        result[..., 2] = -rows[..., 2] * rows[..., 3] * rows[..., 4]
        return result
    return x, answer(x), q, answer(q)


class MetaWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def make_base(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1983)
            base = tiny_base(Path("."))
            base.upgrade_writer()
            base.upgrade_plasticity()
            return base

    def test_only_live_observations_feed_both_histories_once(self):
        base = self.make_base()
        net, table = base.net, base.table
        coach, writer = net.foundation, net.writer
        before = net.empty(2).memory.strategy.clone()
        base.learn(*lesson())
        fresh = net.empty(2).memory
        self.assertFalse(torch.equal(before, fresh.strategy))
        for value in (fresh.fast, fresh.slow, fresh.trace, fresh.count, fresh.evidence):
            self.assertFalse(value.count_nonzero())

        # Capture the second lesson in isolation, before any replay writes.
        x, y, q, truth = lesson(1)
        expected = coach.lesson(net, table, x, y, q, truth)
        predicted = []
        live = dict(x=x, signs=effect(x,y), signals=expected["readiness"])
        warm = forecast_delta(coach, writer, [live], guided=True, capture_live=predicted.append)
        cold = deepcopy(writer)
        cold.predictor_profile.zero_()
        self.assertFalse(torch.equal(warm, forecast_delta(coach, cold, [live], guided=True)))
        with patch.object(writer, "remember", wraps=writer.remember) as remember:
            result = coach.practice(net, table, x, y, q, truth, sleep_steps=3)
        self.assertEqual(result["replay_batches"], 1)
        self.assertEqual(remember.call_count, 2)
        calls = {kind: memory for (memory, kind), _ in remember.call_args_list}
        for key, state in (("world", expected["stream"].memory), ("predictor", predicted[0])):
            torch.testing.assert_close(calls[key].tensors(), state.tensors(), atol=0, rtol=0)
        self.assertFalse(torch.equal(net.empty(2).memory.strategy, fresh.strategy))

    def test_speculation_replay_checks_and_failed_promotions_cannot_commit(self):
        base = self.make_base()
        net, table = base.net, base.table
        coach, writer = net.foundation, net.writer
        base.learn(*lesson())
        before = deepcopy(writer.state_dict())
        x, y, q, truth = lesson(1)
        with patch.object(writer, "remember", wraps=writer.remember) as remember:
            state, _ = net.observe(net.empty(2), x[:, :4], y[:, :4], table)
            alternatives(net, table, state, x[:, 4:], y[:, 4:], q, effect(q, truth))
            development_checks(net, table, 2)
            forecast_delta(coach, writer, coach.replay, guided=True)
            with self.assertRaisesRegex(ValueError, "replay"):
                forecast_delta(coach, writer, coach.replay, guided=True, replay_mix="current",
                               capture_live=lambda memory: None)
            with patch.object(net, "promote", side_effect=RuntimeError("failed promotion")):
                with self.assertRaisesRegex(RuntimeError, "failed promotion"):
                    base.learn(x, y, q, truth)
            remember.assert_not_called()
        self.assertEqual(len(coach.replay), 1)
        torch.testing.assert_close(writer.state_dict(), before, atol=0, rtol=0)

    def test_check_labels_do_not_enter_live_history(self):
        first, second = self.make_base(), self.make_base()
        x, y, q, truth = lesson()
        first.learn(x, y, q, truth)
        second.learn(x, y, q, -truth)
        torch.testing.assert_close(first.net.writer.state_dict(), second.net.writer.state_dict(),
                                   atol=0, rtol=0)

    def test_sleep_adds_writer_only_practice_without_new_committed_history(self):
        base = self.make_base()
        writer = base.net.writer
        base.learn(*lesson())
        history = deepcopy(dict(writer.named_buffers()))
        run = continual_sleep._practice_transfer
        def inspect(active, opt, first):
            self.assertIs(active, writer)
            before = {p: p.detach().clone() for g in opt.param_groups for p in g["params"]}
            stats = run(active, opt, first)
            changed = {p for p, old in before.items() if not torch.equal(old, p)}
            self.assertTrue(changed)
            self.assertLessEqual(changed, set(writer.parameters()))
            self.assertTrue(any(p.grad is not None and p.grad.count_nonzero()
                                for p in writer.adaptation.persistence.parameters()))
            return stats
        with patch.object(continual_sleep, "_practice_transfer", side_effect=inspect) as train:
            result = base.sleep(updates=1, seed=712)
            train.assert_called_once()
        stats = result["meta_practice"]
        self.assertEqual(stats["worlds"], 6)
        self.assertTrue(math.isfinite(stats["loss"]))
        self.assertGreater(stats["grad_norm"], 0.)
        torch.testing.assert_close(dict(writer.named_buffers()), history, atol=0, rtol=0)
