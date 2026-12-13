"""Tiny CPU checks of persistent speech plasticity and delayed credit."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors.torch import load
import torch

from serna.base_speech_sleep import _record, _unroll
from serna.continual_language import _speech_start, _study_stream, _write
from serna.studio import Studio
from serna.studio_regional import RegionalChat
from tests.test_base import tiny_base
from tests.test_hybrid_core import no_optimization


class MetaSpeechTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(271)
            self.base = tiny_base(Path("."))
            self.base.upgrade_writer()
            self.writer = self.base.upgrade_plasticity()
        self.system = self.base.system

    def buffers(self):
        return {name: b.clone() for name, b in self.writer.named_buffers()}

    def assert_buffers_unchanged(self, original):
        for name, value in self.writer.named_buffers():
            self.assertTrue(torch.equal(original[name], value), name)

    def test_studio_exports_compressed_history_and_preserves_the_running_chat(self):
        chat = RegionalChat(self.base)
        original = self.buffers()
        with no_optimization():
            _, running = chat.complete("sky is blue sea is green", None, max_tokens=0)
            durable = chat.consolidated(running)
            self.assertEqual(set(load(durable)), {"slow", "strategy", "protection"})
            same = chat.resume(chat.restore(chat.snapshot(running)), durable)
            fresh = chat.resume(None, durable)
        for name, value in running.tensors().items():
            self.assertTrue(torch.equal(value, same.tensors()[name]), name)
        expected = self.writer.carry(running.memory)
        for name, value in vars(expected).items():
            self.assertTrue(torch.equal(value, getattr(fresh.memory, name)), name)
        self.assertGreater(float(fresh.memory.strategy[..., 16:].abs().sum()), 0.)
        self.assertGreater(float(fresh.memory.protection.sum()), 0.)
        self.assertFalse(fresh.memory.strategy[..., 1:16].any())
        self.assertFalse(fresh.memory.trace.any() or fresh.memory.count.any() or fresh.memory.evidence.any())
        self.assertFalse(fresh.counts.any() or fresh.monitor.any())
        self.assertTrue(torch.equal(fresh.memory.fast, fresh.memory.slow))
        # A newer chat may update shared history. The session's transient
        # residual and private counters must survive this merge.
        _, newer = chat.complete("green sea", fresh, max_tokens=0)
        merged = chat.resume(same, chat.consolidated(newer))
        torch.testing.assert_close(merged.memory.fast - merged.memory.slow,
                                   running.memory.fast - running.memory.slow)
        self.assertTrue(torch.equal(merged.memory.count, running.memory.count))
        self.assertTrue(torch.equal(merged.memory.slow, newer.memory.slow))
        self.assert_buffers_unchanged(original)

    def test_study_primes_future_learning_only_after_success(self):
        original = self.buffers()
        initial = _speech_start(self.system)
        with no_optimization(), patch.object(self.writer, "remember", wraps=self.writer.remember) as save:
            _write(self.system, torch.tensor([[1, 3, 6, 5]]), self.base.net.verifier)
            with patch.object(self.base, "refresh", side_effect=[RuntimeError("rejected"), None]):
                with self.assertRaisesRegex(RuntimeError, "rejected"):
                    self.base.learn_text("sky is blue", per_region=8)
            save.assert_not_called()
            self.assert_buffers_unchanged(original)
            self.base.learn_text("sky is blue", per_region=8)
            save.assert_called_once()
            self.assertEqual(save.call_args.args[1], "speech")
        learned = _speech_start(self.system)
        self.assertFalse(learned.fast.any() or learned.slow.any() or learned.trace.any())
        self.assertFalse(torch.equal(learned.strategy, initial.strategy))
        self.assertTrue(torch.equal(RegionalChat(self.base).empty().memory.strategy, learned.strategy))
        # Same cue, outcome, writer parameters and content matrices.
        x, y = torch.ones_like(learned.fast[:, 0]), torch.ones_like(learned.fast[..., 0])
        before, _ = self.writer.observe(initial, x, y)
        after, _ = self.writer.observe(learned, x, y)
        self.assertFalse(torch.equal(before.fast, after.fast))

    def test_studio_reopens_a_fresh_chat_from_its_own_database(self):
        chat = RegionalChat(self.base)
        with TemporaryDirectory() as directory, patch("serna.studio._regional_chat", return_value=chat):
            db = Path(directory) / "chat.sqlite3"
            first = Studio(None, db, 0)
            session = first.create_session("One")["id"]
            first.send(session, "sky is blue", 0)
            self.assertFalse(self.writer.speech_profile.any())
            second = Studio(None, db, 0)
            incoming = []
            hook = self.writer.register_forward_pre_hook(lambda _, args: incoming.append(args[0]))
            try:
                second.send(second.create_session("Two")["id"], "green", 0)
            finally:
                hook.remove()
        self.assertTrue(incoming[0].strategy[..., 16:].any())
        self.assertTrue(incoming[0].protection.any())
        self.assertFalse(incoming[0].count.any())
        self.assertTrue(torch.equal(incoming[0].slow, incoming[0].fast))
        self.assertFalse(self.writer.speech_profile.any())

    def test_rejected_history_leaves_core_and_teacher_ticket_untouched(self):
        teacher = self.base.teacher()
        ticket = teacher.predict("sky is")["ticket"]
        weights = self.base.core.blocks[-1].output.weight
        before = weights.clone()
        with patch.object(self.writer, "remember", side_effect=FloatingPointError("invalid history")):
            with self.assertRaisesRegex(FloatingPointError, "invalid history"):
                teacher.correct(ticket, " blue", per_region=8)
        self.assertTrue(torch.equal(weights, before))
        self.assertFalse(self.writer.speech_profile.any() or teacher.memory.count.any())
        self.assertTrue(teacher.correct(ticket, " blue", per_region=8)["study"]["changed"])

    def test_teacher_uses_speech_history_and_commits_only_the_correction(self):
        self.base.learn_text("sea is green", per_region=8)
        original = self.buffers()
        teacher = self.base.teacher()
        self.assertTrue(torch.equal(teacher.memory.strategy, _speech_start(self.system).strategy))
        with no_optimization(), patch.object(self.writer, "remember", wraps=self.writer.remember) as save:
            attempt = teacher.predict("sky is")
            self.assert_buffers_unchanged(original)
            save.assert_not_called()
            with patch.object(self.base, "learn_text", wraps=self.base.learn_text) as study:
                result = teacher.correct(attempt["ticket"], " blue", per_region=8)
            self.assertTrue(result["study"]["delayed_feedback"])
            save.assert_called_once()
        seed = study.call_args.kwargs["_teacher_history"]
        self.assertFalse(seed.fast.any() or seed.slow.any() or seed.trace.any() or seed.count.any())
        self.assertTrue(torch.equal(seed.strategy, self.writer.carry(teacher.memory).strategy))
        self.assertTrue(any(not torch.equal(original[k], b) for k, b in self.writer.named_buffers()))

    def test_replay_uses_identical_resets_and_has_no_future_target_access(self):
        row = torch.tensor([1, 3, 6, 5, 4, 6, 7, 3, 4, 5, 6, 7, 5])
        original = self.buffers()
        pairs = []
        _, trace = _record(self.base, row, 6, pairs)
        self.assertEqual(len(pairs), 12)
        replay = _unroll(self.system, [trace])
        changed = row.clone()
        changed[7:] = 3
        _, other = _record(self.base, changed, 6, [])
        alternative = _unroll(self.system, [other])
        # Independently replay only the first six observed tokens, with a
        # reset halfway through and no access to the rest of the document.
        early, _ = _study_stream(self.system, row[None, :4], self.base.net.verifier)
        live, _ = _study_stream(self.system, row[None, 3:7], self.base.net.verifier,
                                initial=self.writer.carry(early))
        for name, value in vars(replay).items():
            torch.testing.assert_close(value, getattr(live, name))
            self.assertTrue(torch.equal(value, getattr(alternative, name)), name)
        self.assert_buffers_unchanged(original)

    def test_sleep_backpropagates_through_carried_history_without_committing_it(self):
        original = self.buffers()
        carried = []
        carry = self.writer.carry

        def observe(state):
            result = carry(state)
            if result.strategy.requires_grad:
                result.strategy.retain_grad()
                carried.append(result.strategy)
            return result

        with patch.object(self.writer, "carry", side_effect=observe):
            report = self.base.speech_sleep(["sea is green sky is blue", "sky is blue sea is green",
                                            "sea is", "green"], length=6, batch=2)
        self.assertEqual(report["post_reset_targets"], 6)
        self.assertEqual(report["writer_targets"], 7)
        self.assertEqual(report["verifier_targets"], 15)
        self.assertGreater(report["writer_changed"], 0)
        self.assertTrue(any(t.grad is not None and t.grad[..., 16:].abs().sum() > 0 for t in carried))
        self.assert_buffers_unchanged(original)
