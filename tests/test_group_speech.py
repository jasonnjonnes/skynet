"""Live speech and sleep receive the same causal groups on the tiny CPU base."""
from pathlib import Path
import unittest

import torch

from serna.base_speech_sleep import _loss, _record, _unroll
from serna.continual_language import _study_stream
from serna.custom import Event, N
from serna.studio_regional import RegionalChat
from tests.test_base import tiny_base


class GroupSpeechTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(453)
            self.base = tiny_base(Path("."))
            self.base.upgrade_writer()
            self.writer = self.base.upgrade_plasticity()
            self.control = self.base.enable_group_writer()
            # Nonzero connections reveal any dropped signals during replay.
            self.control.edges.normal_(std=.02)
            self.control.modulation.normal_(std=.05)
        self.system = self.base.system
        self.core = self.base.core
        self.row = torch.tensor([1, 3, 6, 5, 4, 6, 7, 3, 4])

    def test_reader_and_studio_deliver_each_native_group(self):
        ids = torch.tensor([[1, 3, 6], [1, 4, 0]])
        step, reading = self.system.read(ids, torch.full((2,), Event.SPEECH),
                                         self.core.initial_state(2), valid=ids != 0)
        expected = torch.stack(step.group_signals(), -1)[[0, 1], [2, 1]]
        self.assertEqual(expected.shape, (2, N, self.core.config.skills, 3))
        torch.testing.assert_close(reading.groups, expected)
        delivered = []
        hook = self.writer.register_forward_pre_hook(
            lambda _, args, kwargs: delivered.append(kwargs["groups"]), with_kwargs=True)
        try:
            self.system.learn(self.system.empty(2), reading, torch.tensor([5, 6]))
            step, _ = RegionalChat(self.base).listen("sky is blue")
        finally:
            hook.remove()
        # The reader, three causal token writes, and a distinct binding
        # of the completed message in the native fast-memory bank.
        self.assertEqual(len(delivered), 5)
        torch.testing.assert_close(delivered[0], expected)
        torch.testing.assert_close(delivered[-1], torch.stack(step.group_signals(), -1)[:, -1])
        for groups in delivered[1:]:
            self.assertEqual(groups.shape, expected[:1].shape)
            self.assertTrue(groups[..., 2].any())

    def test_support_is_causal_and_batched_replay_matches_live_across_reset(self):
        _, trace = _record(self.base, self.row, 4, [])
        other = self.row.clone()
        other[5:] = 3
        _, alternative = _record(self.base, other, 4, [])
        for event, changed in zip(trace, alternative, strict=True):
            self.assertEqual(len(event), 6)
            self.assertEqual(event[-1].shape, (1, N, self.core.config.skills, 3))
            self.assertFalse(event[-1].requires_grad)
            torch.testing.assert_close(event, changed, atol=0, rtol=0)
        # The second row has different support and therefore different firing.
        other[1:5] = torch.tensor([7, 6, 4, 3])
        _, second = _record(self.base, other, 4, [])
        replayed = _unroll(self.system, [trace, second])
        verifier = self.base.net.verifier
        for index, row in enumerate([self.row, other]):
            early, _ = _study_stream(self.system, row[None, :3], verifier)
            live, _ = _study_stream(self.system, row[None, 2:5], verifier,
                                    initial=self.writer.carry(early))
            for name, value in vars(live).items():
                torch.testing.assert_close(getattr(replayed, name).chunk(2)[index], value)

    def test_delayed_credit_reaches_both_writer_and_initial_connections(self):
        inputs, trace = _record(self.base, self.row, 4, [])
        targets = self.row[None, 5:]
        self.control.requires_grad_(True)
        try:
            # Raw unedited logits isolate the gradient through the final block.
            _loss(self.system, inputs, targets, self.system.empty(1)).backward()
            self.assertTrue(self.control.edges.grad.isfinite().all())
            self.assertTrue(self.control.edges.grad.any())
            self.assertIsNone(self.control.modulation.grad)
            self.control.zero_grad(set_to_none=True)
            memory = _unroll(self.system, [trace])
            _loss(self.system, inputs, targets, memory).backward()
            self.assertTrue(self.control.modulation.grad.isfinite().all())
            for channel in self.control.modulation.grad.unbind(2):
                self.assertTrue(channel.any())
        finally:
            self.control.zero_grad(set_to_none=True)
            self.control.requires_grad_(False)

    def test_cold_start_sleep_updates_edges_and_modulation_only_during_sleep(self):
        self.control.edges.zero_()
        self.control.modulation.zero_()
        _, trace = _record(self.base, self.row, 4, [])
        self.assertFalse(trace[0][-1][..., 2].any())
        self.assertFalse(self.control.edges.any() or self.control.modulation.any())
        self.base.speech_sleep(["sea is green sky is blue"], length=6, batch=1)
        self.assertTrue(self.control.edges.any())
        self.assertTrue(self.control.modulation.any())
        self.assertFalse(any(p.requires_grad for p in self.core.parameters()))
