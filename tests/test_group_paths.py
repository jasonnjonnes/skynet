"""Causal, signed, state-local communication between regional neuron groups."""
from dataclasses import replace
from pathlib import Path
import unittest

import torch

from serna.custom import CustomSerena, Event, GroupState, N, SerenaConfig
from serna.experience import _stack
from serna.studio_regional import RegionalChat
from serna.transfer_panels import panel
from serna.world_value import fork
from tests.test_base import tiny_base


class GroupPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(37)
            model = CustomSerena(SerenaConfig.tiny()).attach_verifier(hybrid=True)
            self.core = model.eval().requires_grad_(False)
        self.ids = torch.tensor([[1, 9, 5, 6]])
        self.event = torch.tensor([Event.SPEECH])

    def test_neutral_initialization_legacy_state_and_snapshots(self):
        core = self.core
        old = core.initial_state(1)
        old_keys = set(core.state_dict())
        baseline = core.observe(self.ids, self.event, old)
        old_blob = old.snapshot()
        core.group_paths = True
        state = core.initial_state(1)
        self.assertIsInstance(state, GroupState)
        self.assertEqual(old_keys, set(core.state_dict()))
        self.assertEqual(state.pathways.shape, (1, 18, 18))
        first = core.observe(self.ids, self.event, state)
        torch.testing.assert_close(first.hidden, baseline.hidden, rtol=0, atol=0)
        self.assertTrue(first.state.path_trace.any())
        self.assertFalse(first.state.pathways.any())
        kept = core.apply_feedback(first.state, [1.])
        self.assertTrue(kept.pathways.any())
        self.assertFalse(kept.path_trace.any())
        self.assertTrue(torch.equal(kept.pathways, core.apply_feedback(kept, [1.]).pathways))
        restored = core.restore(kept.snapshot())
        torch.testing.assert_close(vars(kept), vars(restored), rtol=0, atol=0)
        torch.testing.assert_close(vars(restored.repeat_pairs()), vars(_stack([restored, restored])))
        with self.assertRaises(ValueError):
            core.restore(old_blob)
        core.group_paths = False
        self.assertFalse(hasattr(core.restore(old_blob), "pathways"))
        with self.assertRaises(ValueError):
            core.restore(kept.snapshot())

    def test_targets_and_timing_are_preserved(self):
        self.core.group_paths = True
        state = self.core.initial_state(1)
        step = self.core.observe(self.ids, self.event, state)
        change = torch.zeros_like(step.activity)
        # One originating group. Its own neighbours stay local to the region.
        change[:, 0, :, :, 1, 2] = 1.
        change[:, 0, :, 1, 1, 0] = 1.
        change[:, 0, :, 1, 2, 1] = 1.
        change[:, 0, :, 1, 3, 2] = 1.
        # A later active pairing cannot receive the earlier credit.
        change[:, 2, :, :, 5, 1] = 1.
        change[:, 2, :, 1, 2, 1] = 1.
        step.activity = change
        signed = torch.zeros(1, 4, N)
        signed[0, 0, 1:4] = torch.tensor([1., 1., -1.])
        result = self.core.event_feedback(state, step, signed)
        g = self.core.config.skills
        self.assertEqual(int(result.pathways.count_nonzero()), 2)
        self.assertGreater(result.pathways[0, 2*g + 1, g + 2], 0)
        self.assertLess(result.pathways[0, 3*g + 2, g + 2], 0)
        self.assertTrue(result.path_trace[0, 2*g + 1, 5*g + 1])
        self.assertFalse(state.pathways.any())
        reverse = self.core.event_feedback(state, step, -signed)
        torch.testing.assert_close(reverse.pathways, -result.pathways)
        self.assertLessEqual(float(result.pathways.abs().max()), .25)

    def test_only_an_active_path_changes_the_second_exchange(self):
        core = self.core
        core.group_paths = True
        prior = core.initial_state(1)
        step = core.observe(self.ids, self.event, prior)
        active = core.event_feedback(prior, step, torch.ones(1, 4))
        blank = replace(active, pathways=torch.zeros_like(active.pathways))
        on = core.observe(self.ids, self.event, active)
        off = core.observe(self.ids, self.event, blank)
        torch.testing.assert_close(on.activity[:, :, 0, 0], off.activity[:, :, 0, 0])
        self.assertFalse(torch.equal(on.activity[:, :, 0, 1], off.activity[:, :, 0, 1]))
        self.assertFalse(torch.allclose(on.hidden, off.hidden))
        for extra in (dict(communicate=False), dict(replay=on.activity)):
            isolated = core.observe(self.ids, self.event, active, **extra)
            control = core.observe(self.ids, self.event, blank, **extra)
            torch.testing.assert_close(isolated.hidden, control.hidden)
        other = self.ids.clone()
        other[:, -1] = 7
        later = core.observe(other, self.event, active)
        torch.testing.assert_close(on.hidden[:, :-1], later.hidden[:, :-1], rtol=1e-5, atol=2e-6)
        core.group_paths = False
        torch.testing.assert_close(core.observe(self.ids, self.event, active).hidden, off.hidden)

    def test_studio_reset_and_world_counterfactuals(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(387)
            base = tiny_base(Path("."))
            base.upgrade_writer()
            base.upgrade_plasticity()
            base.core.group_paths = True
        chat = RegionalChat(base)
        _, live = chat.complete("sky is blue", None, max_tokens=0)
        self.assertTrue(live.native.pathways.any())
        resumed = chat.restore(chat.snapshot(live))
        torch.testing.assert_close(live.tensors(), resumed.tensors(), rtol=0, atol=0)
        new = chat.resume(None, chat.consolidated(live))
        self.assertFalse(new.native.pathways.any())
        self.assertFalse(new.native.path_trace.any())
        x = torch.ones((1, 2, base.net.bits))
        state, _ = base.net.observe(base.net.empty(1), x, -x, base.table)
        self.assertTrue(state.native.pathways.any())
        branch = fork(state, torch.tensor([0, 0]))
        self.assertTrue(torch.equal(state.native.pathways[0], branch.native.pathways[1]))
        branch.native.pathways.zero_()
        self.assertTrue(state.native.pathways.any())

    @torch.no_grad()
    def test_carried_pathways_affect_next_forecast_with_identical_roles(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1827)
            base = tiny_base(Path("."))
            base.upgrade_writer()
            base.upgrade_plasticity()
            base.enable_transfer()
        net = base.net
        cases = panel(753, 5, bits=net.bits, exam=True)

        def advance(state, x, y):
            return net.observe(state, x[:5], y[:5], base.table)[0]

        source = advance(net.empty(5), cases.source_x, cases.source_y)
        active = net.transfer_from(source)
        blocked = replace(active, binding=replace(active.binding,
                                                  links=torch.zeros_like(active.binding.links)))
        self.assertFalse(active.native.pathways.any())
        first = cases.target_x[:, :8], cases.target_y[:, :8]
        active, blocked = advance(active, *first), advance(blocked, *first)
        # The first observations establish a binding. Transferred links
        # cannot affect the experience that determined their admission.
        self.assertTrue(torch.equal(active.native.recurrence, blocked.native.recurrence))
        self.assertFalse(torch.equal(active.native.pathways, blocked.native.pathways))
        later = cases.target_x[:, 8:12], cases.target_y[:, 8:12]
        active, blocked = advance(active, *later), advance(blocked, *later)
        self.assertFalse(torch.equal(active.native.recurrence, blocked.native.recurrence))
        def read(state):
            return net.predict(state, cases.queries[:5], base.table)
        self.assertGreater(float((read(active) - read(blocked)).abs().max()), 1e-7)
