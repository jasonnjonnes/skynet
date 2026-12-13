"""Direct differentiable access to token-level regional recruitment and messages."""
from dataclasses import replace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from serna.custom import CustomSerena, Event, N, SerenaConfig


class _Control(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.links = nn.Parameter(.02 * torch.randn(N * groups, N * groups))

    def initial_links(self, batch_size):
        return self.links[None].expand(batch_size, -1, -1)


class GroupSignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(812)
            self.core = CustomSerena(SerenaConfig.tiny()).eval()
            self.core.group_paths = True
            self.core.native_writer = nn.Module()
            self.control = _Control(self.core.config.skills)
            self.core.native_writer.group_control = self.control
        self.ids = torch.tensor([[1, 7, 3], [6, 9, 4]])
        self.events = torch.full((2,), Event.SPEECH)

    def test_recruitment_and_actual_input_before_layer_average(self):
        state = self.core.initial_state(2)
        step = self.core.observe(self.ids, self.events, state)
        first, second, received = step.group_signals()
        for signal in (first, second, received):
            self.assertEqual(signal.shape, (2, 3, N, self.core.config.skills))
            self.assertEqual(signal.dtype, torch.float32)
            self.assertTrue(signal.requires_grad)
        a, b = step.activity.unbind(3)
        torch.testing.assert_close(first, a.mean(2))
        torch.testing.assert_close(second, b.mean(2))
        drives = []
        for layer in a.unbind(2):
            sources = F.normalize(layer.flatten(-2), dim=-1, eps=1.)
            drive = .1 * ((sources @ state.pathways.mT) / .25).tanh()
            drives.append(drive.reshape_as(layer))
        torch.testing.assert_close(received, torch.stack(drives).mean(0), atol=0, rtol=0)
        self.assertTrue(received.any())
        self.assertFalse(state.path_trace.any())
        # The adapter can learn from the captured drive and backpropagate to
        # both the active groups and the persistent pathway initializer.
        adapter = nn.Linear(3, 1, bias=False)
        output = adapter(torch.stack((first, second, received), dim=-1))
        output.square().mean().backward()
        for parameter in (self.control.links, self.core.blocks[0].dendrites, adapter.weight):
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertTrue(parameter.grad.any())

    @torch.no_grad()
    def test_stream_isolation_disabled_controls_and_replay(self):
        state = self.core.initial_state(2)
        original = self.control.links.clone()
        state.pathways[0].zero_()
        self.assertTrue(torch.equal(state.pathways[1], original))
        self.assertTrue(torch.equal(self.control.links, original))
        active = self.core.observe(self.ids, self.events, state)
        first, second, received = active.group_signals()
        self.assertFalse(received[0].any())
        self.assertTrue(received[1].any())
        for options in (dict(communicate=False), dict(replay=active.activity)):
            muted = self.core.observe(self.ids, self.events, state, **options)
            self.assertFalse(muted.group_signals()[2].any())
        self.core.group_paths = False
        off = self.core.initial_state(2)
        self.assertFalse(hasattr(off, "pathways"))
        signals = self.core.observe(self.ids, self.events, off).group_signals()
        self.assertFalse(signals[2].any())
        torch.testing.assert_close(signals[0][0], first[0])
        torch.testing.assert_close(signals[1][0], second[0])

    @torch.no_grad()
    def test_masking_and_token_causality(self):
        state = self.core.initial_state(2)
        silenced = torch.zeros(N, self.core.config.skills, dtype=torch.bool)
        silenced[2, 1] = True
        valid = torch.tensor([[True, True, True], [True, True, False]])
        options = dict(valid=valid, silenced=silenced)
        a = self.core.observe(self.ids, self.events, state, **options)
        other = self.ids.clone()
        other[:, -1] += 3
        b = self.core.observe(other, self.events, state, **options)
        for x, y in zip(a.group_signals(), b.group_signals(), strict=True):
            self.assertFalse(x[:, :, 2, 1].any())
            self.assertFalse(x[1, 2].any())
            self.assertTrue(x[:, :2].any())
            torch.testing.assert_close(x[:, :2], y[:, :2], atol=2e-6, rtol=1.e-5)

    @torch.no_grad()
    def test_production_group_layout_without_a_large_checkpoint(self):
        # Exercise all 16 layers, 6 regions and 8 groups with small channels.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(74)
            config = replace(SerenaConfig.tiny(), layers=16, skills=8, skill_width=8)
            core = CustomSerena(config).eval()
            core.group_paths = True
            core.enable_batched()
        state = core.initial_state(2)
        self.assertEqual(state.pathways.shape, (2, 48, 48))
        self.assertFalse(state.pathways.any())
        state.pathways[:, 27, :8] = .02
        step = core.observe(self.ids, self.events, state)
        for signal in step.group_signals():
            self.assertEqual(signal.shape, (2, 3, N, 8))
        received = step.group_signals()[2].flatten(-2)
        self.assertTrue(received[:, :, 27].any())
        self.assertFalse(received[:, :, :27].any() or received[:, :, 28:].any())
