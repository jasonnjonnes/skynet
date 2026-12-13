import copy
import unittest

import torch
from torch.nn import functional as F

from serna.custom import CustomSerena, Event, REGIONS, SerenaConfig
from serna.subconscious_bridge import RegionalBridge, capture_mixed


class RegionalBridgeTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            self.model = CustomSerena(SerenaConfig.tiny()).eval().requires_grad_(False)
        self.bridge = RegionalBridge.from_model(self.model, inputs=4, outputs=3)
        self.ids = torch.tensor([[1, 11, 6], [1, 7, 15]])
        self.event = torch.full((2,), Event.SPEECH)
        self.state = self.model.initial_state(2)
        self.layer = len(self.model.blocks) - 1

    def test_bases_and_region_local_matrix_orientation(self):
        bridge = self.bridge
        duplicate = RegionalBridge(self.model.config.width, inputs=4, outputs=3)
        self.assertEqual(set(bridge.state_dict()), {"input_basis", "output_basis"})
        self.assertFalse(list(bridge.parameters()))
        for name, basis in bridge.named_buffers():
            self.assertTrue(torch.equal(basis, getattr(duplicate, name)))
            eye = torch.eye(basis.size(-1)).expand(len(REGIONS), -1, -1)
            torch.testing.assert_close(basis.mT @ basis, eye)
        _, mixed = capture_mixed(self.model, self.ids, self.event, self.state)
        matrices = torch.zeros(2, len(REGIONS), 3, 4)
        target = REGIONS.index("memory")
        matrices[:, target, 2, 1] = 2.
        adapter, scale = bridge.core_edits(matrices, self.layer, torch.tensor(.5, dtype=torch.float64))[self.layer]
        self.assertEqual((scale.shape, scale.dtype), ((2,), torch.float64))
        residual = adapter(mixed)
        expected = torch.zeros(2, 3, len(REGIONS), 3)
        expected[:, :, target, 2] = 2 * bridge.features(mixed)[:, :, target, 1]
        torch.testing.assert_close(bridge.decode(residual), expected)
        self.assertTrue(residual.abs().sum() > 0)
        for i, region in enumerate(residual.chunk(len(REGIONS), -1)):
            if i != target:
                self.assertEqual(region.count_nonzero().item(), 0)

    def test_capture_removes_hook_even_if_observation_fails(self):
        output = self.model.blocks[0].output
        hooks = len(output._forward_pre_hooks)
        seen = []
        handle = output.register_forward_hook(lambda _, args, result: seen.append(args[0]))
        try:
            step, mixed = capture_mixed(self.model, self.ids, self.event, self.state, layer=0)
        finally:
            handle.remove()
        self.assertEqual(len(output._forward_pre_hooks), hooks)
        self.assertTrue(torch.equal(mixed, seen[0]))
        self.assertNotEqual(mixed.data_ptr(), seen[0].data_ptr())
        self.assertEqual(mixed.shape, step.hidden.shape)
        with self.assertRaises(ValueError):
            capture_mixed(self.model, self.ids, self.event[:1], self.state, layer=0)
        self.assertEqual(len(output._forward_pre_hooks), hooks)

    def test_learner_gradients_real_edit_and_exact_undo(self):
        model = self.model
        original = copy.deepcopy(model)
        prior = model.observe(self.ids, self.event, self.state).state
        snapshot = prior.snapshot()
        reference = original.observe(self.ids, self.event, original.restore(snapshot))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(23)
            learner = torch.nn.Linear(model.config.subconscious_width, len(REGIONS)*3*4)
        matrices = learner(prior.subconscious).reshape(2, len(REGIONS), 3, 4)
        matrices.retain_grad()
        gates = torch.tensor([.8, 0.], requires_grad=True)
        edits = self.bridge.core_edits(matrices, self.layer, gates)
        candidate = model.observe(self.ids, self.event, prior, core_edits=edits)
        self.assertFalse(torch.equal(candidate.hidden[0], reference.hidden[0]))
        self.assertTrue(torch.equal(candidate.hidden[1], reference.hidden[1]))
        loss = F.cross_entropy(model.speech_logits(candidate.hidden[:, -1]), self.ids[:, 1])
        loss.backward()
        for tensor in (learner.weight, matrices, gates):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0.)
        self.assertEqual(matrices.grad[1].count_nonzero().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        torch.testing.assert_close(model.state_dict(), original.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(vars(prior), vars(model.restore(snapshot)), atol=0, rtol=0)
        # Roll back the trial state, including the candidate's memory write.
        for inactive in (None, self.bridge.core_edits(matrices.detach(), self.layer, 0.)):
            restored = model.observe(self.ids, self.event, model.restore(snapshot), core_edits=inactive)
            self.assertTrue(torch.equal(restored.hidden, reference.hidden))
            self.assertTrue(torch.equal(restored.action_logits, reference.action_logits))
            torch.testing.assert_close(vars(restored.state), vars(reference.state), atol=0, rtol=0)

    def test_rejects_malformed_proposals(self):
        with self.assertRaises(ValueError):
            RegionalBridge(48, inputs=9)
        with self.assertRaises(ValueError):
            self.bridge.core_edits(torch.zeros(2, 6, 4, 3), self.layer)
        with self.assertRaises(ValueError):
            self.bridge.core_edits(torch.zeros(2, 6, 3, 4), self.layer, torch.ones(2, 1))
