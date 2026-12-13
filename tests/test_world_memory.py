import unittest

import torch
from torch.nn import functional as F

from serna.world_memory import Memory, PlasticWriter, assimilate, bind, imagine, learn, read


class WorldMemoryTests(unittest.TestCase):
    @torch.no_grad()
    def test_predicted_state_is_needed_for_both_paths(self):
        # Orthogonal signed states keep both state and action meaningful under binding.
        states = torch.tensor([[[1, 1, 1, 1], [1, -1, 1, -1],
                                [1, 1, -1, -1], [1, -1, -1, 1]]], dtype=torch.float32) / 2
        memory = Memory.empty(states)
        for source, action, dest in ((0, 0, 1), (1, 0, 2), (1, 2, 3), (0, 2, 0)):
            key = bind(states[:, source], states[:, action])
            memory = learn("delta", memory, key, states[:, dest])
        start = states[:, [0, 0]]
        actions = states[:, [0, 0, 0, 2]].reshape(1, 2, 2, 4)
        _, predicted, work = imagine(memory, states, start, actions)
        _, reset_each_step, _ = imagine(memory, states, start, actions, recurrent=False)
        self.assertEqual(predicted.argmax(-1).tolist(), [[2, 3]])
        self.assertEqual(reset_each_step.argmax(-1).tolist(), [[1, 0]])
        self.assertTrue((predicted.amax(-1) > .99).all())
        self.assertEqual(work.tolist(), [[2, 2]])

    def test_delta_replaces_only_the_repeated_key(self):
        states = torch.eye(4)[None]
        empty = Memory.empty(states)
        first = learn("delta", empty, states[:, 0], states[:, 1])
        prior = learn("delta", first, states[:, 2], states[:, 0])
        revised = learn("delta", prior, states[:, 0], states[:, 3])
        added = learn("hebb", prior, states[:, 0], states[:, 3])
        torch.testing.assert_close(read(revised, states[:, [0, 2]]), states[:, [3, 0]])
        torch.testing.assert_close(read(added, states[:, :1]), states[:, [1]] + states[:, [3]])
        torch.testing.assert_close(read(prior, states[:, :1]), states[:, [1]])
        muted = learn("none", empty, states[:, 0], states[:, 1])
        self.assertFalse(muted.weights.any() or muted.trace.any())

    @torch.no_grad()
    def test_confident_and_unchanging_rows_stop_independently(self):
        states = torch.eye(4)[None]
        raw = states[:, [0, 1, 2]] * torch.tensor([1., 0., .2])[None, :, None]
        _, first, _ = assimilate(states, raw, 1)
        _, final, counts = assimilate(states, raw, 8)
        # Zero evidence should be uniform immediately, even if some
        # sensory vectors are much more similar than others.
        self.assertEqual(counts.tolist(), [[1, 1, 3]])
        skew = states.clone()
        skew[:,1] = skew[:,0]
        _, empty, steps = assimilate(skew, raw[:,1:2], 8)
        torch.testing.assert_close(empty, torch.full_like(empty,.25))
        self.assertEqual(steps.item(),1)
        torch.testing.assert_close(final[:, :2], first[:, :2], atol=0, rtol=0)
        self.assertLess(first[0, 2, 2].item(), .9)
        self.assertGreater(final[0, 2, 2].item(), .9)
        with self.assertRaises(ValueError):
            assimilate(states, raw, 0)

    def test_future_loss_trains_writer_but_fresh_memory_is_empty(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(31)
            writer = PlasticWriter(hidden=12)
            states = F.normalize(torch.randn(2, 5, 8), dim=-1)
        initial = memory = Memory.empty(states)
        action = torch.ones_like(states[:, 0])
        for i in range(3):
            memory = learn(writer, memory, bind(states[:, i], action), states[:, i+1])
        actions = action[:, None, None].expand(-1, 1, 2, -1)
        raw, p, _ = imagine(memory, states, states[:, :1], actions)
        self.assertTrue(raw.abs().sum() > 0)
        (-p[:, 0, 2].log().mean()).backward()
        for name, param in writer.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.abs().sum().item(), 0., name)
        for reset in (initial, Memory.empty(states)):
            self.assertFalse(reset.weights.any() or reset.trace.any())
            raw, p, _ = imagine(reset, states, states[:, :1], actions)
            torch.testing.assert_close(raw, torch.zeros_like(raw))
            torch.testing.assert_close(p, torch.full_like(p, .2))
