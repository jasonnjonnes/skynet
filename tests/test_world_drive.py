from dataclasses import replace
import unittest

import torch

from serna.subconscious import Subconscious
from serna.world_drive import WorldDrive


class WorldDriveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(473)
            self.writer = Subconscious()
            self.drive = WorldDrive()
            self.cues = torch.randn(3, 4, 9)
            self.observation = torch.randn(3, 9)
            self.target = torch.sign(torch.randn(3, 5))
        self.empty = self.writer.empty(3, 5, 9)

    def test_choice_is_local_to_state_and_permutation_equivariant(self):
        state, _ = self.writer.observe(self.empty, self.observation, self.target)
        old = [x.clone() for x in state.tensors()]
        logits, gains = self.drive(state, self.cues)
        self.assertEqual(logits.shape, (3, 5))
        self.assertEqual(gains.shape, (3, 4))
        self.assertTrue(torch.equal(logits[:, -1], torch.zeros(3)))
        order = torch.tensor([2, 3, 0, 1])
        reordered = self.drive(state, self.cues[:, order])[1]
        torch.testing.assert_close(reordered, gains[:, order])
        replaced = self.cues.clone()
        replaced[1:] *= -1
        torch.testing.assert_close(self.drive(state, replaced)[0][0], logits[0])
        torch.testing.assert_close(tuple(old), state.tensors(), rtol=0, atol=0)
        # No memory survives in the policy when the writer is reset.
        reset = self.drive(self.empty, self.cues)[1]
        torch.testing.assert_close(reset, reset[:, :1].expand_as(gains))
        self.assertFalse(torch.allclose(reset, gains))

    def test_only_active_observations_supply_credit(self):
        gains = torch.zeros((3, 4), requires_grad=True)
        before = torch.zeros(3, requires_grad=True)
        after = torch.tensor([.02, .0, torch.nan], requires_grad=True)
        choice = torch.tensor([1, 2, 4])
        loss = self.drive.loss(gains, choice, before, after, cost=.01)
        loss.backward()
        self.assertAlmostEqual(float(loss.detach()), .04, places=6)
        self.assertEqual(int(gains.grad.count_nonzero()), 2)
        self.assertLess(float(gains.grad[0, 1]), 0)
        self.assertGreater(float(gains.grad[1, 2]), 0)
        self.assertIsNone(before.grad)
        self.assertIsNone(after.grad)
        stopped = self.drive.loss(gains, choice.fill_(4), before, after)
        self.assertEqual(float(stopped.detach()), 0.)

    def test_drive_gradients_cannot_change_writer_or_cues(self):
        state, _ = self.writer(self.empty, self.observation, self.target)
        cues = self.cues.requires_grad_(True)
        _, gains = self.drive(state, cues)
        self.drive.loss(gains, torch.arange(3), torch.zeros(3), torch.ones(3)).backward()
        self.assertTrue(any(p.grad.count_nonzero() for p in self.drive.parameters()))
        self.assertTrue(all(p.grad is None for p in self.writer.parameters()))
        self.assertIsNone(cues.grad)

    def test_cost_and_unpredictable_rewards_can_favor_stopping(self):
        # A synthetic bandit, for checking credit assignment only. Both cues
        # have uncertain current outcomes, but just one improves the probes.
        empty = self.writer.empty(4, 2, 2)
        trace = torch.zeros_like(empty.trace)
        trace[:, :, 0] = 1.
        state = replace(empty, trace=trace)
        options = torch.eye(2).expand(4, -1, -1)
        choices = torch.tensor([0, 0, 1, 1])
        after = torch.tensor([.04, -.04, .04, .04])
        opt = torch.optim.Adam(self.drive.parameters(), lr=.02)
        for _ in range(65):
            _, gains = self.drive(state, options, cost=.01)
            loss = self.drive.loss(gains, choices, torch.zeros(4), after, cost=.01)
            opt.zero_grad()
            loss.backward()
            opt.step()
        both = self.drive(state, options, cost=.01)[0]
        self.assertTrue((both.argmax(1) == 1).all())
        noise_only = self.drive(state, options[:, :1], cost=.01)[0]
        self.assertTrue((noise_only.argmax(1) == 1).all())
        costly = self.drive(state, options, cost=.08)[0]
        self.assertTrue((costly.argmax(1) == 2).all())

    def test_shape_and_cost_checks(self):
        with self.assertRaises(ValueError):
            self.drive(self.empty, self.cues[:, 0])
        with self.assertRaises(ValueError):
            self.drive(self.empty, self.cues, cost=-.01)
        with self.assertRaises(ValueError):
            self.drive.loss(torch.zeros(3, 4), torch.arange(3), torch.zeros(3), torch.ones(3, 1))


if __name__ == "__main__":
    unittest.main()
