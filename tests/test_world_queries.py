from itertools import product
import unittest

import torch

from serna.latent_world import ACTIONS, SIZE
from serna.world_queries import lookup, queries, truth


class WorldQueryTests(unittest.TestCase):
    def test_full_enumeration_and_empty_sequence(self):
        for hops in (0, 1, 3):
            start, actions = queries(hops, "cpu")
            self.assertEqual(start.dtype, torch.long)
            self.assertEqual(actions.dtype, torch.long)
            self.assertEqual(actions.shape, (SIZE * ACTIONS ** hops, hops))
            expected = list(product(range(SIZE), *([range(ACTIONS)] * hops)))
            self.assertEqual(list(zip(start.tolist(), *actions.T.tolist())), expected)
        start, actions = queries(0, "cpu")
        table = torch.zeros(2, SIZE * ACTIONS, dtype=torch.long)
        seen = torch.zeros_like(table, dtype=torch.bool)
        target, covered = truth(table, seen, start, actions)
        self.assertTrue(covered.all())
        torch.testing.assert_close(target, start.expand(2, -1))
        torch.testing.assert_close(lookup(table, seen, start, actions), torch.eye(SIZE).expand(2, -1, -1))
        with self.assertRaises(ValueError):
            queries(-1, "cpu")

    def test_truth_matches_hand_rollout_and_tracks_partial_coverage(self):
        rng = torch.Generator().manual_seed(73)
        tables = torch.randint(SIZE, (3, SIZE * ACTIONS), generator=rng)
        seen = torch.rand(tables.shape, generator=rng) < .7
        seen[0] = True
        start, actions = queries(3, "cpu")
        target, covered = truth(tables, seen, start, actions)
        self.assertEqual(target.dtype, torch.long)
        self.assertEqual(covered.dtype, torch.bool)
        for b, (table, mask) in enumerate(zip(tables.tolist(), seen.tolist())):
            for q, (state, steps) in enumerate(zip(start.tolist(), actions.tolist())):
                known = True
                for step in steps:
                    edge = state * ACTIONS + step
                    known &= mask[edge]
                    state = table[edge]
                self.assertEqual(target[b, q].item(), state)
                self.assertEqual(covered[b, q].item(), known)
        probs = lookup(tables, seen, start, actions)
        self.assertEqual(probs.dtype, torch.float32)
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(target, dtype=torch.float32))
        torch.testing.assert_close(probs[covered], torch.eye(SIZE)[target[covered]])
        # Even invalid targets on unseen edges cannot affect predictions.
        hidden = tables.masked_fill(~seen, -999)
        torch.testing.assert_close(lookup(hidden, seen, start, actions), probs)

    def test_uncertainty_propagates_through_collisions_and_missing_edges(self):
        # First hop unknown. Of six equiprobable sources on hop two,
        # three lead to 2, two to 4, and one has no known destination.
        tables = torch.full((1, SIZE * ACTIONS), -1, dtype=torch.long)
        tables[0, 1::ACTIONS] = torch.tensor([2, 2, 2, 4, 4, -1])
        start = torch.tensor([0, 0])
        actions = torch.tensor([[0, 1], [0, 0]])
        probs = lookup(tables, tables >= 0, start, actions)
        expected = torch.tensor([0., 0., 3., 0., 2., 0.]) / 6 + 1 / 36
        torch.testing.assert_close(probs[0, 0], expected)
        torch.testing.assert_close(probs[0, 1], torch.full((SIZE,), 1 / SIZE))
