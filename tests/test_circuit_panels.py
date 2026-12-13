from dataclasses import replace
import unittest

import torch

from serna.circuit_baselines import predict
from serna.circuit_exam import local_table, trajectory
from serna.circuit_panels import HORIZONS, MAX_TRAIN, PAIRS, SEED, pack, panels, unpack
from serna.circuit_world import ACTIONS, BITS, FAMILIES, CircuitWorld


class CircuitPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = panels("cpu", worlds=1)
        cls.worlds = [CircuitWorld(family, SEED + i) for i, family in enumerate(FAMILIES)]
        cls.tables = torch.stack([world.table().T for world in cls.worlds])

    def test_queries_and_support_are_globally_disjoint_within_each_world(self):
        p = self.panel
        self.assertEqual(p.x.shape, (len(FAMILIES), ACTIONS, MAX_TRAIN, BITS))
        self.assertEqual(p.q.shape, (len(FAMILIES), ACTIONS, 2 * PAIRS, BITS))
        codes = torch.arange(1 << BITS)
        torch.testing.assert_close(pack(unpack(codes)), codes)
        for support, probes, starts in zip(pack(p.x), pack(p.q), pack(p.starts), strict=True):
            all_ids = torch.cat((support.flatten(), probes.flatten()))
            self.assertEqual(all_ids.unique().numel(), all_ids.numel())
            self.assertEqual(starts.unique().numel(), starts.numel())
            self.assertTrue(torch.isin(starts, probes).all())
            # Every adjacent pair in this world toggles the same single device.
            delta = probes[:, ::2] ^ probes[:, 1::2]
            self.assertEqual(delta.unique().numel(), 1)
            self.assertEqual(delta[0, 0].item().bit_count(), 1)
            self.assertFalse(torch.isin(support ^ delta[0, 0], probes).any())

    def test_paired_observations_drift_and_targets(self):
        p = self.panel
        support, probes = pack(p.x), pack(p.q)
        torch.testing.assert_close(pack(p.y), self.tables.gather(2, support))
        torch.testing.assert_close(pack(p.truth), self.tables.gather(2, probes))
        past = torch.stack([CircuitWorld(f, SEED + i + 100000).table().T
                            for i, f in enumerate(FAMILIES)])
        torch.testing.assert_close(pack(p.drift[:, :, :8]), past.gather(2, support[:, :, :8]))
        torch.testing.assert_close(p.drift[:, :, 8:], p.y[:, :, 8:16])
        self.assertTrue((p.noisy.abs() == 1).all())
        self.assertTrue((p.noisy != p.y).any() and (p.noisy == p.y).any())

    def test_variable_changes_use_new_circuits_and_keep_the_last_four_clean(self):
        extra = panels("cpu", worlds=1, offset=300, variable=True)
        self.assertFalse(torch.equal(extra.q, self.panel.q))
        self.assertTrue((extra.drift[:, :, :4] != extra.y[:, :, :4]).any())
        torch.testing.assert_close(extra.drift[:, :, -4:], extra.y[:, :, 12:16])
        twin = panels("cpu", worlds=1, offset=300)
        for field in ("x", "y", "q", "truth"):
            torch.testing.assert_close(getattr(twin, field), getattr(extra, field))
        self.assertFalse(torch.equal(extra.drift, twin.drift))

    def test_local_table_generalizes_to_disjoint_states_and_preserves_ties(self):
        # Train on even parity, test on odd. Each half contains all patterns
        # of any two inputs, including the unseen signed conjunction family.
        x = unpack(torch.arange(1 << BITS))
        even = (x > 0).sum(1).remainder(2) == 0
        x = x.unsqueeze(0).expand(len(self.worlds), -1, -1)
        y = unpack(self.tables[:, 0])
        weights = local_table(x[:, even], y[:, even])
        torch.testing.assert_close(predict(weights, x[:, ~even]), y[:, ~even])
        tied = local_table(x[:, :1].expand(-1, 2, -1), torch.cat((y[:, :1], -y[:, :1]), dim=1))
        torch.testing.assert_close(predict(tied, x[:, :8]), x[:, :8])

    def test_trajectory_matches_scalar_simulation_at_every_horizon(self):
        p = self.panel
        # Independent replay from the start, without using saved endpoints.
        for world, starts, routes, ends in zip(self.worlds, pack(p.starts), p.routes, p.ends, strict=True):
            for start, route, actual in zip(starts[:5], routes[:5], ends[:5], strict=True):
                expected = [world.rollout(int(start), route[:h].tolist()) for h in HORIZONS]
                self.assertEqual(actual.tolist(), expected)
        oracle = self.tables.flatten(0, 1)
        def baseline(current):
            return unpack(oracle.gather(1, pack(current)))
        hidden = replace(p, ends=torch.full_like(p.ends, -1), truth=torch.zeros_like(p.truth))
        torch.testing.assert_close(trajectory(hidden, baseline=baseline), p.ends)

    def test_matrix_trajectory_routes_each_path_through_its_own_world(self):
        p = self.panel
        # Construct known constant flips with a different address per world and button.
        n = len(self.worlds)
        bit = (torch.arange(n)[:, None] + torch.arange(ACTIONS)) % BITS
        weights = torch.zeros(n * ACTIONS, BITS, 1 + BITS + BITS * (BITS - 1) // 2)
        weights[torch.arange(len(weights)), bit.flatten(), 0] = 1
        current = pack(p.starts)
        expected = []
        for t, action in enumerate(p.routes.unbind(2), 1):
            current = current ^ (1 << bit.gather(1, action))
            if t in HORIZONS:
                expected.append(current)
        torch.testing.assert_close(trajectory(p, matrices=weights), torch.stack(expected, 2))
        with self.assertRaises(ValueError):
            trajectory(p)
        with self.assertRaises(ValueError):
            trajectory(p, matrices=weights, baseline=torch.clone)
