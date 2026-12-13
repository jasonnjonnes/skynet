"""Sparse cumulative accounting on actual regional GLU parameters."""
from dataclasses import replace
import json
import unittest

import torch

from serna.custom import CustomSerena, SerenaConfig
from serna.wide_ledger import PatchLedger
from serna.wide_plasticity import WidePatch, _layout, _rows


class WideLedgerTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(391)
            self.model = CustomSerena(SerenaConfig.tiny()).eval().requires_grad_(False)
        self.layout = _layout(self.model)
        self.ledger = PatchLedger()

    def proposal(self, *paths, amount=.0015):
        ids = torch.tensor(paths, dtype=torch.long)
        _, width, _, hidden = self.layout
        before = torch.stack(tuple(_rows(self.model, ids, width, hidden))).view(-1, 3, width)
        after = before.clone()
        after[:, :, 0] += amount
        return WidePatch(self.layout, ids, before, after, .002)

    def apply(self, *paths):
        patch = self.proposal(*paths)
        patch.apply(self.model)
        self.ledger.add(patch)
        return patch

    def test_overlap_cancellation_and_exact_restore(self):
        self.model.enable_batched()
        original = {k:v.clone() for k,v in self.model.state_dict().items()}
        first = self.apply((0, 0, 0), (1, self.layout[2], 1))
        self.apply((0, 0, 0))
        undo_second_path = WidePatch(self.layout, first.indices[1:], first.after[1:], first.before[1:], .002)
        undo_second_path.apply(self.model)
        self.ledger.add(undo_second_path)
        first.before.zero_()
        first.after.fill_(42)
        self.assertTrue(self.ledger.verify(self.model))
        result = self.ledger.report()
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["total_writes"], 12)
        self.assertEqual(result["unique_paths"], 2)
        self.assertEqual(result["net_weights"], 3)
        self.assertEqual(result["by_layer"], {"0":3, "1":0})
        self.assertEqual(result["by_region"]["language"], 3)
        self.assertEqual(result["by_region"]["memory"], 0)
        self.assertEqual(sum(result["by_region"].values()), 3)
        self.assertGreater(result["max_net_change"], .002)
        self.ledger.restore(self.model)
        self.assertEqual(self.ledger.report(), result)
        self.ledger.restore(self.model)
        self.assertTrue(self.ledger.verify(self.model))
        torch.testing.assert_close(self.model.state_dict(), original, rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            self.ledger.add(first)

    def test_stale_earliest_patch_cannot_partially_undo_a_later_write(self):
        self.model.bfloat16()
        self.apply((0, 0, 1))
        self.apply((1, 1, 0))
        self.model.blocks[0].skills[0][2].weight[1, 1] = 2.
        before = {k:v.clone() for k,v in self.model.state_dict().items()}
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.ledger.restore(self.model)
        torch.testing.assert_close(self.model.state_dict(), before, rtol=0, atol=0)

    def test_reject_broken_chain_layout_and_mutated_patch_atomically(self):
        self.assertEqual(self.ledger.report()["net_weights"], 0)
        bad_chain = self.proposal((0, 1, 1), (0, 0, 1))
        patch = self.apply((0, 0, 1))
        result = self.ledger.report()
        with self.assertRaisesRegex(ValueError, "Discontinuous"):
            self.ledger.add(bad_chain)
        with self.assertRaisesRegex(ValueError, "layout"):
            self.ledger.add(replace(patch, layout=(3, *self.layout[1:])))
        patch.after.fill_(10)
        with self.assertRaises(ValueError):
            self.ledger.add(patch)
        self.assertEqual(self.ledger.report(), result)
        self.ledger.restore(self.model)

    def test_cancel_all_and_empty(self):
        empty = PatchLedger()
        empty.restore(self.model)
        patch = self.apply((0, 1, 3))
        reverse = replace(patch, before=patch.after, after=patch.before)
        reverse.apply(self.model)
        self.ledger.add(reverse)
        result = self.ledger.report()
        self.assertEqual(result["net_weights"], 0)
        self.assertEqual(result["max_net_change"], 0.)
        self.assertEqual(result["total_writes"], 6)
        self.ledger.restore(self.model)
