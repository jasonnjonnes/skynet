import unittest

import torch
from torch.nn import functional as F

from serna.core_consolidation import CorePatch, propose_core
from serna.custom import CustomSerena, REGIONS, SerenaConfig
from serna.group_consolidation import propose_groups
from serna.subconscious import Subconscious
from serna.subconscious_regional import RegionalLearner


class GroupConsolidationTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(614)
            self.model = CustomSerena(SerenaConfig.tiny()).eval().requires_grad_(False)
            self.system = RegionalLearner(self.model, Subconscious(), layer=0, inputs=3, outputs=3)
        self.weight = self.model.blocks[0].output.weight
        self.memory = self.system.empty(1)
        self.memory.fast.fill_(float("nan"))  # The proposal must use only slow weights.
        self.inputs = torch.tensor([0, 1, 0, 2, 0, 1, 0, 1])
        self.outputs = torch.tensor([1, 0, 1, 0, 2, 0, 1, 1])
        bridge = self.system.bridge
        for basis, labels in ((bridge.input_basis, self.inputs), (bridge.output_basis, self.outputs)):
            assignment = F.normalize(F.one_hot(labels, 3).float(), dim=0)
            basis.copy_(assignment.expand_as(basis))

    def test_ranks_whole_connections_even_when_singleton_has_larger_individual_change(self):
        self.memory.slow[:, 1, 0] = -.006  # 4 x 4, strongest coefficient
        self.memory.slow[:, 0, 1] = .005   # 3 x 3
        self.memory.slow[:, 2, 2] = .004   # 1 x 1, strongest individual change
        old = self.weight.clone()
        patch = propose_groups(self.system, self.memory, "memory", blocks_per_region=1)
        self.assertIsInstance(patch, CorePatch)
        self.assertEqual(patch.size, 16)
        expected = {(8+r, 8+c) for r in range(8) for c in range(8)
                    if self.outputs[r] == 1 and self.inputs[c] == 0}
        self.assertEqual(set(zip(patch.rows.tolist(), patch.cols.tolist())), expected)
        torch.testing.assert_close(patch.after-patch.before, torch.full((16,), -.006*.25/4), atol=1e-8, rtol=0)
        larger = propose_groups(self.system, self.memory, ("memory", "reasoning"))
        self.assertEqual(larger.size, 2*(16+9))
        self.assertTrue(torch.equal(larger.rows[:16], patch.rows))
        self.assertTrue(torch.equal(larger.cols[:16], patch.cols))
        self.assertTrue(torch.equal(larger.rows // 8, larger.cols // 8))
        self.assertEqual(set((larger.rows // 8).tolist()), {1, 2})
        self.assertTrue(torch.equal(old, self.weight))
        with self.assertRaisesRegex(RuntimeError, "reject"):
            with larger.preview(self.model):
                self.assertEqual(int((old != self.weight).sum()), larger.size)
                raise RuntimeError("reject")
        self.assertTrue(torch.equal(old, self.weight))

    def test_all_groups_match_live_signed_adapter_and_scalar_patch(self):
        self.system.bridge.input_basis[:, ::2].neg_()
        self.system.bridge.output_basis[:, 1::2].neg_()
        self.memory.slow[0] = torch.arange(1, 10).view(3, 3) * .0004
        patch = propose_groups(self.system, self.memory, "language", blocks_per_region=9)
        full = propose_core(self.system, self.memory, "language", per_region=64)
        self.assertEqual(patch.size, 64)
        old = self.weight.clone()
        adapter, scale = self.system.edits(self.memory.reset_to_slow())[0]
        mixed = torch.randn(1, 7, self.weight.size(0), generator=torch.Generator().manual_seed(18))
        with patch.preview(self.model):
            proposed = self.weight.clone()
            torch.testing.assert_close(F.linear(mixed, self.weight-old), adapter(mixed)*scale[0],
                                       atol=1e-7, rtol=0)
        full.apply(self.model)
        self.assertTrue(torch.equal(proposed, self.weight))
        full.undo(self.model)
        self.assertTrue(torch.equal(old, self.weight))

    def test_bfloat16_bound_omits_rounded_values_without_replacing_the_group(self):
        self.model.bfloat16()
        self.weight.fill_(1.)
        self.weight[0, 0] = .25
        self.weight[0, 2] = 0.
        self.weight[4, 3] = 0.  # Representable singleton in an unselected block.
        self.memory.slow[0, 1, 0] = 20
        self.memory.slow[0, 2, 2] = 10
        patch = propose_groups(self.system, self.memory, "language", blocks_per_region=1)
        self.assertEqual(set(zip(patch.rows.tolist(), patch.cols.tolist())), {(0, 0), (0, 2)})
        self.assertTrue(((patch.after.double()-patch.before.double()).abs() <= .002).all())
        self.weight[0, [0, 2]] = 1.
        self.assertEqual(propose_groups(self.system, self.memory, "language", blocks_per_region=1).size, 0)

    def test_norm_includes_unselected_coefficients_before_custom_clipping(self):
        self.weight.zero_()
        axis = self.system.bridge.output_basis[0, :, 1]
        axis[0] = .01
        axis[2:] *= ((1 - .01**2) / .75)**.5
        self.memory.slow[0, 1, 0] = 4.
        self.memory.slow[0, 2, 2] = 3.
        patch = propose_groups(self.system, self.memory, "language", blocks_per_region=1, max_change=.0015)
        self.assertEqual(patch.size, 16)
        # The norm is five, not four. The small loading remains below the clip.
        low = patch.after[patch.rows == 0]
        torch.testing.assert_close(low, torch.full((4,), .25 * (4/5) * .01 * .5), rtol=1e-6, atol=0)
        self.assertTrue((patch.after.double() <= .0015).all())
        self.assertTrue((patch.after[patch.rows != 0] > .00149).all())

    def test_validation_and_zero_proposals(self):
        self.assertEqual(propose_groups(self.system, self.memory, "prediction").size, 0)
        for names in ((), "monitor", "subconscious", ("memory", "memory")):
            with self.assertRaises(ValueError):
                propose_groups(self.system, self.memory, names)
        for kwargs in ({"blocks_per_region": 0}, {"blocks_per_region": True}, {"max_change": .003}):
            with self.assertRaises(ValueError):
                propose_groups(self.system, self.memory, "prediction", **kwargs)
        with self.assertRaises(ValueError):
            propose_groups(self.system, self.system.empty(2), "language")
        for basis in (self.system.bridge.input_basis, self.system.bridge.output_basis):
            original = basis[0].clone()
            for value in (1., 0., float("nan")):
                basis[0, 0].fill_(value)
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    propose_groups(self.system, self.memory, "language")
                basis[0].copy_(original)
