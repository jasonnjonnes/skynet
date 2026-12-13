import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from serna.core_consolidation import CorePatch, propose_core
from serna.custom import CustomSerena, REGIONS, SerenaConfig
from serna.subconscious import Subconscious
from serna.subconscious_regional import RegionalLearner


class CoreConsolidationTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(761)
            self.model = CustomSerena(SerenaConfig.tiny()).eval().requires_grad_(False)
            self.system = RegionalLearner(self.model, Subconscious(), layer=0, inputs=4, outputs=3)
            self.memory = self.system.empty(1)
            self.memory.slow.normal_(0, .001)
            self.memory.fast.fill_(2.)
        self.weight = self.model.blocks[0].output.weight
        self.d = self.weight.size(0) // len(REGIONS)

    def test_matches_real_slow_adapter_and_restores_on_error(self):
        original = self.weight.clone()
        names = ("language", "reasoning")
        patch = propose_core(self.system, self.memory, names)
        self.assertEqual(patch.layer, 0)
        self.assertGreater(patch.size, 0)
        self.assertTrue(torch.equal(self.weight, original))
        self.memory.fast.fill_(float("nan"))
        adapter, scale = self.system.edits(self.memory.reset_to_slow())[0]
        mixed = torch.randn(1, 6, self.weight.size(0))
        expected = (adapter(mixed) * scale[0]).unflatten(-1, (len(REGIONS), self.d))
        for region, name in enumerate(REGIONS):
            if name not in names:
                expected[:, :, region] = 0.
        with self.assertRaisesRegex(RuntimeError, "trial failed"):
            with patch.preview(self.model):
                self.assertFalse(torch.is_grad_enabled())
                actual = torch.nn.functional.linear(mixed, self.weight - original)
                torch.testing.assert_close(actual, expected.flatten(-2), atol=3e-7, rtol=0)
                self.assertFalse(self.weight.requires_grad)
                patch.rows.fill_(0)  # Mutable external references must not redirect rollback.
                raise RuntimeError("trial failed")
        self.assertTrue(torch.equal(self.weight, original))

    def test_budget_norm_bound_and_region_mask(self):
        self.memory.slow.mul_(1000)
        patch = propose_core(self.system, self.memory, ["memory", "prediction"], per_region=7)
        self.assertEqual(patch.size, 14)
        self.assertEqual((patch.rows // self.d).tolist(), [1]*7 + [3]*7)
        self.assertTrue(torch.equal(patch.rows // self.d, patch.cols // self.d))
        self.assertTrue(((patch.after.double() - patch.before.double()).abs() <= .002).all())
        smaller = propose_core(self.system, self.memory, "memory", per_region=3)
        self.assertTrue(torch.equal(smaller.rows, patch.rows[:3]))
        self.assertTrue(torch.equal(smaller.cols, patch.cols[:3]))
        # Scaling beyond the norm cutoff cannot increase the residual.
        self.memory.slow.mul_(4)
        again = propose_core(self.system, self.memory, "memory", per_region=3)
        self.assertTrue(torch.equal(again.after, smaller.after))

    def test_bfloat16_rounding_is_bounded_and_ineffective_updates_are_omitted(self):
        self.model.bfloat16()
        self.weight[:self.d, :self.d].fill_(1.)
        self.weight[0, :4] = torch.tensor([1., .5, .25, 0.])
        bridge = self.system.bridge
        bridge.input_basis[0] = torch.eye(self.d, 4)
        bridge.output_basis[0] = torch.eye(self.d, 3)
        self.memory.slow.zero_()
        self.memory.slow[0, 0, :].fill_(1.)
        patch = propose_core(self.system, self.memory, "language")
        self.assertEqual(sorted(patch.cols.tolist()), [2, 3])
        self.assertEqual(patch.after.dtype, torch.bfloat16)
        self.assertTrue(((patch.after.double() - patch.before.double()).abs() <= .002).all())
        original = self.weight.clone()
        patch.apply(self.model)
        self.assertEqual(int((self.weight != original).sum()), 2)
        patch.undo(self.model)
        self.assertTrue(torch.equal(self.weight, original))

    def test_stale_apply_and_undo_fail_atomically(self):
        patch = propose_core(self.system, self.memory, "prediction", per_region=6)
        patch.apply(self.model)
        applied = self.weight.clone()
        with self.assertRaisesRegex(ValueError, "Stale"):
            patch.apply(self.model)
        self.assertTrue(torch.equal(self.weight, applied))
        self.weight[patch.rows[-1], patch.cols[-1]] = 9
        newer = self.weight.clone()
        with self.assertRaisesRegex(ValueError, "Stale"):
            patch.undo(self.model)
        self.assertTrue(torch.equal(self.weight, newer))
        self.model.bfloat16()
        with self.assertRaisesRegex(ValueError, "dtype"):
            patch.apply(self.model)

    def test_invalid_sources_and_idle_memory(self):
        for names in ((), ("monitor",), ("subconscious",), ("memory", "memory"), "other"):
            with self.assertRaises(ValueError):
                propose_core(self.system, self.memory, names)
        with self.assertRaises(ValueError):
            propose_core(self.system, self.system.empty(2), "language")
        for options in ({"max_change": float("nan")}, {"max_change": .1}, {"per_region": 0}):
            with self.assertRaises(ValueError):
                propose_core(self.system, self.memory, "language", **options)
        self.memory.slow[0, 0, 0] = float("inf")
        with self.assertRaises(ValueError):
            propose_core(self.system, self.memory, "language")
        self.memory.slow.zero_()
        self.assertEqual(propose_core(self.system, self.memory, "language").size, 0)

    def test_exclusive_roundtrip_and_malformed_files(self):
        patch = propose_core(self.system, self.memory, "language", per_region=5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "patch.safetensors"
            patch.save(path)
            with self.assertRaises(FileExistsError):
                patch.save(path)
            loaded = CorePatch.load(path)
            self.assertEqual(patch.size, loaded.size)
            loaded.apply(self.model)
            patch.undo(self.model)
            data = load_file(path)
            invalid = Path(directory) / "invalid.safetensors"
            for override in (
                dict(rows=data["rows"] + self.d),
                dict(rows=data["rows"] + self.d * 4, cols=data["cols"] + self.d * 4),
                dict(after=data["before"] + 1), dict(after=data["after"] * torch.nan),
                dict(max_change=torch.tensor(.01, dtype=torch.float64)),
                dict(version=torch.tensor(2)),
                dict(cols=data["cols"].float()),
                dict(rows=data["rows"] * 0, cols=data["cols"] * 0),
            ):
                save_file({**data, **override}, invalid)
                with self.assertRaises(ValueError):
                    CorePatch.load(invalid)
