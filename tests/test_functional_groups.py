import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from serna.custom import CustomSerena, REGIONS, SerenaConfig
from serna.functional_groups import fit_groups, load_groups, save_groups
from serna.subconscious import Subconscious
from serna.subconscious_regional import RegionalLearner


class FunctionalGroupTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(83)
            model = CustomSerena(SerenaConfig.tiny()).eval().requires_grad_(False)
            self.system = RegionalLearner(model, Subconscious(), inputs=2, outputs=2)
        self.bridge = self.system.bridge
        self.matrix = model.blocks[self.system.layer].output.weight
        d = self.bridge.width // len(REGIONS)
        i = torch.arange(d)
        self.left = F.one_hot(i // (d//2), 2).float() * (1 - 2*(i % 2))[:, None]
        self.right = F.one_hot(i % 2, 2).float() * (1 - 2*((i//2) % 2))[:, None]
        self.matrix.copy_(torch.block_diag(*([self.right @ self.left.T] * len(REGIONS))))
        self.x = self.left.T.repeat(1, len(REGIONS))
        self.y = self.right.T.repeat(1, len(REGIONS))

    def test_signed_group_membership_from_activity_and_connectivity(self):
        refs = [self.bridge.input_basis, self.bridge.output_basis]
        for source in ("both", "connectivity", "activity"):
            if source == "activity":
                self.matrix.zero_()
            x, y = (self.x*0, self.y*0) if source == "connectivity" else (self.x, self.y)
            before = self.matrix.clone()
            report = fit_groups(self.system, x, y)
            json.dumps(report, allow_nan=False)
            self.assertTrue(torch.equal(before, self.matrix))
            self.assertIs(self.bridge.input_basis, refs[0])
            self.assertIs(self.bridge.output_basis, refs[1])
            for actual, raw in zip(refs, (self.left, self.right)):
                basis = F.normalize(raw, dim=0)
                expected = basis @ basis.T
                torch.testing.assert_close(actual @ actual.mT, expected.expand(len(REGIONS), -1, -1))
                self.assertTrue((actual.ne(0).sum(2) == 1).all())

    def test_matched_controls_and_local_rng(self):
        before = torch.random.get_rng_state()
        fit_groups(self.system, self.x, self.y)
        fitted = {k: t.clone() for k, t in self.bridge.named_buffers()}
        report = fit_groups(self.system, self.x, self.y, mode="random")
        random = {k: t.clone() for k, t in self.bridge.named_buffers()}
        for name, value in random.items():
            self.assertFalse(torch.equal(fitted[name], value))
            self.assertEqual(report[name]["sizes"], fitted[name].ne(0).sum(1).tolist())
            torch.testing.assert_close(value.sort(1).values, fitted[name].sort(1).values)
        fit_groups(self.system, self.x, self.y, mode="single")
        for name, value in self.bridge.named_buffers():
            self.assertTrue((value.ne(0).sum(1) == 1).all())
            self.assertTrue((fitted[name][value.ne(0)] > 0).all())
        fit_groups(self.system, self.x, self.y, mode="random")
        for name, value in self.bridge.named_buffers():
            self.assertTrue(torch.equal(value, random[name]))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_silent_profiles_nonempty_and_invalid_fit_is_atomic(self):
        self.matrix.zero_()
        fit_groups(self.system, self.x*0, self.y*0)
        for basis in self.bridge.buffers():
            self.assertTrue((basis.ne(0).sum(2) == 1).all())
            torch.testing.assert_close(basis.mT @ basis, torch.eye(2).expand(len(REGIONS), -1, -1))
        before = [b.clone() for b in self.bridge.buffers()]
        for invalid in (self.y[:, :-1], self.y * float("nan")):
            with self.assertRaises(ValueError):
                fit_groups(self.system, self.x, invalid)
        for last, current in zip(before, self.bridge.buffers()):
            self.assertTrue(torch.equal(last, current))

    def test_exclusive_roundtrip_and_invalid_groups(self):
        fit_groups(self.system, self.x, self.y)
        expected = {k: v.clone() for k, v in self.bridge.named_buffers()}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "groups.safetensors"
            save_groups(self.system, path)
            with self.assertRaises(FileExistsError):
                save_groups(self.system, path)
            fit_groups(self.system, self.x, self.y, mode="random")
            load_groups(self.system, path)
            torch.testing.assert_close(self.bridge.state_dict(), expected)
            with safe_open(path, framework="pt", device="cpu") as saved:
                meta = saved.metadata()
            b = expected["output_basis"]
            for invalid in (b[:, :, :1].contiguous(), b.abs() + .1, b * 2, b * float("nan")):
                save_file(dict(expected, output_basis=invalid), path, metadata=meta)
                with self.assertRaises(ValueError):
                    load_groups(self.system, path)
                torch.testing.assert_close(self.bridge.state_dict(), expected)
