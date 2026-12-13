"""Explicit plasticity-rule changes preserve native writer and optimizer state."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from serna.base import load_base, verify_files
from serna.custom import HYBRID, METAPLASTIC
from serna.custom_io import UNCAPPED_VERSION, load_checkpoint, save_verified_checkpoint
from tests.test_base import tiny_base


class UncappedBaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.parent = cls.root / "parent"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(186)
            base = tiny_base(cls.root)
            base.upgrade_writer()
            base.upgrade_plasticity()
            base.sleep(seed=73)
            cls.parent_id = base.save(cls.parent)

    def test_opt_in_from_plain_and_group_writer_preserves_every_tensor(self):
        for variant in ("plain", "pathways", "group"):
            with self.subTest(variant=variant):
                base = load_base(self.parent, device="cpu")
                if variant == "pathways":
                    base.enable_pathways()
                if variant == "group":
                    base.enable_group_writer()
                self.assertFalse(base.status()["uncapped"])
                self.assertNotIn("uncapped_version", base.metadata)
                parameters = list(base.net.parameters())
                original = deepcopy(base.net.state_dict())
                moments = deepcopy(base.opt.state_dict())
                rng = torch.random.get_rng_state()
                writer = base.remove_plasticity_ceiling()
                self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
                self.assertIs(base.core.native_writer, writer)
                self.assertIs(base.system.optimizer, writer)
                self.assertEqual(parameters, list(base.net.parameters()))
                self.assertTrue(writer.uncapped)
                self.assertEqual(base.status()["uncapped_version"], UNCAPPED_VERSION)
                torch.testing.assert_close(base.net.state_dict(), original, atol=0, rtol=0)
                torch.testing.assert_close(base.opt.state_dict(), moments, atol=0, rtol=0)
                path = self.root / variant
                base.save(path)
                core, config = load_checkpoint(path, "cpu")
                self.assertEqual(config["writer_architecture"], METAPLASTIC)
                self.assertEqual(config["base_parent"], self.parent_id)
                self.assertTrue(core.native_writer.uncapped)
                self.assertEqual(core.group_paths, variant != "plain")
                self.assertEqual(core.native_writer.group_control is not None, variant == "group")
                child = load_base(path, device="cpu")
                self.assertTrue(child.status()["uncapped"])
                self.assertIs(child.net.writer, child.system.optimizer)
                self.assertTrue(child.net.writer.uncapped)
                torch.testing.assert_close(child.net.state_dict(), original, atol=0, rtol=0)
                torch.testing.assert_close(child.opt.state_dict(), moments, atol=0, rtol=0)
        self.assertEqual(verify_files(self.parent)["identity"], self.parent_id)
        self.assertFalse(load_base(self.parent, device="cpu").net.writer.uncapped)

    def test_sleep_and_upgrade_preserve_the_rule(self):
        base = load_base(self.parent, device="cpu")
        base.remove_plasticity_ceiling()
        base.enable_group_writer()
        base.sleep(seed=74)
        path = self.root / "slept"
        base.save(path)
        child = load_base(path, device="cpu")
        self.assertTrue(child.net.writer.uncapped)
        self.assertIsNotNone(child.net.writer.group_control)
        torch.testing.assert_close(base.opt.state_dict(), child.opt.state_dict(), atol=0, rtol=0)

    def test_reject_wrong_versions_and_disconnected_modes(self):
        legacy = tiny_base(self.root)
        legacy.upgrade_writer()
        with self.assertRaisesRegex(ValueError, METAPLASTIC):
            legacy.remove_plasticity_ceiling()
        archive = load_base(self.parent, device="cpu")
        archive.enable_transfer()
        with self.assertRaises(ValueError):
            archive.remove_plasticity_ceiling()
        self.assertFalse(archive.net.writer.uncapped)
        base = load_base(self.parent, device="cpu")
        base.remove_plasticity_ceiling()
        for enable in (base.remove_plasticity_ceiling, base.enable_transfer):
            with self.assertRaises(ValueError):
                enable()
        directory = self.root / "bad"
        base.save(directory)
        cfg = directory / "config.json"
        for update in (dict(uncapped_version=None), dict(uncapped_version="unknown"),
                       dict(writer_architecture=HYBRID), dict(uncapped=False)):
            cfg.write_text(json.dumps(dict(base.metadata, **update)))
            with self.assertRaisesRegex(ValueError, "uncapped"):
                load_checkpoint(directory, "cpu")
        base.net.writer.uncapped = False
        with self.assertRaises(ValueError):
            base.save(self.root / "invalid")
        with self.assertRaises(ValueError):
            save_verified_checkpoint(base.core, self.root / "invalid", base.metadata)
        self.assertFalse((self.root / "invalid").exists())
