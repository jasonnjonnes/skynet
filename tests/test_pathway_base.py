"""Parameter-free pathway migration, strict metadata and normal training continuation."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from serna.base import load_base, verify_files
from serna.custom import GroupState, METAPLASTIC
from serna.custom_io import PATHWAY_VERSION, TRANSFER_VERSION, load_checkpoint, save_verified_checkpoint
from serna.language import train_language
from tests.test_base import tiny_base


class PathwayBaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.parent = cls.root / "parent"
        cls.child = cls.root / "pathways"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(186)
            base = tiny_base(cls.root)
            base.upgrade_writer()
            base.upgrade_plasticity()
            base.sleep(seed=73)
            cls.parent_id = base.save(cls.parent)
            loaded = load_base(cls.parent, device="cpu")
            loaded.enable_pathways()
            cls.child_id = loaded.save(cls.child)

    def assert_pathways(self, base):
        status = base.status()
        self.assertEqual(status["pathway_version"], PATHWAY_VERSION)
        self.assertTrue(status["group_paths"])
        self.assertFalse(status["transfer_enabled"])
        self.assertEqual(status["transfer_parameters"], 0)
        self.assertEqual(status["transfer_profiles"], 0)
        self.assertIsNone(base.net.transfer)
        self.assertFalse(any(k.startswith("transfer.") for k in base.net.state_dict()))
        self.assertNotIn("transfer_version", base.metadata)
        self.assertNotIn("transfer_seed", base.metadata)
        initial = base.core.initial_state(1)
        self.assertIsInstance(initial, GroupState)
        self.assertFalse(initial.pathways.any() or initial.path_trace.any())

    def test_upgrade_and_restart_preserve_every_weight_and_moment(self):
        with patch("serna.base._new_transfer", side_effect=AssertionError("Unexpected transfer bank")):
            parent = load_base(self.parent, device="cpu")
            self.assertFalse(parent.core.group_paths)
            self.assertIsNone(parent.net.transfer)
            params = list(parent.net.parameters())
            opt = parent.opt
            state = deepcopy(opt.state_dict())
            rng = torch.random.get_rng_state()
            self.assertIs(parent.enable_pathways(), parent.core)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
            self.assertEqual(params, list(parent.net.parameters()))
            self.assertIs(opt, parent.opt)
            self.assert_pathways(parent)
            core, _ = load_checkpoint(self.child, "cpu")
            self.assertTrue(core.group_paths)
            reopened = load_base(self.child, device="cpu")
            self.assert_pathways(reopened)
            self.assertEqual(reopened.metadata["base_parent"], self.parent_id)
            self.assertEqual(reopened.identity, self.child_id)
            torch.testing.assert_close(parent.net.state_dict(), reopened.net.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(parent.core.state_dict(), reopened.core.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(state, reopened.opt.state_dict(), atol=0, rtol=0)
            reopened.sleep(seed=74)
            reopened.save(self.root / "slept")
            resumed = load_base(self.root / "slept", device="cpu")
            self.assert_pathways(resumed)
            torch.testing.assert_close(reopened.opt.state_dict(), resumed.opt.state_dict(), atol=0, rtol=0)
            self.assertEqual(verify_files(self.parent)["identity"], self.parent_id)

    def test_training_preserves_pathways_without_transfer(self):
        train, valid = self.root / "train.txt", self.root / "valid.txt"
        train.write_text("sea is green\nsky is blue\n")
        valid.write_text("sky is green\nsea is blue\n")
        options = dict(steps=2, length=4, batch_size=2, vocab_size=128, learning_rate=.0003,
                       device="cpu", seed=7, evaluation_windows=2, quick_eval=True, sleep_every=1,
                       plastic_groups=1, rotation_interval=1)
        with patch("serna.base._new_transfer", side_effect=AssertionError("Unexpected transfer bank")):
            previous = None
            for campaign in ("trained", "continued"):
                target = self.root / campaign
                result = train_language(self.child, train, valid, target, continue_from=previous, **options)
                self.assertEqual(result["native_feedback"]["updates"], 2)
                trained = load_base(target / "base", device="cpu")
                self.assertEqual(trained.metadata["base_parent"], self.child_id)
                self.assert_pathways(trained)
                previous = target

    def test_incompatible_modes_and_versions_rejected_before_mutation(self):
        old = tiny_base(self.root)
        with self.assertRaisesRegex(ValueError, METAPLASTIC):
            old.enable_pathways()
        old.upgrade_writer()
        with self.assertRaisesRegex(ValueError, METAPLASTIC):
            old.enable_pathways()
        old.upgrade_plasticity()
        old.enable_transfer()
        with self.assertRaises(ValueError):
            old.enable_pathways()
        self.assertNotIn("pathway_version", old.metadata)
        self.assertTrue(old.status()["transfer_archived"])
        child = load_base(self.child, device="cpu")
        with self.assertRaises(ValueError):
            child.enable_pathways()
        with self.assertRaises(ValueError):
            child.enable_transfer()
        self.assert_pathways(child)
        for wrong in (dict(pathway_version="unknown"), dict(pathway_version=None),
                      dict(transfer_version=TRANSFER_VERSION, transfer_seed=42),
                      dict(transfer_seed=12)):
            with self.assertRaises(ValueError):
                save_verified_checkpoint(child.core, self.root / "invalid", dict(child.metadata, **wrong))
        child.core.group_paths = False
        with self.assertRaises(ValueError):
            child.save(self.root / "invalid")
        self.assertFalse((self.root / "invalid").exists())
        child.core.group_paths = True
        directory = self.root / "invalid_version"
        child.save(directory)
        path = directory / "config.json"
        cfg = json.loads(path.read_text())
        cfg["pathway_version"] = "serena-pathways-2"
        path.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "pathway"):
            load_checkpoint(directory, "cpu")
