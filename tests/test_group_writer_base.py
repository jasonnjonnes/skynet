"""Direct group control is opt-in and travels with the native writer."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from serna.base import load_base, verify_files
from serna.custom import METAPLASTIC
from serna.custom_io import (GROUP_WRITER_VERSION, PATHWAY_VERSION, TRANSFER_VERSION,
                             load_checkpoint, save_verified_checkpoint)
from serna.language import train_language
from tests.test_base import tiny_base


class GroupWriterBaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.parent = cls.root / "parent"
        cls.child = cls.root / "group"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(186)
            base = tiny_base(cls.root)
            base.upgrade_writer()
            base.upgrade_plasticity()
            base.sleep(seed=73)
            cls.parent_id = base.save(cls.parent)
            base = load_base(cls.parent, device="cpu")
            base.enable_group_writer()
            cls.child_id = base.save(cls.child)

    def assert_connected(self, base):
        info = base.status()
        self.assertEqual(info["writer_architecture"], METAPLASTIC)
        self.assertEqual(info["pathway_version"], PATHWAY_VERSION)
        self.assertEqual(info["group_writer_version"], GROUP_WRITER_VERSION)
        self.assertTrue(info["group_paths"])
        self.assertFalse(info["transfer_enabled"])
        self.assertIsNone(base.net.transfer)
        head = base.net.writer.group_control
        self.assertIs(base.core.native_writer.group_control, head)
        self.assertIs(base.system.optimizer.group_control, head)
        self.assertEqual(head.groups, base.core.config.skills)
        self.assertFalse(head.training)
        self.assertTrue(all(p.dtype == torch.float32 and p.device == base.table.device
                            and not p.requires_grad for p in head.parameters()))
        self.assertEqual(info["group_writer_parameters"], sum(p.numel() for p in head.parameters()))
        self.assertEqual(list(base.net.writer.parameters()), base.opt.param_groups[0]["params"])

    def test_migrate_from_pathways_and_plain_then_resume_sleep(self):
        base = load_base(self.parent, device="cpu")
        base.enable_pathways()
        optimizer = base.opt
        original = list(optimizer.param_groups[0]["params"])
        moments = [deepcopy(optimizer.state.get(p)) for p in original]
        rng = torch.random.get_rng_state()
        head = base.enable_group_writer()
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertIs(head, base.net.writer.group_control)
        self.assertIs(optimizer, base.opt)
        self.assertEqual(original + list(head.parameters()), optimizer.param_groups[0]["params"])
        torch.testing.assert_close(moments, [optimizer.state.get(p) for p in original], atol=0, rtol=0)
        self.assert_connected(base)
        child = load_base(self.child, device="cpu")
        self.assert_connected(child)
        self.assertEqual(child.identity, self.child_id)
        self.assertEqual(child.metadata["base_parent"], self.parent_id)
        torch.testing.assert_close(child.net.state_dict(), base.net.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(child.opt.state_dict(), optimizer.state_dict(), atol=0, rtol=0)
        # Give the extension distinct nonzero weights and Adam moments, even
        # when a tiny practice episode does not exercise every connection.
        for p in child.net.writer.group_control.parameters():
            p.grad = torch.ones_like(p)
        child.opt.step()
        child.opt.zero_grad(set_to_none=True)
        child.sleep(seed=74)
        child.save(self.root / "slept")
        core, _ = load_checkpoint(self.root / "slept", "cpu")
        self.assertTrue(core.group_paths)
        torch.testing.assert_close(core.native_writer.state_dict(), child.net.writer.state_dict(),
                                   atol=0, rtol=0)
        resumed = load_base(self.root / "slept", device="cpu")
        self.assert_connected(resumed)
        torch.testing.assert_close(resumed.opt.state_dict(), child.opt.state_dict(), atol=0, rtol=0)
        self.assertEqual(verify_files(self.parent)["identity"], self.parent_id)

    def test_language_continuation(self):
        train, valid = self.root / "train.txt", self.root / "valid.txt"
        train.write_text("sea is green\nsky is blue\n")
        valid.write_text("sky is green\nsea is blue\n")
        previous = None
        for name in ("trained", "continued"):
            target = self.root / name
            result = train_language(self.child, train, valid, target, continue_from=previous,
                                    steps=2, length=4, batch_size=2, vocab_size=128, learning_rate=.0003,
                                    device="cpu", seed=7, evaluation_windows=2, quick_eval=True,
                                    sleep_every=1, plastic_groups=1, rotation_interval=1)
            self.assertEqual(result["native_feedback"]["updates"], 2)
            self.assert_connected(load_base(target / "base", device="cpu"))
            previous = target

    def test_incompatible_generations_and_metadata_rejected(self):
        base = tiny_base(self.root)
        with self.assertRaisesRegex(ValueError, METAPLASTIC):
            base.enable_group_writer()
        archive = load_base(self.parent, device="cpu")
        archive.enable_transfer()
        with self.assertRaises(ValueError):
            archive.enable_group_writer()
        self.assertIsNone(archive.net.writer.group_control)
        child = load_base(self.child, device="cpu")
        for enable in (child.enable_group_writer, child.enable_pathways, child.enable_transfer):
            with self.assertRaises(ValueError):
                enable()
        self.assert_connected(child)
        for wrong in (dict(group_writer_version="bad"), dict(group_writer_version=None),
                      dict(transfer_version=TRANSFER_VERSION, transfer_seed=42),
                      dict(pathway_version=None), dict(transfer_seed=42)):
            with self.assertRaises(ValueError):
                save_verified_checkpoint(child.core, self.root / "invalid", dict(child.metadata, **wrong))
        bad = self.root / "bad-config"
        child.save(bad)
        config = bad / "config.json"
        for key in ("pathway_version", "group_writer_version"):
            config.write_text(json.dumps({k: v for k, v in child.metadata.items() if k != key}))
            with self.assertRaises(ValueError):
                load_checkpoint(bad, "cpu")
        child.opt.param_groups[0]["params"].pop()
        with self.assertRaisesRegex(ValueError, "optimizer"):
            child.save(self.root / "invalid")
        self.assertFalse((self.root / "invalid").exists())
