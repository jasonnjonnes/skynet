"""Transfer generation upgrade and strict continuation from a small CPU parent."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from serna.base import load_base, verify_files
from serna.base_training import restore_feedback, save_feedback
from serna.custom import METAPLASTIC
from serna.custom_io import TRANSFER_VERSION, load_checkpoint, save_verified_checkpoint
from serna.world_development import examples
from tests.test_base import tiny_base


class TransferBaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.parent = cls.root / "parent"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(119)
            base = tiny_base(cls.root)
            base.upgrade_writer()
            base.upgrade_plasticity()
            base.sleep(seed=654)
            cls.parent_id = base.save(cls.parent)

    def test_extension_keeps_model_optimizer_and_rng(self):
        base = load_base(self.parent, device="cpu")
        old_writer = base.net.writer
        old = {p: state for p, state in base.opt.state.items()}
        self.assertTrue(old)
        group = base.opt.param_groups[-1]["params"]
        prior = list(group)
        rng = torch.random.get_rng_state()
        module = base.enable_transfer()
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertIs(module, base.net.transfer)
        self.assertIs(old_writer, base.net.writer)
        self.assertTrue(base.core.group_paths)
        self.assertFalse(module.training or any(p.requires_grad for p in module.parameters()))
        self.assertEqual(group, prior + list(module.parameters()))
        self.assertEqual(set(old), set(base.opt.state))
        for p, state in old.items():
            self.assertIs(base.opt.state[p], state)
        self.assertEqual(base.status()["transfer_version"], TRANSFER_VERSION)
        self.assertEqual(base.status()["transfer_profiles"], 0)
        self.assertEqual(base.status()["writer_architecture"], METAPLASTIC)
        duplicate = load_base(self.parent, device="cpu").enable_transfer()
        torch.testing.assert_close(module.state_dict(), duplicate.state_dict(), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            base.enable_transfer()
        group.reverse()
        with self.assertRaisesRegex(ValueError, "optimizer"):
            base.status()

    def test_lesson_sleep_and_restart_keep_profiles_and_optimizer(self):
        base = load_base(self.parent, device="cpu")
        transfer = base.enable_transfer(seed=13)
        x, y, q, t, _ = examples(712, 2, base.net.bits, "cpu", "stable")
        base.learn(x[:1, :16], y[:1, :16], q[:1, :8], (-q*t)[:1, :8])
        self.assertGreater(base.status()["transfer_profiles"], 0)
        save_feedback(base, self.root)
        prior = {k: v.clone() for k, v in transfer.state_dict().items()}
        with torch.no_grad():
            for tensor in transfer.state_dict().values():
                tensor.zero_()
        restore_feedback(base, self.root)
        torch.testing.assert_close(prior, transfer.state_dict(), rtol=0, atol=0)
        child = self.root / "child"
        identity = base.save(child)
        core, _ = load_checkpoint(child, "cpu")
        self.assertTrue(core.group_paths)
        restored = load_base(child, device="cpu")
        self.assertEqual(restored.status(), dict(base.status(), identity=identity))
        self.assertEqual(restored.metadata["base_parent"], self.parent_id)
        self.assertEqual(restored.metadata["transfer_seed"], 13)
        torch.testing.assert_close(prior, restored.net.transfer.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(base.opt.state_dict(), restored.opt.state_dict(), rtol=0, atol=0)
        restored.sleep(seed=655)
        self.assertTrue(any(p in restored.opt.state for p in restored.net.transfer.parameters()))
        restored.save(self.root / "slept")
        resumed = load_base(self.root / "slept", device="cpu")
        torch.testing.assert_close(restored.net.state_dict(), resumed.net.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(restored.opt.state_dict(), resumed.opt.state_dict(), rtol=0, atol=0)
        self.assertEqual(verify_files(self.parent)["identity"], self.parent_id)

    def test_reject_incomplete_or_incompatible_extensions(self):
        base = tiny_base(self.root)
        with self.assertRaisesRegex(ValueError, METAPLASTIC):
            base.enable_transfer()
        base.upgrade_writer()
        with self.assertRaisesRegex(ValueError, METAPLASTIC):
            base.enable_transfer()
        base = load_base(self.parent, device="cpu")
        with self.assertRaises(ValueError):
            base.enable_transfer(seed=True)
        module = base.enable_transfer()
        for wrong in (dict(transfer_version="serena-transfer-99"), dict(transfer_seed=None)):
            with self.assertRaisesRegex(ValueError, "transfer"):
                save_verified_checkpoint(base.core, self.root / "bad", dict(base.metadata, **wrong))
        base.core.group_paths = False
        with self.assertRaisesRegex(ValueError, "transfer"):
            base.save(self.root / "bad")
        base.core.group_paths = True
        out = self.root / "unsupported"
        base.save(out)
        cfg = out / "config.json"
        metadata = json.loads(cfg.read_text())
        metadata["transfer_version"] = "serena-transfer-99"
        cfg.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "transfer"):
            load_checkpoint(out, "cpu")
        module.count.fill_(module.capacity + 1)
        with self.assertRaisesRegex(ValueError, "transfer"):
            base.save(self.root / "bad")
        self.assertFalse((self.root / "bad").exists())
