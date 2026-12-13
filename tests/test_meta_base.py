"""Production checkpoint migration and resume on a small CPU Serena."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors.torch import load_file, save_file
import torch

from serna.base import _digest, load_base, main, verify_files
from serna.base_training import restore_feedback, save_feedback
from serna.custom import HYBRID, METAPLASTIC
from serna.custom_io import save_verified_checkpoint
from serna.hybrid_writer import HybridWriter
from serna.metaplastic import MetaWriter
from serna.world_development import examples
from tests.test_base import tiny_base


class MetaBaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.parent = cls.root / "hybrid"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(125)
            base = tiny_base(cls.root)
            base.upgrade_writer()
            for seed in (107, 108, 109):
                base.sleep(seed=seed)
            cls.parent_id = base.save(cls.parent)

    @staticmethod
    def priors(base):
        for batch in base.inquiry.replay:
            yield batch.before
        for visits in [*base.review.records, base.review.pending[0]]:
            for prior, *_ in visits:
                yield prior

    def test_migrates_only_v2_and_preserves_compatible_state(self):
        with self.assertRaisesRegex(ValueError, HYBRID):
            tiny_base(self.root).upgrade_plasticity()
        base = load_base(self.parent, device="cpu")
        self.assertIs(type(base.net.writer), HybridWriter)
        old = base.net.writer
        priors = list(self.priors(base))
        old_params = set(old.parameters())
        state = {p: v for p, v in base.opt.state.items() if p not in old_params}
        self.assertTrue(state)
        self.assertLess(len(state), len(base.opt.state))
        rng = torch.random.get_rng_state()
        writer = base.upgrade_plasticity()
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertIs(type(writer), MetaWriter)
        self.assertEqual(writer.mode, "hybrid")
        self.assertIs(writer, base.core.native_writer)
        self.assertIs(writer, base.system.optimizer)
        self.assertEqual(base.status()["writer"], "metaplastic")
        self.assertEqual(base.status()["writer_architecture"], "serena-metaplastic-1")
        self.assertEqual(base.metadata["previous_writer"]["writer_architecture"], HYBRID)
        self.assertEqual(base.metadata["writer_seed"], 731)
        self.assertEqual(set(base.opt.param_groups[0]["params"]), set(writer.parameters()))
        self.assertEqual(set(base.opt.state), set(state))
        for p, moments in state.items():
            self.assertIs(base.opt.state[p], moments)
        self.assertFalse(old_params & set(writer.parameters()))
        torch.testing.assert_close(writer.controller.state_dict(), old.controller.state_dict(),
                                   rtol=0, atol=0)
        for before, after in zip(priors, self.priors(base), strict=True):
            self.assertEqual(after.strategy.size(-1), 24)
            self.assertTrue(torch.equal(before.strategy, after.strategy[..., :16]))
            self.assertFalse(after.strategy[..., 16:].count_nonzero())
            for name in ("fast", "slow", "protection", "trace", "evidence", "count"):
                self.assertIs(getattr(before, name), getattr(after, name))
        with self.assertRaises(ValueError):
            base.upgrade_plasticity()
        with self.assertRaises(ValueError):
            base.upgrade_writer()
        with self.assertRaisesRegex(ValueError, "architecture"):
            save_verified_checkpoint(base.core, self.root / "wrong",
                                     dict(base.metadata, writer_architecture=HYBRID))
        credit = base.review.pending[1]
        base.save(self.root / "migrated")
        restored = load_base(self.root / "migrated", device="cpu")
        self.assertEqual(credit, restored.sleep(seed=110)["credit_used"])
        self.assertTrue(any(p in restored.opt.state for p in restored.net.writer.parameters()))
        restored.save(self.root / "slept")
        resumed = load_base(self.root / "slept", device="cpu")
        torch.testing.assert_close(restored.net.state_dict(), resumed.net.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(restored.opt.state_dict(), resumed.opt.state_dict(), rtol=0, atol=0)
        self.assertEqual(verify_files(self.parent)["identity"], self.parent_id)

    def test_history_buffers_in_full_and_feedback_snapshots(self):
        base = load_base(self.parent, device="cpu")
        writer = base.upgrade_plasticity()
        buffers = dict(writer.named_buffers())
        self.assertEqual(set(buffers), {"speech_profile", "world_profile", "predictor_profile"})
        base.learn_text("sky is blue", per_region=8)
        x, y, q, t, _ = examples(114, 2, base.net.bits, "cpu", "stable")
        base.learn(x[:1, :8], y[:1, :8], q[:1, :8], (-q*t)[:1, :8])
        for buf in buffers.values():
            self.assertEqual(buf.dtype, torch.float32)
            self.assertTrue(buf.count_nonzero())
        save_feedback(base, self.root)
        expected = {name: buf.clone() for name, buf in buffers.items()}
        for buf in buffers.values():
            buf.zero_()
        restore_feedback(base, self.root)
        torch.testing.assert_close(expected, buffers, rtol=0, atol=0)
        base.save(self.root / "history")
        restored = load_base(self.root / "history", device="cpu")
        self.assertIs(type(restored.net.writer), MetaWriter)
        self.assertEqual(restored.metadata["writer_history"], restored.status()["writer_history"])
        for name, buf in restored.net.writer.named_buffers():
            self.assertTrue(torch.equal(buf, expected[name]))
            self.assertEqual(restored.metadata["writer_history"][name]["nonzero"],
                             int(buf.count_nonzero()))
        fresh = restored.net.empty(1).memory
        self.assertFalse(fresh.fast.count_nonzero() or fresh.slow.count_nonzero())
        self.assertTrue(fresh.strategy[..., 16:].count_nonzero())
        next(iter(buffers.values())).fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "finite FP32"):
            base.save(self.root / "corrupt")
        self.assertFalse((self.root / "corrupt").exists())

    def test_import_verifies_the_exact_parent_start_and_practiced_buffers(self):
        base = load_base(self.parent, device="cpu")
        source = base.net.writer
        practice = self.root / "practice"
        practice.mkdir()
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(54)
            writer = MetaWriter.from_hybrid(source)
            save_file(writer.state_dict(), practice / "initial.safetensors")
            next(writer.parameters()).add_(.003)
            for buf in writer.buffers():
                buf.fill_(.125)
            save_file(writer.state_dict(), practice / "hybrid.safetensors")
        files = {k: _digest(practice / (k + ".safetensors")) for k in ("initial", "hybrid")}
        plan = dict(writer_architecture=METAPLASTIC, parent=base.identity, controller_seed=54,
                    seed=80, steps=7, worlds_per_step=9, sha256=files)

        def reject(**values):
            (practice / "plan.json").write_text(json.dumps(dict(plan, **values)))
            with self.assertRaises(ValueError):
                base.upgrade_plasticity(seed=54, practice=practice)
            self.assertIs(base.net.writer, source)
            self.assertEqual(base.status()["writer_architecture"], HYBRID)

        reject(writer_architecture=HYBRID)
        reject(controller_seed=731)
        reject(parent="other")
        reject(sha256=dict(files, hybrid="bad"))
        initial_path = practice / "initial.safetensors"
        original = initial_path.read_bytes()
        modified = {k: v.clone() for k, v in load_file(initial_path).items()}
        modified[next(writer.named_buffers())[0]].add_(.1)
        save_file(modified, initial_path)
        reject(sha256=dict(files, initial=_digest(initial_path)))
        initial_path.write_bytes(original)
        (practice / "plan.json").write_text(json.dumps(plan))
        output = self.root / "practiced"
        args = ["serna.base", "metaplastic", "--path", str(self.parent), "--seed", "54",
                "--practice", str(practice), "--output", str(output)]
        with patch("sys.argv", args), patch("torch.cuda.is_available", return_value=False), \
                redirect_stdout(StringIO()) as log:
            main()
        report = json.loads(log.getvalue())
        self.assertEqual(report["writer_architecture"], METAPLASTIC)
        restored = load_base(output, device="cpu")
        self.assertEqual(report["saved"], restored.identity)
        self.assertEqual(restored.metadata["base_parent"], self.parent_id)
        self.assertEqual(restored.metadata["writer_steps"], 7)
        self.assertEqual(restored.metadata["writer_practice"]["sha256"], files["hybrid"])
        torch.testing.assert_close(writer.state_dict(), restored.net.writer.state_dict(), rtol=0, atol=0)
