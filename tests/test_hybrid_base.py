"""Check integration, including the credit and optimizer state across upgrades."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from serna.archived_writer import ArchivedWriter
from serna.base import _digest, load_base
from serna.custom import ARCHIVED_HYBRID, HYBRID, Event, REGIONS
from serna.custom_io import save_verified_checkpoint
from serna.hybrid_regional import regional_proposal
from serna.hybrid_writer import HybridWriter
from serna.studio_regional import RegionalChat
from serna.subconscious import Subconscious
from serna.world_development import examples
from tests.test_base import tiny_base


class HybridBaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.parent = cls.root / "original"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(480)
            source = tiny_base(cls.root)
            source.sleep(seed=17)
            source.save(cls.parent)

    def test_upgrade_preserves_training_state_and_new_policy_survives_restart(self):
        base = load_base(self.parent, device="cpu")
        original = base.net.writer
        self.assertEqual(base.status()["writer"], "legacy")
        self.assertTrue(any(p in base.opt.state for p in original.parameters()))
        retained = {p: base.opt.state[p] for group in base.opt.param_groups[1:]
                    for p in group["params"] if p in base.opt.state}
        self.assertTrue(retained)
        # Both old implementations must be absent even during the reload.
        poisons = self.enterContext(ExitStack())
        for cls in (Subconscious, ArchivedWriter):
            for name in ("__init__", "empty", "observe", "forward", "consolidate"):
                poisons.enter_context(patch.object(cls, name, side_effect=AssertionError("old writer")))
        rng = torch.random.get_rng_state()
        writer = base.upgrade_writer()
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertIs(type(writer), HybridWriter)
        self.assertNotIsInstance(writer, Subconscious)
        self.assertIs(writer, base.system.optimizer)
        self.assertIs(writer, base.core.native_writer)
        self.assertFalse(set(original.parameters()) & set(writer.parameters()))
        self.assertEqual(set(writer.parameters()), set(base.opt.param_groups[0]["params"]))
        self.assertEqual(set(base.opt.state), set(retained))
        for p, moment in retained.items():
            self.assertIs(base.opt.state[p], moment)
        self.assertTrue(base.learn_text("sky is blue", per_region=8)["changed"])
        before = [p.clone() for p in writer.controller.parameters()]
        with patch.object(base.net.encoder, "propose", side_effect=AssertionError("old gradient path")):
            stats = base.sleep()
        self.assertGreater(stats["edited"], 0)
        self.assertTrue(stats["regional"]["by_region"])
        self.assertEqual(stats["regional"]["method"], "observed_residual")
        self.assertTrue(any(not torch.equal(p, q)
                            for p, q in zip(writer.controller.parameters(), before, strict=True)))
        self.assertTrue(any(p in base.opt.state for p in writer.parameters()))
        self.assertFalse(any(p.requires_grad for p in base.core.parameters()))
        identity = base.save(self.root / "hybrid")
        reopened = load_base(self.root / "hybrid", device="cpu")
        self.assertEqual(reopened.identity, identity)
        self.assertEqual(reopened.status()["writer"], "hybrid")
        self.assertEqual(reopened.status()["writer_architecture"], "serena-hybrid-2")
        self.assertEqual(reopened.metadata["writer_seed"], 731)
        self.assertIs(type(reopened.net.writer), HybridWriter)
        self.assertEqual(reopened.metadata["base_parent"], base.identity)
        with self.assertRaisesRegex(ValueError, "already"):
            reopened.upgrade_writer()
        torch.testing.assert_close(base.net.state_dict(), reopened.net.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(base.opt.state_dict(), reopened.opt.state_dict(), rtol=0, atol=0)
        # A caller may be in no_grad when a plateau schedules sleep.
        with torch.no_grad():
            self.assertEqual(reopened.sleep()["cycle"], 3)
            self.assertFalse(torch.is_grad_enabled())
        self.assertFalse(any(p.requires_grad for p in reopened.core.parameters()))

    def test_replay_resets_latents_and_preserves_observed_data_and_delayed_credit(self):
        base = load_base(self.parent, device="cpu")
        for seed in (18, 19):
            base.sleep(seed=seed)
        self.assertIsNotNone(base.review.pending)
        replay = list(base.inquiry.replay)
        history = list(base.inquiry.history)
        records = [*base.review.records, base.review.pending[0]]
        credit = base.review.pending[1]
        self.assertTrue(replay[0].before.strategy.count_nonzero())
        base.upgrade_writer()

        def check(prior, now):
            for a, b in zip(prior.tensors()[:2], now.tensors()[:2], strict=True):
                self.assertIs(a, b)
            for value in now.tensors()[2:]:
                self.assertFalse(value.count_nonzero())

        for a, b in zip(replay, base.inquiry.replay, strict=True):
            check(a.before, b.before)
            for key in ("cue", "observed", "probes", "targets", "priority"):
                self.assertIs(getattr(a, key), getattr(b, key))
        self.assertEqual(credit, base.review.pending[1])
        for a, b in zip(records, [*base.review.records, base.review.pending[0]], strict=True):
            for old, current in zip(a, b, strict=True):
                check(old[0], current[0])
                torch.testing.assert_close(old[1:], current[1:], rtol=0, atol=0)
        torch.testing.assert_close(history, list(base.inquiry.history), rtol=0, atol=0)
        base.save(self.root / "migrated")
        reopened = load_base(self.root / "migrated", device="cpu")
        self.assertFalse(reopened.review.pending[0][0][0].strategy.count_nonzero())
        self.assertEqual(credit, reopened.sleep(seed=20)["credit_used"])

    def test_archive_resaves_and_upgrades_independently_of_prior_fit(self):
        base = load_base(self.parent, device="cpu")
        archived = ArchivedWriter.from_writer(base.net.writer).eval().requires_grad_(False)
        base.core.native_writer = base.net.writer = base.system.optimizer = archived
        group = base.opt.param_groups[0]
        for p in group["params"]:
            base.opt.state.pop(p, None)
        group["params"] = list(archived.parameters())
        base.metadata.update(writer_architecture=ARCHIVED_HYBRID, writer_practice={"seed": 42})
        base.sleep(seed=22)
        for name in ("archive", "archive-copy"):
            base.save(self.root / name)
            base = load_base(self.root / name, device="cpu")
            self.assertIs(type(base.net.writer), ArchivedWriter)
            self.assertEqual(base.status()["writer"], "archived")
            self.assertEqual(base.status()["writer_architecture"], "serena-hybrid-1")
            torch.testing.assert_close(archived.state_dict(), base.net.writer.state_dict(), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "architecture"):
            save_verified_checkpoint(base.core, self.root / "bad-version",
                                     dict(base.metadata, writer_architecture=HYBRID))
        with torch.no_grad():
            for p in base.net.writer.parameters():
                p.fill_(.7)
        fresh = load_base(self.parent, device="cpu").upgrade_writer()
        writer = base.upgrade_writer()
        torch.testing.assert_close(fresh.state_dict(), writer.state_dict(), rtol=0, atol=0)
        self.assertEqual(base.metadata["previous_writer"]["writer_practice"]["seed"], 42)
        self.assertNotIn("writer_practice", base.metadata)
        self.assertEqual(base.metadata["writer_steps"], 0)
        self.assertTrue(all(p not in base.opt.state for p in writer.parameters()))

    def test_practice_checks_initialization_metadata_and_digest_before_replacement(self):
        base = load_base(self.parent, device="cpu")
        original = base.net.writer
        path = self.root / "practice"
        path.mkdir()
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(731)
            trained = HybridWriter()
            save_file(trained.state_dict(), path / "initial.safetensors")
            next(trained.controller.parameters()).add_(.001)
            save_file(trained.state_dict(), path / "hybrid.safetensors")
        hashes = {k: _digest(path / (k+".safetensors")) for k in ("initial", "hybrid")}
        plan = dict(parent=base.identity, controller_seed=731, writer_architecture=HYBRID,
                    seed=99, steps=2, worlds_per_step=9, sha256=hashes)

        def invalid(**mismatch):
            (path / "plan.json").write_text(json.dumps(dict(plan, **mismatch)))
            with self.assertRaises(ValueError):
                base.upgrade_writer(practice=path)
            self.assertIs(base.net.writer, original)
            self.assertTrue(any(p in base.opt.state for p in original.parameters()))
            self.assertNotIn("writer_architecture", base.metadata)

        invalid(writer_architecture=ARCHIVED_HYBRID)
        invalid(parent="other")
        invalid(controller_seed=732)
        invalid(steps=0)
        invalid(sha256=dict(hashes, hybrid="0" * 64))
        initial = (path / "initial.safetensors").read_bytes()
        (path / "initial.safetensors").write_bytes((path / "hybrid.safetensors").read_bytes())
        invalid(sha256=dict(hashes, initial=hashes["hybrid"]))
        (path / "initial.safetensors").write_bytes(initial)
        (path / "plan.json").write_text(json.dumps(plan))
        base.upgrade_writer(practice=path)
        self.assertEqual(base.metadata["writer_practice"]["sha256"], hashes["hybrid"])
        self.assertEqual(base.metadata["writer_steps"], 2)
        base.save(self.root / "practiced")
        child = load_base(self.root / "practiced", device="cpu")
        torch.testing.assert_close(trained.state_dict(), child.net.writer.state_dict(), rtol=0, atol=0)
        self.assertTrue(all(p not in child.opt.state for p in child.net.writer.parameters()))

    def test_live_feedback_and_delayed_learning_are_connected(self):
        base = load_base(self.parent, device="cpu")
        writer = base.upgrade_writer()
        chat = RegionalChat(base)
        with patch.object(writer, "feedback", wraps=writer.feedback) as credit, torch.no_grad():
            _, state = chat.complete("sky is blue", None, max_tokens=0)
            self.assertEqual(credit.call_count, 3)
            self.assertTrue(state.native.eligibility.count_nonzero())
            tag = credit.call_args.kwargs["trace"]
            self.assertEqual(tag.shape, state.memory.fast.shape)
            restored = chat.restore(chat.snapshot(state))
            self.assertTrue(torch.equal(restored.native.eligibility, state.native.eligibility))
        speech = [p.clone() for p in writer.controller.parameters()]
        base.speech_sleep(["sea is green", "sky is blue"])
        self.assertTrue(any(not torch.equal(p, q)
                            for p, q in zip(writer.controller.parameters(), speech, strict=True)))
        x,y,q,t,_ = examples(12, 2, base.net.bits, "cpu", "stable")
        report = base.learn(x[:1,:8], y[:1,:8], q[:1,:8], (-q*t)[:1,:8])
        self.assertEqual(report["method"], "direct_writer")
        self.assertGreater(report["weights"], 0)
        with patch.object(base.net.foundation, "reinforce", wraps=base.net.foundation.reinforce) as fit:
            base.sleep()
            fit.assert_called_once()

    def test_opposite_errors_do_not_cancel_on_different_edges(self):
        base = load_base(self.parent, device="cpu")
        base.upgrade_writer()
        core = base.core
        state = core.initial_state(1)
        step = core.observe(torch.tensor([[1, 3]]), torch.tensor([Event.SPEECH]), state)
        activity = torch.zeros_like(step.activity)
        activity[:, 0, :, :, 1] = 1
        activity[:, 0, :, 1, 0] = 1
        activity[:, 1, :, :, 4] = 1
        activity[:, 1, :, 1, 3] = 1
        step.activity = activity
        result = core.event_feedback(state, step, torch.tensor([[1., -1.]]))
        self.assertGreater(result.plasticity[0,0,1], 0)
        self.assertLess(result.plasticity[0,3,4], 0)
        self.assertTrue(result.eligibility.count_nonzero())

    def test_correct_experience_does_not_force_a_regional_patch(self):
        base = load_base(self.parent, device="cpu")
        base.upgrade_writer()
        x,y,*_ = examples(18, 2, base.net.bits, "cpu", "stable")
        edit, stats = regional_proposal(base.net, base.net.encoder.base, [(x, y, y)], paths=2)
        self.assertEqual(edit.size, 0)
        self.assertEqual(set(stats["eligible_regions"]), set(REGIONS))
        error, _ = regional_proposal(base.net, base.net.encoder.base, [(x, y, -y)], paths=2)
        self.assertGreater(error.size, 0)
