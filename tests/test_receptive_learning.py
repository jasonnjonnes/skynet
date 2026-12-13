"""Integration with a genuinely shared, group-connected writer, no model downloads."""
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serna.custom import CustomSerena, METAPLASTIC, SerenaConfig
from serna.language_school import new_progress, teach_block
from serna.language_school_course import Example
from serna.language_school_writer import Classroom
from serna.receptive_data import Episode
from serna.receptive_learning import experience, practice, replay
from serna.receptive_trial import audit, run
from serna.situation import Turn
from serna.speech_skills import SpeechSkills
from serna.studio_regional import RegionalChat
from tests.test_studio_regional import Letters


class ReceptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(11)
            core = CustomSerena(SerenaConfig.tiny()).attach_verifier(writer_architecture=METAPLASTIC)
            core.native_writer.enable_groups(core.config.skills)
            core.native_writer.expand(16)
            core.group_paths = True
            core.verifier.ready.fill_(True)
            core.eval().requires_grad_(False)
            core.enable_batched()
            net = core.world_learner(128, bits=7).eval().requires_grad_(False)
            net.writer = core.native_writer
            net.verifier.edit = core.verifier
            system = net.encoder.system
            self.base = SimpleNamespace(identity="test", core=core, net=net, system=system,
                                        speech=SpeechSkills(system, "test", verifier=net.verifier),
                                        tokenizer=Letters())
        self.chat = RegionalChat(self.base)
        self.student = Classroom(self.base)
        self.item = Episode(("Leo led Zoe.", "It rained."), "Who led?", "Leo", "Zoe", "roles")

    def test_order_and_preceding_chunks_affect_addresses_even_with_identical_last_token(self):
        messages = ("X led Y. The last twenty letters?", "Y led X. The last twenty letters?")
        for associative, equal in ((False, True), (True, False)):
            chat = RegionalChat(self.base, associative=associative)
            a, b = [chat.listen(text)[0] for text in messages]
            self.assertEqual(torch.equal(a.memory_address, b.memory_address), equal)
        self.assertGreater(float(a.state.fast_weights.abs().sum()), 0)

    def test_repeated_frames_keep_different_bindings_for_the_same_adjacent_pairs(self):
        core = self.base.core
        left, right = [torch.tensor(list(x.encode("ascii"))) for x in
                       (" A owns X. B owns Y.", " B owns X. A owns Y.")]
        words = core.tokens(torch.stack([left, right]))
        _, old = core.addresses(words, None)
        torch.testing.assert_close(old[0,-1], old[1,-1], atol=1.e-6, rtol=1.e-6)
        a, b = [Turn(core, text, core.initial_state(1)) for text in (left, right)]
        self.assertGreater(float((a.key-b.key).norm()), 1.e-4)

    def test_recurrent_reads_use_only_prior_memory_and_survive_chat_restore(self):
        chat = self.chat
        record = []
        step, state = chat.listen("Leo", record=record)
        turn = record[0]
        self.assertEqual(len(turn.drafts), 1 + int(step.reasoning.depth[0, -1]))
        before = turn.bank
        after, _, _ = turn.proposal()
        torch.testing.assert_close(after, state.native.fast_weights, atol=0, rtol=0)
        self.assertFalse(torch.equal(before, after))
        self.assertTrue(turn.recall(turn.drafts[0], torch.zeros_like(before)).eq(0).all())
        self.assertFalse(torch.equal(turn.recall(turn.drafts[0], before),
                                     turn.recall(turn.drafts[0], after)))
        restored = chat.restore(chat.snapshot(state))
        a, _ = chat.listen("Who?", state)
        b, _ = chat.listen("Who?", restored)
        torch.testing.assert_close(a.hidden, b.hidden, atol=0, rtol=0)
        self.assertFalse(chat.empty().native.fast_weights.any())

    def test_tokenization_is_checked_and_raw_label_hints_are_rejected(self):
        audit(self.chat.tokenizer, "test", 32, 7)
        with patch.object(self.chat.tokenizer, "encode", return_value=SimpleNamespace(ids=[4])):
            with self.assertRaisesRegex(ValueError, "Unmatched tokenization"):
                audit(self.chat.tokenizer, "test", 1, 7)

    def test_every_revision_queries_memory_even_with_early_exit_disabled(self):
        self.chat.model.reasoner.continue_head.weight.zero_()
        self.chat.model.reasoner.continue_head.bias.fill_(8.)
        _, prior = self.chat.listen("Tom brought a dog.")
        trace = []
        step, _ = self.chat.listen("Who?", prior, record=trace)
        self.assertEqual(len(trace[0].drafts), 1 + self.chat.model.reasoner.limit)
        self.assertEqual(int(step.reasoning.depth.item()), self.chat.model.reasoner.limit)
        self.assertFalse(torch.equal(trace[0].drafts[0], trace[0].drafts[-1]))

    def test_no_awake_gradient_or_teacher_leak_and_replay_is_differentiable(self):
        core = self.base.core
        params = list(core.parameters())
        before = [p.detach().clone() for p in params]
        with patch("torch.autograd.backward", side_effect=AssertionError("awake backward")):
            a = experience(self.chat, self.item, 0)
            b = experience(self.chat, Episode(self.item.facts, self.item.question,
                                             "Zoe", "Leo", "roles"), 0)
        self.assertTrue(all(torch.equal(p, old) for p, old in zip(params, before)))
        torch.testing.assert_close(a.decision.hidden, b.decision.hidden, atol=0, rtol=0)
        self.assertEqual(a.margin, -b.margin)
        self.assertEqual(a.omitted_margin, -b.omitted_margin)
        self.assertNotEqual(a.margin, a.omitted_margin)
        core.native_writer.requires_grad_(True)
        core.memory_key.requires_grad_(True)
        replay(a).backward()
        self.assertGreater(float(core.memory_key.weight.grad.norm()), 0)
        self.assertGreater(float(core.native_writer.expansion.layers[-1].weight.grad.norm()), 0)
        self.assertIsNone(core.tokens.weight.grad)

    def test_pair_updates_writer_memory_actions_verifier_and_physical_core(self):
        core = self.base.core
        before = core.tokens.weight.detach().clone()
        counters = int(self.base.net.verifier.token_steps)
        stats = practice(self.student, 0)
        json.dumps(stats, allow_nan=False)
        self.assertGreater(stats["sleep"]["writer_changed"], 0)
        self.assertGreater(stats["sleep"]["memory_changed"], 0)
        self.assertGreater(stats["sleep"]["actions"]["changed"], 0)
        self.assertGreater(int(self.base.net.verifier.token_steps), counters)
        self.assertFalse(torch.equal(before, core.tokens.weight))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in core.parameters()))
        self.assertGreater(sum(sum(map(sum, c["groups"])) for c in stats["corrections"]), 0)

    def test_existing_school_uses_new_path_and_resumes_pair_cursor(self):
        school = SimpleNamespace(tok=self.base.tokenizer, seed=7,
                                 next=lambda *a: (Example("prose", "story", "Tom ran.", " Yes"),False))
        progress = new_progress(self.base)
        progress["receptive_pairs"] = 4
        report = teach_block(self.student, school, progress, 0, StringIO(), step_count=2)
        self.assertEqual(progress["receptive_pairs"], 5)
        self.assertEqual(report["conversation"]["index"], 4)
        self.assertGreater(progress["conversation_tokens"], 0)

    def test_trial_child_preserves_memory_writer_action_and_verifier_across_reload(self):
        from serna.base import load_base
        from tests.test_base import tiny_base
        from serna.receptive_exam import evaluate

        def cases(split, index, seed):
            return (Episode(("sea is blue sky is green", "blue green"), "blue", "sea", "sky", "roles"),
                    Episode(("sky is blue sea is green", "blue green"), "blue", "sky", "sea", "roles"))

        with (TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]),
              patch("serna.receptive_trial.pair", cases),
              patch("serna.receptive_learning.pair", cases),
              patch("serna.receptive_exam.pair", cases)):
            torch.random.default_generator.manual_seed(717)
            root = Path(directory)
            base = tiny_base(root)
            base.sleep(updates=1, seed=7)
            base.upgrade_writer()
            base.upgrade_plasticity()
            base.enable_group_writer()
            out = root/"practice"
            summary = run(base, out, pairs=1, lessons=1, save_child=True)
            reopened = load_base(out/"base", device="cpu")
            self.assertEqual(summary["child"], reopened.identity)
            torch.testing.assert_close(reopened.core.state_dict(), base.core.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(reopened.net.verifier.state_dict(), base.net.verifier.state_dict(),
                                       atol=0, rtol=0)
            self.assertEqual(evaluate(RegionalChat(reopened), "test", 1)["summary"], summary["practiced"])
