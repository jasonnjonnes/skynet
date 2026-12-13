"""Exercise a standalone generation and a real successor on CPU only."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from serna import base as api
from serna.base_plasticity import FullCoreEditor
from serna.base_reader import BaseReader
from serna.continual_sleep import prepare
from serna.custom import CustomSerena, REGIONS, SerenaConfig
from serna.learned_scope import AssociationReader
from serna.online_association import OnlineAssociation
from serna.speech_skills import SpeechSkills
from serna.world_development import Review, development_checks, examples
from serna.world_value import ReadingValue


def tiny_base(root):
    """Build cycle zero without importing any external trained artifacts."""
    base = api.SerenaBase.__new__(api.SerenaBase)
    base.identity, base.root = "tiny-origin", root
    words = ["<pad>", "<bos>", "<unk>", "sea", "sky", "blue", "is", "green", "<eos>"]
    base.tokenizer = Tokenizer(WordLevel({w:i for i,w in enumerate(words)}, unk_token="<unk>"))
    base.tokenizer.pre_tokenizer = Whitespace()
    base.metadata = dict(active_tokens=len(words), regions=list(REGIONS))
    core = base.core = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
    core.verifier.ready.fill_(True)
    core.enable_batched()
    net = base.net = core.world_learner(len(words), bits=7)
    base.system = net.encoder.system
    base.table = net.encoder.base.cues
    core.native_writer = base.system.optimizer = net.writer
    core.verifier = net.verifier.edit
    # Tiny fixtures have the complete architecture but no trained accuracy.
    net.verifier.trained_steps.fill_(1)
    net.verifier.token_steps.fill_(1)
    net.bind_library(base.table, space=base.identity)
    net.enable_core_learning()
    base.inquiry, base.opt = prepare(net, ReadingValue(), deploy=True)
    api._freeze(net)
    base.speech = SpeechSkills(base.system, base.identity, verifier=net.verifier)
    head = OnlineAssociation(torch.zeros(core.config.width), AssociationReader(core.config.width))
    base.reader = BaseReader(core, base.tokenizer, head.state_dict())
    base.editor = FullCoreEditor(core)
    base.review = Review(development_checks(net, base.table, 12, key=19870412))
    base.cycle = 0
    return base


class SerenaBaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.parent = cls.root / "parent"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(915)
            source = tiny_base(cls.root)
            source.sleep(updates=1, seed=7)
            # Use one signed practice stream. Convert effects to observed
            # outputs for the independent checks as expected by learn().
            x,y,q,t,_ = examples(321, 2, source.net.bits, "cpu", "stable")
            source.learn(x[:1,:8], y[:1,:8], q[:1,:8], (-q*t)[:1,:8])
            prefix = torch.tensor([1, 3, 6])
            cue = source.speech.cue(prefix)
            source.speech.library.store("memory", "sea", cue,
                                        torch.ones_like(source.system.empty(1).slow)*.01)
            source.reader.feedback(source.reader.read("sky", "sea", "green"), 1)
            cls.identity = source.save(cls.parent)
            cls.source = source

    def test_reopens_complete_generation_without_import_directories(self):
        base = api.load_base(self.parent, device="cpu")
        self.assertEqual(base.identity, self.identity)
        self.assertEqual(base.metadata["base_parent"], self.source.identity)
        self.assertIs(base.core.native_writer, base.net.writer)
        self.assertIs(base.core.verifier, base.net.verifier.edit)
        self.assertIs(base.speech.verifier, base.net.verifier)
        self.assertIs(base.reader.core, base.core)
        self.assertEqual(base.status(), dict(self.source.status(), identity=self.identity))
        self.assertEqual(base.status()["concept_replay"], 1)
        self.assertEqual(base.status()["speech_slots"], 1)
        self.assertEqual(base.status()["replay"], 1)
        self.assertEqual(base.status()["sleep_cycles"], 1)
        for module in ("core", "net", "reader", "opt"):
            torch.testing.assert_close(getattr(base, module).state_dict(),
                                       getattr(self.source, module).state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(base.table, self.source.table, rtol=0, atol=0)
        _, hits = base.speech.recall(torch.tensor([1,3,6]))
        self.assertEqual(hits["memory"]["name"], "sea")

    def test_study_and_next_sleep_share_weights_and_persist_without_overwriting_parent(self):
        base = api.load_base(self.parent, device="cpu")
        study = base.learn_text("sky is blue", per_region=8)
        self.assertEqual(study["verifier"]["tokens"], 3)
        self.assertGreater(study["changed"], 0)
        before = {k:v.clone() for k,v in base.net.writer.state_dict().items()}
        stats = base.sleep(updates=1, seed=11)
        self.assertEqual(stats["lesson_feedback"]["decisions"], 8)
        self.assertGreater(stats["lesson_feedback"]["grad_norm"], 0)
        self.assertGreater(stats["edited"], 0)
        self.assertGreater(stats["replay"]["selected"], 0)
        self.assertEqual(stats["cycle"], 2)
        self.assertTrue(any(not torch.equal(v, before[k])
                            for k,v in base.core.native_writer.state_dict().items()))
        self.assertFalse(any(p.requires_grad for p in base.core.parameters()))
        child = self.root / "child"
        identity = base.save(child)
        reopened = api.load_base(child, device="cpu")
        self.assertEqual(reopened.identity, identity)
        self.assertEqual(reopened.metadata["base_parent"], self.identity)
        self.assertEqual(reopened.status()["sleep_cycles"], 2)
        self.assertEqual(reopened.status()["replay"], 2)
        self.assertEqual(reopened.metadata["pending_lessons"], 0)
        torch.testing.assert_close(base.core.state_dict(), reopened.core.state_dict(), rtol=0, atol=0)
        self.assertEqual(api.verify_files(self.parent)["identity"], self.identity)

    def test_delayed_correction_and_promotion_on_loaded_base(self):
        base = api.load_base(self.parent, device="cpu")
        teacher = base.teacher()
        attempt = teacher.predict("sky is")
        feedback = teacher.correct(attempt["ticket"], " blue", per_region=4)
        self.assertEqual(feedback["predicted_token"], attempt["predicted_token"])
        self.assertEqual(feedback["expected_token"], base.tokenizer.token_to_id("blue"))
        self.assertGreater(feedback["study"]["changed"], 0)
        support = torch.tensor([[1,3,6,5], [1,4,6,5]])
        transfer = torch.tensor([[1,6,3,5]])
        retention = torch.tensor([[1,5,6,4]])
        result = base.promote_speech(support, transfer, retention)
        self.assertEqual(result["verifier"]["tokens"], 6)
        self.assertEqual(set(result["promotion"]), {"memory", "skill"})

    def test_investigation_requests_only_chosen_observations(self):
        base = api.load_base(self.parent, device="cpu")
        candidates = examples(42, 2, base.net.bits, "cpu", "stable")[0][0]
        calls = []
        def observe(x):
            calls.append(x)
            return -x
        state, actions, stopped = base.investigate(candidates, observe, budget=3)
        self.assertEqual(len(calls), len(actions))
        self.assertEqual(len(set(actions)), len(actions))
        self.assertLessEqual(len(actions), 3)
        self.assertTrue(stopped or len(actions) == 3)
        for i, x in zip(actions, calls, strict=True):
            self.assertTrue(torch.equal(candidates[i], x))
        _, extra, _ = base.investigate(candidates, observe, budget=0, state=state)
        self.assertEqual(extra, [])
        self.assertEqual(len(calls), len(actions))

    def test_chosen_experience_and_later_feedback_reach_sleep(self):
        base = api.load_base(self.parent, device="cpu")
        # Fresh signed states disjoint from the fixture's archived practice.
        used = base.net.foundation.replay[-1]["inputs"]
        alphabet = torch.arange(128)
        options = 2*((alphabet[:, None] >> torch.arange(7)) & 1).float() - 1
        free = options[~(options[:, None] == used).all(-1).any(-1)]
        seen = []
        def visit(x):
            seen.append(x)
            return x.roll(1)
        # Force a non-stopping test policy only to guarantee eight observations.
        def choose(state, candidates, table):
            return torch.arange(candidates.size(1), -1, -1)[None], None
        with patch.object(base.net, "options", side_effect=choose):
            state, _, _ = base.investigate(free[:16], visit, budget=8)
        checks = free[16:24][None]
        base.consolidate(state, checks, checks.roll(1, -1))
        self.assertTrue(torch.equal(torch.stack(seen), base.net.foundation.replay[-1]["x"][0]))
        self.assertEqual(base.sleep()["lesson_feedback"]["decisions"], 16)

    def test_plateau_schedules_review_without_rejecting_a_lesson(self):
        base = api.load_base(self.parent, device="cpu")
        with patch.object(base.net, "learn_experience", side_effect=lambda *a: {"live_gain": -.001}), \
                patch.object(base, "sleep", return_value={"cycle": 2}) as sleep:
            for _ in range(2):
                self.assertFalse(base.learn(None, None, None, None)["sleep_due"])
            sleep.assert_not_called()
            self.assertTrue(base.learn(None, None, None, None)["sleep_due"])
            sleep.assert_called_once()

    def test_scoped_activation_and_corrupt_state_detection(self):
        base = api.load_base(self.parent, device="cpu")
        with patch.object(api, "POINTER", self.root/"test-pointer.json"), patch.dict(os.environ):
            os.environ.pop("SERENA_BASE", None)
            api.activate(base)
            self.assertEqual(api.default_path(), self.parent)
        damaged = self.root / "damaged"
        base.save(damaged)
        with (damaged / "sleep.safetensors").open("ab") as stream:
            stream.write(b"broken")
        with self.assertRaisesRegex(ValueError, "sleep.safetensors"):
            api.load_base(damaged, device="cpu")

    def test_language_training_preserves_the_complete_generation_and_shared_feedback(self):
        from serna.language import train_language
        train, valid = self.root/"study.txt", self.root/"validation.txt"
        train.write_text("sea is green\nsky is blue\n")
        valid.write_text("sky is green\nsea is blue\n")
        output = self.root/"trained"
        options = dict(steps=2, length=4, batch_size=2, vocab_size=128, learning_rate=.0003,
                       device="cpu", seed=7, evaluation_windows=2, quick_eval=True,
                       sleep_every=1, plastic_groups=1, rotation_interval=1)
        report = train_language(self.parent, train, valid, output, **options)
        self.assertEqual(report["native_feedback"]["updates"], 2)
        self.assertGreater(report["native_feedback"]["latest"]["writer_changed"], 0)
        child = api.load_base(output/"base", device="cpu")
        self.assertEqual(child.identity, report["generation"])
        self.assertEqual(child.status()["speech_slots"], 1)
        self.assertEqual(child.status()["sleep_cycles"], 1)
        self.assertEqual(child.status()["concept_replay"], 1)
        self.assertGreater(child.status()["token_steps"], self.source.status()["token_steps"])
        self.assertEqual(child.tokenizer.to_str(), self.source.tokenizer.to_str())
        again = self.root/"resumed"
        train_language(self.parent, train, valid, again, continue_from=output, **options)
        continued = api.load_base(again/"base", device="cpu")
        self.assertGreater(continued.status()["token_steps"], child.status()["token_steps"])
