"""Teacher integration on a real, tiny CPU core and private observations."""
from functools import partial
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from serna.base import SerenaBase
from serna.custom import CustomSerena, SerenaConfig
from serna.neural_verifier import NeuralVerifier
from serna.speech_skills import SpeechSkills


class Letters:
    def token_to_id(self, token):
        if token in ("<pad>", "<bos>"):
            return int(token == "<bos>")
        return ord(token)

    def encode(self, text, **options):
        return SimpleNamespace(ids=list(text.encode("ascii")))

    def encode_batch(self, texts, **options):
        return [self.encode(t) for t in texts]


class TeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(8123)
            model = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
            model.verifier.ready.fill_(True)
            model.enable_batched()
            system = model.verified_learner(128)
            net = SimpleNamespace(writer=system.optimizer,
                                  verifier=NeuralVerifier(model.verifier, width=32).eval())
        self.base = SimpleNamespace(core=model, system=system, net=net, tokenizer=Letters(),
                                    speech=SpeechSkills(system, "class", verifier=net.verifier),
                                    refresh=Mock())
        self.base.learn_text = Mock(wraps=partial(SerenaBase.learn_text, self.base))
        self.teacher = SerenaBase.teacher(self.base)

    def test_external_feedback_is_delayed_signed_and_single_use(self):
        t = self.teacher
        weight = self.base.core.blocks[-1].output.weight
        before = weight.clone()
        earlier = t.predict("Sea")
        later = t.predict("Air")
        self.base.learn_text.assert_not_called()
        self.assertFalse(t.memory.count.any())
        self.assertTrue(torch.equal(weight, before))
        target = "x" if later["predicted_token"] != ord("x") else "z"
        negative = t.correct(later["ticket"], target, explanation="Here is why.", per_region=8)
        self.assertFalse(negative["token_correct"])
        self.assertAlmostEqual(negative["signed_error"], -later["confidence"])
        self.assertGreater(negative["write_rate"], 0)
        self.assertGreater(negative["study"]["changed"], 0)
        self.assertFalse(torch.equal(weight, before))
        self.assertTrue(t.memory.slow.any())
        self.assertTrue(t.monitor.any())
        self.base.learn_text.assert_called_once_with(["Air" + target, "Here is why."], per_region=8)
        # Construct a matching label solely to exercise the positive feedback branch.
        positive = t.correct(earlier["ticket"], chr(earlier["predicted_token"]), per_region=8)
        self.assertTrue(positive["token_correct"])
        self.assertAlmostEqual(positive["signed_error"], 1 - earlier["confidence"])
        with self.assertRaisesRegex(ValueError, "already graded"):
            t.correct(earlier["ticket"], "Y")
        self.assertEqual(int(t.counts.sum()), 2)

    def test_failed_commit_leaves_attempt_and_session_intact(self):
        t = self.teacher
        ticket = t.predict("Go")["ticket"]
        with patch.object(self.base, "learn_text", side_effect=RuntimeError("commit failed")):
            with self.assertRaisesRegex(RuntimeError, "commit failed"):
                t.correct(ticket, "!")
        self.assertFalse(t.memory.fast.any())
        self.assertFalse(t.monitor.any())
        t.correct(ticket, "!", per_region=4)
        self.assertEqual(int(t.counts.sum()), 1)

    def test_checked_arithmetic_correction_is_studied_after_the_attempt(self):
        from serna.arithmetic_teacher import Question
        result = self.teacher.teach_arithmetic(Question("*", 4, 4), length=16, per_region=8)
        exam = result["two_digit_exam"]
        self.assertEqual(exam["answer"], 16)
        self.assertEqual(exam["correct"], exam["guess"] == 16)
        self.assertIn("4, 8, 12, 16", exam["explanation"])
        self.assertEqual(result["expected_token"], ord("1"))
        self.assertEqual(result["study"]["documents"], 2)
        self.assertEqual(result["study"]["tokens"], result["study"]["verifier"]["tokens"])
