"""Check matched multi-turn scoring independently of spontaneous generation."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serna import receptive_exam as exam
from serna.custom import Action, CustomSerena, Event, SerenaConfig
from serna.receptive_data import Episode
from serna.speech_skills import SpeechSkills
from serna.studio_regional import RegionalChat
from tests.test_studio_regional import Letters


def matched(_, index, seed):
    topic = ("weak", "strong", "flat")[index]
    return (Episode((topic + "L", "next"), "Q", "A", "B", topic),
            Episode((topic + "R", "next"), "Q", "B", "A", topic))


class ReceptiveExamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
            model.verifier.ready.fill_(True)
            model.enable_batched()
            net = model.world_learner(128, bits=7).eval().requires_grad_(False)
            system = net.encoder.system
            net.writer, net.verifier.edit = model.native_writer, model.verifier
            base = SimpleNamespace(identity="test", core=model, net=net, system=system,
                                   speech=SpeechSkills(system, "test", verifier=net.verifier),
                                   tokenizer=Letters())
            cls.chat = RegionalChat(base)

    def test_strict_preference_vs_directional_shift_and_erasure(self):
        sessions = []

        def listen(text, cache):
            if cache is None:
                cache = []
                sessions.append(cache)
            cache.append(text)
            action = Action.WAIT if text == "Q" else Action.REFLECT
            return SimpleNamespace(action=torch.tensor([action])), cache

        def score(chat, step, state, question, answer, foil):
            self.assertFalse(torch.is_grad_enabled())
            gap = {"weakL": 2., "weakR": 1., "strongL": 1., "strongR": -3.,
                   "flatL": 1., "flatR": 1., "Q": .25}[state[0]]
            values = {"A": -5.+gap, "B": -5.}
            return values[answer], values[foil]

        with patch.object(exam, "pair", matched), patch.object(exam, "score", score):
            result = exam.evaluate(SimpleNamespace(listen=listen), "test", 3)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        summary = result["summary"]
        self.assertEqual(summary["ordering"], 2/3)
        self.assertEqual(summary["margin_shift"], 5/3)
        self.assertEqual(summary["solved"], 1/3)
        self.assertEqual(summary["accuracy"], 4/6)
        self.assertEqual(summary["ties"], 1)
        self.assertEqual(summary["actions"], {"WAIT": 6})
        self.assertEqual(summary["fact_actions"], {"REFLECT": 12})
        self.assertEqual(result["by_topic"]["weak"]["solved"], 0.)
        self.assertEqual(result["by_topic"]["weak"]["ordering"], 1.)
        self.assertEqual(result["erased"]["accuracy"], .5)
        self.assertEqual(result["erased"]["ties"], 3)
        self.assertEqual(result["erased"]["solved"], 0.)
        self.assertEqual(sessions.count(["Q"]), 1)
        self.assertEqual([s for s in sessions if len(s) > 1],
                         [[t + side, "next", "Q"] for t in ("weak", "strong", "flat")
                          for side in ("L", "R")])

    def test_batched_forks_match_independent_live_token_steps_without_learning(self):
        chat = self.chat
        _, state = chat.listen("X", None)
        step, state = chat.listen("Q", state)
        pristine = chat.snapshot(state)
        before = step.hidden.clone()
        answers = ("Boy", "A")

        def single(text):
            fork = chat.restore(pristine)
            question = torch.tensor([chat.bos, ord("Q")])
            recalled, _ = chat.skills.recall(question)
            fork.memory.fast.add_(recalled.fast)
            edits = chat.system.edits(fork.memory)
            current = step
            terms = []
            tokens = list((" " + text).encode("ascii"))
            for i, token in enumerate(tokens):
                if i:
                    current = chat.model.observe(torch.tensor([[tokens[i-1]]]), torch.tensor([Event.SPEECH]),
                                                 fork.native, core_edits=edits, update_memory=False)
                    fork.native = current.state
                logits = chat.model.speech_logits(current.hidden[:, -1], 128)
                logits[:, chat.blocked] = -torch.inf
                terms.append(logits.log_softmax(-1)[0, token].item())
            return sum(terms) / len(terms)

        expected = [single(a) for a in answers]
        with patch.object(chat.system, "learn", side_effect=AssertionError("Reply reached writer")), \
             patch.object(chat, "listen", side_effect=AssertionError("Reply reached chat")), \
             patch.object(chat.skills, "recall", wraps=chat.skills.recall) as recall:
            scores = exam.score(chat, step, state, "Q", *answers)
            reverse = exam.score(chat, step, state, "Q", *reversed(answers))
        for call in recall.call_args_list:
            self.assertEqual(call.args[0].tolist(), [chat.bos, ord("Q")])
        torch.testing.assert_close(torch.tensor(scores), torch.tensor(expected), atol=2e-6, rtol=1e-6)
        self.assertEqual(scores, reverse[::-1])
        self.assertTrue(torch.equal(step.hidden, before))
        for name, original in chat.restore(pristine).tensors().items():
            self.assertTrue(torch.equal(original, state.tensors()[name]), name)

    def test_real_chat_never_generates_or_commits_test_answers(self):
        chat = self.chat
        episodes = (Episode(("X", "Z"), "Q", "A", "B", "test"),
                    Episode(("Y", "Z"), "Q", "B", "A", "test"))
        before = {k: p.clone() for k, p in chat.model.state_dict().items()}
        with patch.object(exam, "pair", return_value=episodes), \
             patch.object(chat, "complete", side_effect=AssertionError("Unexpected generation")), \
             patch.object(chat, "listen", wraps=chat.listen) as listener, \
             patch.object(chat.system, "learn", wraps=chat.system.learn) as learn:
            result = exam.evaluate(chat, "test", 1, erased=False)
        self.assertIsNone(result["erased"])
        self.assertEqual([c.args[0] for c in listener.call_args_list], ["X", "Z", "Q", "Y", "Z", "Q"])
        self.assertEqual(learn.call_count, 6)
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in chat.model.state_dict().items()))

    def test_single_token_scores_need_no_followup_observation(self):
        chat = self.chat
        step, state = chat.listen("Q", None)
        logits = chat.model.speech_logits(step.hidden[:, -1], 128)
        logits[:, chat.blocked] = -torch.inf
        expected = logits.log_softmax(-1)[0, [65, 66]]
        def encoded(text, **_):
            return SimpleNamespace(ids=[{" A": 65, " B": 66}[text]])
        with patch.object(chat.tokenizer, "encode", encoded), \
             patch.object(chat.model, "observe", side_effect=AssertionError("Unexpected follow-up")):
            first, second = exam.score(chat, step, state, "Q", "A", "B")
        torch.testing.assert_close(torch.tensor([first, second]), expected)

    def test_reject_invalid_panels_and_collapsed_candidates(self):
        with self.assertRaises(ValueError):
            exam.evaluate(self.chat, "test", 0)
        item = matched("test", 0, 7)[0]
        with patch.object(exam, "pair", return_value=(item, item)), self.assertRaises(ValueError):
            exam.evaluate(self.chat, "test", 1)
        with self.assertRaises(ValueError):
            exam.score(self.chat, None, None, "Q", "A", "A")
