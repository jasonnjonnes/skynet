"""CPU-only integration checks for the two reading paths and retention probe."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serna import developmental_exam as exam
from serna.custom import CustomSerena, SerenaConfig
from serna.language import _logits
from serna.receptive_data import pair
from serna.speech_skills import SpeechSkills
from tests.test_studio_regional import Letters


class Alphabet(Letters):
    def get_vocab_size(self):
        return 128


class DevelopmentalExamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            core = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
            core.verifier.ready.fill_(True)
            core.enable_batched()
            net = core.world_learner(128, bits=7).eval().requires_grad_(False)
            system = net.encoder.system
            net.writer, net.verifier.edit = core.native_writer, core.verifier
            cls.base = SimpleNamespace(identity="tiny", core=core, system=system, net=net,
                                       speech=SpeechSkills(system, "tiny", verifier=net.verifier),
                                       tokenizer=Alphabet(), table=net.encoder.base.cues)

    def test_actual_chat_same_facts_and_read_only_scoring(self):
        core = self.base.core
        before = {k: v.clone() for k, v in core.state_dict().items()}
        result = exam.evaluate(self.base, "test", pairs=1)
        json.dumps(result, allow_nan=False)
        self.assertTrue(all(torch.equal(before[k], v) for k, v in core.state_dict().items()))
        self.assertEqual(result["summary"]["live"], result["live"]["summary"])
        self.assertEqual(sum(result["summary"]["live"]["actions"].values()), 2)
        self.assertEqual(result["summary"]["erased"]["ties"], 1)
        self.assertEqual(len(result["conversations"][0]["turns"]), 3)
        self.assertEqual(result["summary"]["one_prompt"]["pairs"], 1)
        records = result["one_prompt"]["cases"][0]["episodes"]
        for record, expected in zip(records, pair("test", 0, 13903), strict=True):
            self.assertEqual(record["prompt"], " ".join((*expected.facts, expected.question)))
            self.assertEqual(record["answer"], expected.answer)
            self.assertEqual(record["foil"], expected.foil)
            for key in ("answer", "foil"):
                # Recompute every target from a fresh prefix with no future labels.
                prefix = [1, *record["prompt"].encode()]
                scores = []
                for token in (" " + record[key]).encode():
                    logits = _logits(core, torch.tensor([prefix]), 128)
                    scores.append(logits[0, -1].log_softmax(-1)[token].item())
                    prefix.append(token)
                self.assertAlmostEqual(record[key + "_score"], sum(scores)/len(scores), places=5)

    def test_validation_silence_history_and_token_weighted_retention(self):
        chat = exam.RegionalChat(self.base)
        states = []

        def complete(message, state, *, max_tokens):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(max_tokens, 12)
            self.assertEqual(state, states[-1] if states else None)
            states.append(message)
            return ("" if len(states) == 2 else "Hello"), message

        with patch.object(exam, "RegionalChat", return_value=chat), \
             patch.object(chat, "complete", complete):
            result = exam.evaluate(self.base, "validation", seed=12, pairs=1)
        self.assertEqual(result["live"]["split"], "validation")
        self.assertEqual(result["live"]["seed"], 12)
        self.assertEqual(result["summary"]["replies"], 2)
        self.assertEqual(result["conversations"][0]["turns"][1]["reply"], "")
        total, count = 0., 0
        for sentence in result["retention"]["sentences"]:
            tokens = torch.tensor([1, *sentence["text"].encode()])
            logits = _logits(self.base.core, tokens[None, :-1], 128)
            total += torch.nn.functional.cross_entropy(logits[0], tokens[1:], reduction="sum").item()
            count += len(tokens)-1
        self.assertEqual(result["summary"]["retention_tokens"], count)
        self.assertAlmostEqual(result["summary"]["retention_loss"], total/count, places=5)

    def test_training_split_is_never_evaluated(self):
        with self.assertRaises(ValueError):
            exam.evaluate(self.base, "train")
