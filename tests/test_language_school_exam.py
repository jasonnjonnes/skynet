"""Read-only English evaluation tests, including real CPU regional inference."""

import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import ByteLevel, Whitespace

from serna import language_school_exam as exam
from serna.custom import CustomSerena, SerenaConfig
from serna.language import _logits
from serna.language_school_data import Lesson, lessons


def lesson(**changes):
    fields = dict(topic="color", passage="Read this", question="Which?",
                  answer="blue sky", choices=("red", "blue sky"), explanation="secret")
    return Lesson(**{**fields, **changes})


class ExamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        words = "<pad> <unk> <bos> <eos> Read this Question : Which ? Answer blue red sky sea secret".split()
        self.ids = dict(zip(words, range(len(words))))
        tokenizer = Tokenizer(WordLevel(self.ids, unk_token="<unk>"))
        tokenizer.pre_tokenizer = Whitespace()
        self.base = SimpleNamespace(tokenizer=tokenizer, table=torch.zeros(1))
        self.calls = []

    def scripted(self, base, rows):
        # The model prefers "blue sky" by mean log probability and "red"
        # by total log probability. Without the passage "red" wins both.
        self.calls.append([base.tokenizer.decode(r) for r in rows])
        probs = torch.zeros(len(rows), max(map(len, rows)), len(self.ids))
        for i, row in enumerate(rows):
            for j, token in enumerate(row):
                if token == self.ids[":"]:
                    values = (.40, .39, .21) if self.ids["Read"] in row else (.20, .60, .20)
                    probs[i, j, [self.ids[w] for w in ("blue", "red", "sea")]] = torch.tensor(values)
                elif token == self.ids["blue"]:
                    probs[i, j, [self.ids["sky"], self.ids["sea"]]] = torch.tensor([.9, .1])
                else:
                    probs[i, j, self.ids["<eos>"]] = 1.
        return probs.log()

    def test_ranks_and_free_response(self):
        with patch.object(exam, "_forward", self.scripted):
            result = exam.evaluate(self.base, [lesson()])
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["total_logprob_accuracy"], 0)
        self.assertEqual(result["without_passage_accuracy"], 0)
        self.assertEqual(result["passage_accuracy_gain"], 1)
        self.assertEqual(result["answer_tokens"], 2)
        self.assertAlmostEqual(result["loss"], -math.log(.4 * .9) / 2)
        self.assertAlmostEqual(result["passage_loss_gain"], math.log(2) / 2, places=6)
        self.assertEqual(result["generated"][0]["generated"], "blue sky")
        self.assertTrue(result["generated"][0]["exact"])
        prompt = "<bos> Read this Question : Which ? Answer :"
        self.assertEqual(self.calls[:3], [[prompt], [prompt + " blue"], [prompt + " blue sky"]])
        self.assertNotIn("secret", str(self.calls))
        self.assertNotIn("red", str(self.calls))

    def test_topic_counts_shared_prefix_and_token_weighting(self):
        items = [lesson(), lesson(answer="red", choices=("blue sky",)),
                 lesson(topic="location", choices=("blue sea",))]
        with patch.object(exam, "_forward", self.scripted):
            result = exam.evaluate(self.base, iter(items), max_generate=2)
        self.assertEqual(result["by_topic"]["color"]["accuracy"], .5)
        self.assertEqual(result["by_topic"]["location"]["accuracy"], 1.)
        self.assertEqual(result["accuracy"], 2/3)
        self.assertAlmostEqual(result["loss"], -(2 * math.log(.36) + math.log(.39)) / 5)
        self.assertEqual([s["topic"] for s in result["generated"]], ["color", "location"])

    def test_tied_gold_never_wins_and_invalid_choices_fail_closed(self):
        with patch.object(exam, "_forward", return_value=torch.zeros(4, 16, len(self.ids))):
            result = exam.evaluate(self.base, [lesson()], max_generate=0)
        self.assertEqual(result["ties"], 1)
        self.assertEqual(result["accuracy"], 0)
        self.assertEqual(result["generated"], [])
        for choices in ((), ("blue  sky",), ("missing",)):
            with self.assertRaises(ValueError):
                exam.evaluate(self.base, [lesson(choices=choices)])

    def test_native_batched_loss_matches_fresh_prefix_each_token(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(104)
            core = self.base.core = CustomSerena(SerenaConfig.tiny()).eval()
        core.enable_batched()
        before = {k: v.clone() for k, v in core.state_dict().items()}
        with patch.object(core, "observe", wraps=core.observe) as observe:
            result = exam.evaluate(self.base, [lesson()], max_generate=0)
        for call in observe.call_args_list:
            self.assertFalse(call.kwargs["update_memory"])
            self.assertEqual(call.kwargs["handoff"], "direct")
            self.assertEqual(call.args[2].fast_weights.count_nonzero().item(), 0)
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in core.state_dict().items()))
        prefix = [self.ids["<bos>"]] + self.base.tokenizer.encode(
            "Read this\nQuestion: Which?\nAnswer:", add_special_tokens=False).ids
        nll = 0.
        with torch.no_grad():
            for word in ("blue", "sky"):
                logits = _logits(core, torch.tensor([prefix]), len(self.ids))
                nll -= logits[0, -1].log_softmax(-1)[self.ids[word]].item()
                prefix.append(self.ids[word])
        self.assertAlmostEqual(result["loss"], nll/2, places=5)

    def test_real_lesson_cycle_with_byte_tokens(self):
        vocab = ["<pad>", "<bos>", "<eos>", "<unk>", *sorted(ByteLevel.alphabet())]
        tokenizer = Tokenizer(BPE({w: i for i, w in enumerate(vocab)}, []))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        self.base.tokenizer = tokenizer
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(14)
            self.base.core = CustomSerena(SerenaConfig.tiny()).eval()
        self.base.core.enable_batched()
        items = lessons("test", 9, 9)
        result = exam.evaluate(self.base, items, max_generate=2)
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result["by_topic"]), 9)
        self.assertEqual(result["chance"], .25)
        self.assertEqual(result["answer_tokens"], sum(len((" " + l.answer).encode()) for l in items))
        self.assertEqual(len(result["generated"]), 2)
