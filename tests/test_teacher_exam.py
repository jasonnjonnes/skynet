"""No oracle during prediction and equivalent serial/packed verification evidence."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from serna.arithmetic_teacher import Question, grade
from serna.custom import CustomSerena, SerenaConfig
from serna.learning_evidence import GradeBook
from serna.subconscious_regional import propose
from serna.teacher_exam import answers, digit_scores, traces
from serna.teacher_trials import DigitLesson


class ArithmeticProbeTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(911)
            model = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
        model.verifier.ready.fill_(True)
        words = ["<bos>", "<pad>", "<unk>", "What", "is", "Answer", "times", "plus", "?", ":", "="]
        words += list("0123456789")
        self.tok = Tokenizer(models.WordLevel({name:i for i,name in enumerate(words)}, unk_token="<unk>"))
        self.tok.pre_tokenizer = pre_tokenizers.Whitespace()
        self.system = model.verified_learner(len(words))
        self.q = Question("*", 4, 4)

    def test_exact_two_digit_distribution(self):
        scores = torch.zeros(22, 18)
        scores[0,1] = scores[2,6] = 12
        scores[11,9] = scores[21,2] = 12
        prob = digit_scores(scores, list(range(10))).exp()
        self.assertEqual(prob.argmax(1).tolist(), [16, 92])
        torch.testing.assert_close(prob.sum(1), torch.ones(2))

    def test_answer_before_correction_and_same_snapshots(self):
        questions = [self.q, Question("+", 2, 2)]
        with patch("serna.teacher_exam.grade", side_effect=AssertionError("premature teacher")):
            scores = answers(self.system, self.tok, questions)
        self.assertEqual(scores.shape, (2, 100))
        activity, errors = traces(self.system, self.tok, questions, scores)
        self.assertEqual(activity.shape, (4, 48))
        self.assertEqual(errors.shape, activity.shape)
        book = GradeBook(lambda _, f: (f.answer, "oracle"))
        attempt = book.predict("multiply", self.q.key, scores[0])
        teacher = grade(self.q, attempt.answer)
        mark = book.resolve(attempt.ticket, teacher)
        with self.assertRaises(ValueError):
            DigitLesson(self.system, self.tok, self.q, replace(mark, target=13), teacher, True)
        lesson = DigitLesson(self.system, self.tok, self.q, mark, teacher, True)
        prior = self.system.empty(1)
        direct, x = propose(self.system, lesson, prior)
        other, y = propose(self.system, list(lesson), prior)
        torch.testing.assert_close(direct.slow, other.slow)
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)
