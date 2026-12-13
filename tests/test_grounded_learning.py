"""Check the online and delayed write paths on an actual small CPU writer."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from serna.grounded_codes import Codes
from serna.grounded_learning import Learner
from serna.grounded_world import course
from serna.metaplastic import MetaWriter
from serna.neural_verifier import NeuralVerifier
from serna.verification import EditVerifier


class GroundedLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(671)
        def signs(rows, width):
            return (2 * torch.randint(2, (rows, width), generator=rng) - 1).float()
        cls.codes = Codes(signs(200, 16), signs(100, 12))
        study = course(437, 0).study
        # Include individual words and commands in the first replay window.
        cls.x = cls.codes.text(study.text[50:250])
        cls.y = cls.codes.event(study.event[50:250])

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(936)
            self.writer = MetaWriter()
            self.writer.expand(32)
            self.writer.uncapped = True
            self.writer.eval().requires_grad_(False)
            self.verifier = NeuralVerifier(EditVerifier(), width=32).eval().requires_grad_(False)

    def make(self, mode):
        return Learner(self.codes, self.writer, self.verifier, mode)

    def test_awake_updates_have_no_gradients_and_no_cross_learner_state(self):
        natural, second = self.make("natural"), self.make("natural")
        blank = tuple(t.clone() for t in second.memory.tensors())
        with patch("torch.autograd.backward", side_effect=AssertionError("Awake backward pass")):
            for x, y in zip(self.x[:12], self.y[:12], strict=True):
                natural.observe(x, y)
        self.assertEqual(natural.updates, 12)
        self.assertEqual(natural.memory.count.item(), 12)
        self.assertTrue(natural.fast.any())
        self.assertTrue(natural.persistent.any())
        self.assertTrue(torch.equal(natural.persistent, natural.memory.slow[0]))
        self.assertFalse(any(t.requires_grad for t in natural.memory.tensors()))
        self.assertEqual(second.updates, 0)
        torch.testing.assert_close(second.memory.tensors(), blank, atol=0, rtol=0)
        self.assertFalse(any(p.grad is not None for p in self.writer.parameters()))

    def test_feedback_uses_only_the_pre_observation_prediction_and_trace(self):
        agent = self.make("natural")
        agent.observe(self.x[0], self.y[0])
        state = agent.memory
        x, y = self.x[1:2], self.y[1:2]
        prior, confidence = agent.confidence(state, x)
        self.assertEqual(confidence.shape, y.shape)
        self.assertTrue(((0 <= confidence) & (confidence <= 1)).all())
        expected_trace = .5 * (state.trace + prior.tanh()[..., None] * x[:, None])
        calls = []
        def read(_, args):
            calls.append(("read", args[0].clone()))
        def write(_, args):
            calls.append(("write", args[2].clone()))
        head = self.verifier.answer.net.register_forward_pre_hook(read)
        writer = self.writer.register_forward_pre_hook(write)
        try:
            with patch.object(self.writer, "feedback", wraps=self.writer.feedback) as feedback:
                for outcome in (y, -y):
                    agent.local(state, x, outcome)
                    args, kwargs = feedback.call_args
                    expected = ((prior > 0).eq(outcome > 0).float() - confidence) * (outcome != 0)
                    torch.testing.assert_close(args[1], expected)
                    torch.testing.assert_close(kwargs["trace"], expected_trace)
        finally:
            head.remove()
            writer.remove()
        self.assertEqual([name for name, _ in calls], ["read", "write"] * 2)
        torch.testing.assert_close(calls[0][1], calls[2][1])
        self.assertFalse(torch.equal(calls[1][1], calls[3][1]))
        self.assertEqual(state.count.item(), 1)

    def test_adam_matches_online_masked_binary_cross_entropy(self):
        agent = self.make("adam")
        head = torch.nn.Parameter(torch.zeros_like(agent.fast))
        opt = torch.optim.Adam([head], lr=.003)
        with patch.object(self.writer, "forward", side_effect=AssertionError("Unexpected writer")):
            for i in (0, 1, 65, 66):
                x, y = self.x[i], self.y[i]
                selected = y.ne(0)
                opt.zero_grad(set_to_none=True)
                err = F.binary_cross_entropy_with_logits((head @ x)[selected], ((y+1)*.5)[selected])
                err.backward()
                opt.step()
                agent.observe(x, y)
                torch.testing.assert_close(agent.fast, head)
        self.assertEqual(agent.updates, 4)
        torch.testing.assert_close(agent.fast, agent.persistent)

    def test_association_uses_only_observed_prefix(self):
        agent = self.make("association")
        with patch("torch.autograd.backward", side_effect=AssertionError("Unexpected gradients")):
            for x, y in zip(self.x[:5], self.y[:5], strict=True):
                agent.observe(x,y)
        torch.testing.assert_close(agent.persistent, self.y[:5].T @ self.x[:5])
        self.assertEqual(agent.updates, 5)

    def test_sleep_differentiates_through_earlier_writes_only(self):
        awake, sleeper = self.make("natural"), self.make("sleep")
        self.assertIsNot(sleeper.writer, self.writer)
        original = {key:v.clone() for key,v in self.writer.state_dict().items()}
        verified = {key:v.clone() for key,v in self.verifier.state_dict().items()}
        with patch("torch.autograd.backward", side_effect=AssertionError("Premature gradients")):
            for i in range(100):
                for learner in (awake, sleeper):
                    learner.observe(self.x[i], self.y[i])
                if i == 83:
                    # The last sixteen examples must only supply delayed credit.
                    expected = self.expected_loss(awake, 84, 100)
        torch.testing.assert_close(awake.memory.tensors(), sleeper.memory.tensors(), rtol=0, atol=0)
        self.assertEqual(sleeper.pending.count.item(), 76)
        calls = []
        def record(_, args):
            calls.append((torch.is_grad_enabled(), args[1].clone(), args[2].clone()))
        hook = sleeper.writer.register_forward_pre_hook(record)
        try:
            sleeper.sleep(self.x[76:100], self.y[76:100])
        finally:
            hook.remove()
        self.assertEqual([grad for grad, *_ in calls], [True]*8 + [False]*24)
        for j, (_, cue, target) in enumerate(calls):
            i = 76 + (j if j < 8 else j-8)
            torch.testing.assert_close(cue[0], self.x[i])
            torch.testing.assert_close(target[0], self.y[i])
        self.assertAlmostEqual(sleeper.sleeps[0]["loss"], expected, places=6)
        self.assertGreater(sleeper.sleeps[0]["grad"], 0.)
        self.assertGreater(sleeper.sleeps[0]["drift"], 0.)
        self.assertTrue(any(not torch.equal(t, original[k]) for k,t in sleeper.writer.state_dict().items()))
        self.assertFalse(any(p.grad is not None or p.requires_grad for p in sleeper.writer.parameters()))
        self.assertEqual(sleeper.memory.count.item(), 100)
        self.assertEqual(sleeper.updates, 100)
        self.assertIsNone(sleeper.pending)
        with self.assertRaises(ValueError):
            sleeper.sleep(self.x[76:100], self.y[76:100])
        torch.testing.assert_close(self.writer.state_dict(), original, rtol=0, atol=0)
        torch.testing.assert_close(self.verifier.state_dict(), verified, rtol=0, atol=0)
        # A repeat learner after practice must begin at its own unmodified origin.
        fresh = self.make("sleep")
        self.assertFalse(fresh.fast.any())
        self.assertEqual(fresh.updates, 0)
        torch.testing.assert_close(fresh.writer.state_dict(), original, rtol=0, atol=0)

    def expected_loss(self, learner, start, stop):
        x, y = self.x[start:stop], self.y[start:stop]
        mask = y.ne(0)
        return float(torch.stack([
            F.binary_cross_entropy_with_logits((x @ head.T)[mask], ((y+1)*.5)[mask])
            for head in (learner.fast, learner.persistent)
        ]).mean())

    def test_incomplete_or_duplicate_experience_is_rejected(self):
        learner = self.make("sleep")
        with self.assertRaises(ValueError):
            learner.sleep(self.x[:24], self.y[:24])
        with self.assertRaises(ValueError):
            learner.observe(self.x[:2], self.y[:2])
        self.assertEqual(learner.updates, 0)
        self.assertFalse(learner.memory.count.any())
        with self.assertRaises(ValueError):
            self.make("not-a-learner")
