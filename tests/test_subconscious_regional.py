"""Exercise feedback through the real regional block on a tiny frozen CPU model."""
import unittest

import torch

from serna.custom import CustomSerena, Event, REGIONS, SerenaConfig
from serna.subconscious import Subconscious
from serna.subconscious_regional import RegionalLearner


class RegionalLearnerTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(387)
            self.core = CustomSerena(SerenaConfig.tiny()).eval().requires_grad_(False)
            self.writer = Subconscious().eval()
        self.learner = RegionalLearner(self.core, self.writer, inputs=4, outputs=3)
        self.memory = self.learner.empty(2)
        self.ids = torch.tensor([[1, 8, 19, 31], [1, 15, 12, 0]])
        self.events = torch.full((2,), Event.SPEECH)
        self.options = dict(valid=self.ids.ne(0), update_memory=False)
        self.tokens = torch.tensor([42, 87])

    def test_restrict_read_and_feedback_to_active_vocabulary(self):
        learner = RegionalLearner(self.core, self.writer, inputs=4, outputs=3, vocabulary=64)
        _, r = learner.read(self.ids, self.events, self.core.initial_state(2), **self.options)
        self.assertEqual(r.logits.shape, (2, 64))
        learner.learn(self.memory, r, torch.tensor([1, 63]))
        with self.assertRaises(ValueError):
            learner.learn(self.memory, r, self.tokens)

    def check_read(self, state, memory):
        step, reading = self.learner.read(self.ids, self.events, state, memory, **self.options)
        direct = self.core.observe(self.ids, self.events, state,
                                   core_edits=self.learner.edits(memory), **self.options)
        actual = direct.hidden[[0, 1], [3, 2]]
        self.assertTrue(torch.equal(step.hidden, direct.hidden))
        self.assertTrue(torch.equal(reading.hidden, actual))
        self.assertTrue(torch.equal(reading.logits, self.core.speech_logits(actual)))
        self.assertEqual(reading.input_activity.shape, (2, len(REGIONS), 4))
        return step, reading

    def test_feedback_changes_real_logits_without_mutating_core_or_history(self):
        prior = self.core.observe(self.ids[:, :2], self.events, self.core.initial_state(2)).state
        snapshot = prior.snapshot()
        originals = [(m, {k: v.clone() for k, v in m.state_dict().items()}) for m in (self.core, self.writer)]
        bare, _ = self.check_read(prior, None)
        before, prediction = self.check_read(prior, self.memory)
        self.assertTrue(torch.equal(bare.hidden, before.hidden))
        updated, decision = self.learner.learn(self.memory, prediction, self.tokens)
        self.assertTrue(all(x.count_nonzero() == 0 for x in self.memory.tensors()))
        self.assertTrue(updated.fast.count_nonzero() > 0)
        self.assertFalse(updated.slow.any())
        self.assertFalse(any(x.requires_grad for x in (*updated.tensors(), *vars(decision).values())))
        after, revised = self.check_read(prior, updated)
        self.assertFalse(torch.equal(prediction.hidden, revised.hidden))
        self.assertFalse(torch.equal(prediction.logits, revised.logits))
        # Last-block edits follow its recurrence and its raw mixed activation.
        self.assertTrue(torch.equal(before.state.recurrence, after.state.recurrence))
        self.assertTrue(torch.equal(prediction.input_activity, revised.input_activity))
        restored, _ = self.check_read(prior, updated.reset_to_slow())
        self.assertTrue(torch.equal(restored.hidden, bare.hidden))
        torch.testing.assert_close(vars(restored.state), vars(bare.state), atol=0, rtol=0)
        torch.testing.assert_close(vars(prior), vars(self.core.restore(snapshot)), atol=0, rtol=0)
        for module, original in originals:
            torch.testing.assert_close(module.state_dict(), original, atol=0, rtol=0)
            self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_consolidated_edit_survives_fresh_session_and_is_row_local(self):
        _, prediction = self.check_read(self.core.initial_state(2), None)
        def commit(tokens):
            changed, _ = self.learner.learn(self.memory, prediction, tokens, consolidate=True)
            reset = changed.reset_to_slow()
            self.assertTrue(torch.equal(reset.fast, changed.slow))
            self.assertTrue(reset.fast.count_nonzero() > 0)
            self.assertTrue(all(not v.any() for v in reset.tensors()[2:]))
            return reset

        saved = commit(self.tokens)
        alternate = commit(torch.tensor([93, 87]))
        n = len(REGIONS)
        self.assertFalse(torch.equal(saved.fast[:n], alternate.fast[:n]))
        self.assertTrue(torch.equal(saved.fast[n:], alternate.fast[n:]))
        _, active = self.check_read(self.core.initial_state(2), saved)
        _, other = self.check_read(self.core.initial_state(2), alternate)
        _, inactive = self.check_read(self.core.initial_state(2), None)
        self.assertFalse(torch.equal(active.hidden, inactive.hidden))
        self.assertFalse(torch.equal(active.logits[0], other.logits[0]))
        self.assertTrue(torch.equal(active.logits[1], other.logits[1]))
        self.assertTrue(torch.equal(inactive.logits, prediction.logits))

    def test_missing_input_or_feedback_is_rejected(self):
        state = self.core.initial_state(2)
        _, reading = self.check_read(state, self.memory)
        with self.assertRaises(ValueError):
            self.learner.learn(self.memory, reading, self.tokens[:1])
        with self.assertRaises(ValueError):
            self.learner.read(self.ids, self.events, state, valid=torch.zeros_like(self.ids, dtype=torch.bool))
