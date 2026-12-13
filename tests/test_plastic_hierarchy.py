"""Exercise real native writes, with scripted grades for promotion policy only."""
import unittest
from unittest.mock import Mock

import torch

from serna.custom import CustomSerena, Event, REGIONS, SerenaConfig
from serna.plastic_hierarchy import Outcome, PlasticSession, decide


class PlasticHierarchyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(718)
            self.core = CustomSerena(SerenaConfig.tiny()).attach_verifier()
        self.core.eval().requires_grad_(False)
        self.core.enable_batched()
        # Exercise both vote paths deterministically. These are untrained
        # tiny fixtures and the scripted outcomes do not measure accuracy.
        self.core.verifier.ready.fill_(True)
        self.core.verifier.threshold.zero_()
        self.system = self.core.verified_learner(64)
        self.answers = {f"lesson-{i}": 32+i for i in range(10)}

        def checker(attempt, feedback):
            if attempt.key in self.answers and feedback == self.answers[attempt.key]:
                return feedback, "test-oracle"
            return None

        self.session = PlasticSession(self.system, checker, "tiny-v1", "navigation")
        self.cue = torch.tensor([1., 0., 0.])
        self.weight = self.core.blocks[self.system.layer].output.weight

    def reader(self, key, phrasing):
        ids = torch.tensor([[1, 4 + int(key.split("-")[-1]), 16 + phrasing, 24]])

        def read(memory):
            _, reading = self.system.read(
                ids, torch.tensor([Event.SPEECH]), self.core.initial_state(1),
                memory, handoff="direct", update_memory=False)
            return reading
        return read

    def lesson(self, mark, feedback):
        self.assertEqual(mark.target, feedback)
        return [(self.reader(mark.attempt.key, i), torch.tensor([mark.target])) for i in range(4)]

    def attempt(self, i):
        key = f"lesson-{i}"
        reading = self.reader(key, 0)(self.session.active)
        return self.session.predict(key, reading.logits[0])

    def teach(self, *indices):
        for i in indices:
            guess = self.attempt(i)
            mark, vote = self.session.correct(guess.ticket, self.answers[guess.key], self.lesson)
            self.assertEqual(mark.attempt, guess)
            self.assertTrue(vote.accept.item())

    @staticmethod
    def grades(changed, *, regress=0):
        """Only the changed branch gains answers and risks prior skills."""
        rows = {"lesson-0": ("recall", changed, .98)}
        for kind in ("transfer", "replication"):
            rows.update({f"{kind}-{i}": (kind, changed, .95) for i in range(3)})
        rows.update({f"old-{i}": ("retention", not (changed and i < regress), .98)
                     for i in range(8)})
        return rows

    def test_reset_abandons_unresolved_work_and_rejects_other_spaces(self):
        from serna.skill_library import SkillLibrary
        ticket = self.attempt(0).ticket
        self.session.reset()
        with self.assertRaises(ValueError):
            self.session.correct(ticket, 32, self.lesson)
        with self.assertRaises(ValueError):
            self.system.plastic_session(lambda *_: None, "base", "math", SkillLibrary("other"))

    def test_verified_four_observations_duplicate_and_protected_regions(self):
        s = self.session
        original = [v.clone() for v in s.active.tensors()]
        first = self.attempt(0)
        forbidden = Mock(side_effect=AssertionError("invalid teacher reached the writer"))
        with self.assertRaises(ValueError):
            s.correct(first.ticket, self.answers[first.key]+1, forbidden)
        forbidden.assert_not_called()
        torch.testing.assert_close(s.active.tensors(), tuple(original), rtol=0, atol=0)
        self.assertFalse(s.learned)

        mark, vote = s.correct(first.ticket, self.answers[first.key], self.lesson)
        self.assertTrue(vote.accept.item())
        self.assertEqual(mark.source, "test-oracle")
        self.assertEqual(s.learned, {first.key})
        for i, region in enumerate(REGIONS):
            if region in ("subconscious", "monitor"):
                for prior, actual in zip(original, s.active.tensors(), strict=True):
                    self.assertTrue(torch.equal(prior[i], actual[i]))
            else:
                self.assertEqual(s.active.count[i].item(), 4)
                self.assertGreater(s.active.slow[i].count_nonzero().item(), 0)

        saved = tuple(t.clone() for t in s.active.tensors())
        duplicate = self.attempt(0)
        with self.assertRaises(ValueError):
            s.correct(duplicate.ticket, self.answers[duplicate.key], forbidden)
        forbidden.assert_not_called()
        torch.testing.assert_close(s.active.tensors(), saved, rtol=0, atol=0)

    def test_unverified_exposure_expires_and_negative_vote_restores_every_field(self):
        s = self.session
        reading = self.reader("lesson-0", 1)(s.active)
        hint = s.remember_briefly(reading, torch.tensor([32]))
        self.assertTrue(hint.fast.count_nonzero())
        self.assertFalse(hint.fast[-2:].count_nonzero())
        self.assertFalse(hint.slow.count_nonzero())
        self.assertFalse(s.active.fast.count_nonzero())
        s.reset()
        self.assertIsNone(s.tentative)
        self.assertFalse(s.active.fast.count_nonzero())

        self.teach(0)
        current = tuple(v.clone() for v in s.active.tensors())
        guess = self.attempt(1)
        s.remember_briefly(self.reader(guess.key, 0)(s.active), torch.tensor([33]))
        self.core.verifier.threshold.fill_(1.)
        _, vote = s.correct(guess.ticket, self.answers[guess.key], self.lesson)
        self.assertFalse(vote.accept.item())
        self.assertIsNone(s.tentative)
        self.assertEqual(s.learned, {"lesson-0"})
        torch.testing.assert_close(s.active.tensors(), current, atol=0, rtol=0)

    def test_promote_disjoint_weights_and_recall_without_traces(self):
        s = self.session
        self.teach(0)
        expected = {}
        for kind, allowed in (("memory", {"memory"}), ("skill", {"language", "prediction", "reasoning"})):
            if kind == "skill":
                self.teach(1, 2)
            examined = []

            def examine(state):
                examined.append(state is not None)
                if state is not None:
                    self.assertTrue(torch.equal(state.slow, state.fast))
                    self.assertFalse(any(t.count_nonzero() for t in state.tensors()[2:]))
                    sites = {r for r, w in zip(REGIONS, state.slow, strict=True) if w.count_nonzero()}
                    self.assertEqual(sites, allowed)
                    expected[kind] = state.slow.clone()
                return self.grades(state is not None)

            verdict = s.promote(kind, "route", self.cue, examine)
            self.assertTrue(verdict.approved, verdict.reasons)
            self.assertEqual(verdict.version, 1)
            self.assertEqual(examined, [False, True])
            self.assertTrue(torch.equal(s.library.lookup(kind, "route").weights, expected[kind]))
        self.assertEqual(s.recall(-self.cue), [])
        self.assertFalse(s.active.slow.count_nonzero())
        self.assertEqual(s.recall(self.cue), [("memory", "route", 1), ("skill", "route", 1)])
        self.assertTrue(torch.equal(s.active.fast, expected["memory"] + expected["skill"]))
        self.assertTrue(torch.equal(s.active.slow, s.active.fast))
        self.assertFalse(any(t.count_nonzero() for t in s.active.tensors()[2:]))
        self.assertFalse(s.learned)

    def test_core_real_preview_failure_commit_and_undo(self):
        s = self.session
        self.teach(*range(8))
        initial = {k: v.clone() for k, v in self.core.state_dict().items()}
        original = self.weight.clone()
        inspected = []

        def examine(state, *, regress=0):
            self.assertIsNone(state)
            changed = not torch.equal(original, self.weight)
            inspected.append(changed)
            return self.grades(changed, regress=regress)

        # Six transfer and replication gains tie six retention losses. The
        # extra training-set gain must not tip the balance on a core edit.
        denied, _ = s.integrate(lambda m: examine(m, regress=6), commit=True)
        self.assertFalse(denied.approved)
        self.assertIn("no net gain on promotion checks", denied.reasons)
        self.assertTrue(torch.equal(original, self.weight))
        self.assertEqual(len(s.learned), 8)
        preview, _ = s.integrate(examine)
        self.assertTrue(preview.approved, preview.reasons)
        self.assertTrue(torch.equal(original, self.weight))
        accepted, patch = s.integrate(lambda m: examine(m, regress=1), commit=True)
        self.assertTrue(accepted.approved, accepted.reasons)
        self.assertEqual(inspected, [False, True] * 3)
        self.assertEqual((self.weight != original).sum().item(), patch.size)
        self.assertGreater(patch.size, 0)
        with self.assertRaises(RuntimeError):
            s.snapshot("core")
        patch.undo(self.core)
        torch.testing.assert_close(self.core.state_dict(), initial, rtol=0, atol=0)

    def test_insufficient_experience_and_disjoint_problem_guards(self):
        s = self.session
        self.teach(0)
        denied = s.promote("skill", "route", self.cue, lambda m: self.grades(m is not None))
        self.assertFalse(denied.approved)
        self.assertIsNone(s.library.lookup("skill", "route"))

        for outputs in (
            [{"held": ("transfer", True, .9)}, {"other": ("transfer", True, .9)}],
            [{"held": ("transfer", True, .9)}, {"held": ("retention", True, .9)}],
            [{"lesson-0": ("transfer", True, .9)}] * 2,
        ):
            with self.assertRaises(ValueError):
                s.promote("memory", "route", self.cue, Mock(side_effect=outputs))
            self.assertIsNone(s.library.lookup("memory", "route"))
        row = Outcome("held", "transfer", False, True, .97)
        with self.assertRaises(ValueError):
            decide("skill", s.learned, [row, row])
        with self.assertRaises(ValueError):
            decide("core", s.learned, [Outcome("lesson-0", "retention", True, True, .99)])
