"""Evidence access and matched policy tests for the larger worlds."""
import unittest

import torch

from serna.circuit_experience import FieldTeacher, ResponseMonitor, journey
from serna.circuit_experience_trial import observations, trial
from serna.circuit_confidence import ConfidenceHead, practice_batch
from serna.circuit_panels import panels
from serna.subconscious import Subconscious, features, effect
from serna.verification import EditVerifier
from serna.verification_cases import propose


class CircuitExperienceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1031)
            cls.writer = Subconscious().eval().requires_grad_(False)
            cls.judge = EditVerifier().eval().requires_grad_(False)
            cls.judge.ready.fill_(True)
            cls.judge.threshold.fill_(1)
        cls.panel = panels("cpu", worlds=1, offset=9000, variable=True)
        cls.x = cls.panel.x.flatten(0, 1)[:4, :16]
        cls.y = cls.panel.y.flatten(0, 1)[:4, :16]

    def test_delayed_and_immediate_have_distinct_live_effects(self):
        def run(mode):
            return journey(self.writer, self.judge, self.x, self.y, mode)[0]
        immediate, accumulate, provisional = map(run, ("immediate", "accumulate", "provisional"))
        prior = self.writer.empty(4, 12, 79)
        for i in range(0, 16, 4):
            span = slice(i, i+4)
            prior, _, _ = propose(self.writer, prior, features(self.x[:, span]),
                                  effect(self.x[:, span], self.y[:, span]))
            self.assertTrue(torch.equal(accumulate[str(i+4)], prior.fast))
        self.assertTrue(torch.equal(accumulate["slow"], prior.slow))
        for stage in immediate:
            self.assertFalse(immediate[stage].count_nonzero())
            self.assertTrue(provisional[stage].count_nonzero())
            self.assertFalse(torch.equal(provisional[stage], accumulate[stage]))

    def test_only_requested_repeat_measurements_reach_the_writer(self):
        # Hide contradictory reports everywhere *except* at the selected index.
        verified = -self.y.clone()
        verified[:, 2::4] = self.y[:, 2::4]
        before = self.y.clone()
        teacher = FieldTeacher(verified)
        plain, _ = journey(self.writer, self.judge, self.x, self.y, "provisional")
        checked, audit = journey(self.writer, self.judge, self.x, self.y, "provisional",
                                 teacher=teacher, random_choices=torch.full((4, 4), 2))
        self.assertEqual(audit["queries"], 16)
        self.assertEqual(audit["corrected_bits"], 0)
        torch.testing.assert_close(checked, plain, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            teacher.check(0, torch.zeros(4, dtype=torch.long))
        corrected, audit = journey(self.writer, self.judge, self.x, self.y, "provisional",
                                   teacher=FieldTeacher(-self.y))
        self.assertFalse(torch.equal(corrected["16"], plain["16"]))
        self.assertEqual(audit["corrected_bits"], 4*4*12)
        self.assertTrue(torch.equal(before, self.y))

    def test_initial_forecast_cannot_see_outcomes_and_histories_are_local(self):
        monitor = ResponseMonitor()
        state = self.writer.empty(4, 12, 79)
        cues = features(self.x[:, :4])
        sealed = monitor.predict(state, cues)
        self.assertTrue((sealed[2] == .5).all())
        outcome = torch.ones(4, 4, 12)
        outcome[0].neg_()
        rate = monitor.rate(state, cues, outcome, sealed=sealed)
        self.assertTrue((rate >= 0).all() and (rate <= 1).all())
        self.assertLess(float(rate[0, 0, 0]), float(rate[1, 0, 0]))
        later = monitor.predict(state, cues)[2]
        self.assertGreater(float(later[0].min()), .5)
        self.assertLess(float(later[1:].max()), .5)
        self.assertTrue((sealed[2] == .5).all())

    def test_hidden_rule_changes_never_supply_future_evidence(self):
        obs = observations(self.panel, 29789)
        self.assertTrue(torch.equal(obs["drift"], self.panel.drift.flatten(0, 1)))
        self.assertTrue(torch.equal(obs["burst"][:, :8], obs["clean"][:, :8]))
        self.assertTrue(torch.equal(obs["burst"][:, 12:], obs["clean"][:, 12:]))
        direct, _ = journey(self.writer, self.judge, self.x, obs["drift"][:4], "provisional")
        repeated, _ = journey(self.writer, self.judge, self.x, obs["drift"][:4], "provisional",
                              teacher=FieldTeacher(obs["drift"][:4]))
        torch.testing.assert_close(direct, repeated, rtol=0, atol=0)

    def test_confidence_features_and_grading_boundary(self):
        samples, outcomes = practice_batch(self.writer, 8297, 3, 7, "cpu")
        self.assertEqual(samples.shape, (32*16*7, 9))
        self.assertEqual(outcomes.shape, (32*16*7,))
        self.assertTrue(samples.isfinite().all())
        head = ConfidenceHead()
        for p in head.parameters():
            p.detach().zero_()
        q = self.panel.q.flatten(0, 1)[:4]
        def measured(gold):
            return trial(self.writer, self.judge, self.x, self.y, q, "provisional",
                         calibrator=head, grade_support=gold)
        a, first = measured(self.y)
        b, other = measured(-self.y)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(first["verified_brier_raw_monitor"][1], .25)
        self.assertNotEqual(first["verified_brier_raw_monitor"][0], other["verified_brier_raw_monitor"][0])
