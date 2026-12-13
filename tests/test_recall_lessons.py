"""Blind partitions, ambiguous reminders and balanced study/probe checks."""
from itertools import combinations, product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serna.circuit_panels import pack
from serna.lesson_baseline import correlation
from serna.recall_lessons import lessons, _anchors


class RecallLessonsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.runs = [lessons(seed) for seed in (17, 683, 4097)]

    def test_reproducible_without_global_rng_or_later_lanes(self):
        rng = torch.get_rng_state()
        first = lessons(17, lanes=1)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for a, b in zip(first, self.runs[0], strict=True):
            for key, value in vars(a).items():
                self.assertTrue(torch.equal(value, getattr(b, key)[:1]))
        self.assertFalse(torch.equal(self.runs[0][0].x, self.runs[1][0].x))

    def test_shared_reminder_and_one_discriminating_feature(self):
        for run in self.runs:
            self.assertEqual(len(run), 6)
            for a, b in zip(run[:3], run[3:], strict=True):
                self.assertEqual(a.hidden.shape, (6, 12))
                self.assertEqual(a.hidden.dtype, torch.bool)
                self.assertEqual(a.diagnostic.shape, (6,))
                self.assertEqual(a.diagnostic.dtype, torch.long)
                self.assertTrue((a.hidden.sum(1) == 3).all())
                self.assertTrue(torch.equal(a.hidden, b.hidden))
                self.assertTrue(torch.equal(a.diagnostic, b.diagnostic))
                self.assertTrue(torch.equal(a.active[:, 0], b.active[:, 0]))
                changed = a.x[:, 0] != b.x[:, 0]
                expected = torch.zeros_like(changed).scatter_(1, a.diagnostic[:, None], True)
                self.assertTrue(torch.equal(changed, expected))
                self.assertFalse((changed & ~a.hidden).any())

    def test_private_questions_do_not_depend_on_reminders(self):
        alternative = torch.Generator().manual_seed(765409)
        with patch("serna.recall_lessons._anchors", lambda pool, rng: _anchors(pool, alternative)):
            other = lessons(17)
        for a, b in zip(self.runs[0], other, strict=True):
            self.assertFalse(torch.equal(a.x[:, 0], b.x[:, 0]))
            for name in ("active", "truth", "q"):
                self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)))

    def test_unique_study_and_global_probe_partition(self):
        public, private = torch.randperm(4096, generator=torch.Generator().manual_seed(325979)).chunk(2)
        for run in self.runs:
            study = pack(torch.cat([lesson.x for lesson in run], 1))
            probes = pack(torch.cat([lesson.q for lesson in run], 1))
            self.assertTrue(torch.isin(study, public).all())
            self.assertTrue(torch.isin(probes, private).all())
            self.assertTrue((torch.cat([study, probes], 1).sort(1).values.diff() > 0).all())

    def test_each_block_balanced_and_one_rule_fits_study_and_exam(self):
        # Recover laws independently from their truth tables, with no access
        # to the simulator's random wiring or internal family assignments.
        pairs = torch.tensor(list(combinations(range(12), 2)))
        triples = torch.tensor(list(combinations(range(12), 3)))
        signs = torch.tensor(list(product((-1., 1.), repeat=3)))
        for run in self.runs:
            families = []
            for lesson in run:
                self.assertEqual(lesson.x.shape, (6, 16, 12))
                self.assertEqual(lesson.q.shape, (6, 32, 12))
                self.assertEqual(lesson.active.shape, (6, 3))
                states = torch.cat([lesson.x, lesson.q], 1)
                changes = torch.cat([-lesson.x * lesson.y, lesson.truth], 1)
                self.assertTrue(((states.abs() == 1) & (changes.abs() == 1)).all())
                focal = changes[torch.arange(6), :, lesson.active[:, 0]]
                self.assertFalse(focal.reshape(6, 6, 8).sum(2).any())
                linear = (states == focal[..., None]).all(1) | (states == -focal[..., None]).all(1)
                mult = states[:, :, pairs].prod(-1)
                product_fit = (mult == focal[..., None]).all(1) | (mult == -focal[..., None]).all(1)
                votes = (states[:, :, triples] @ signs.T).sign()
                majority = (votes == focal[..., None, None]).all(1)
                fit = torch.stack([linear.any(1), product_fit.any(1), majority.any((1, 2))])
                self.assertTrue((fit.sum(0) == 1).all())
                families.append(fit)
            covered = torch.stack(families)
            self.assertTrue((covered[:3].sum(0) == 1).all())
            self.assertTrue((covered[3:].sum(0) == 1).all())
            self.assertFalse((covered[:3] & covered[3:]).any())

    def test_random_support_preserves_anchors_rules_and_exam(self):
        run = lessons(17, unstructured=True)
        public = torch.randperm(4096, generator=torch.Generator().manual_seed(325979))[:2048]
        study = pack(torch.cat([w.x for w in run], 1))
        self.assertTrue(torch.isin(study, public).all())
        self.assertTrue((study.sort(1).values.diff() > 0).all())
        for w, reference, repeat in zip(run, self.runs[0], lessons(17, unstructured=True), strict=True):
            torch.testing.assert_close(vars(w), vars(repeat))
            for key in ("q", "truth", "active", "diagnostic", "hidden"):
                self.assertTrue(torch.equal(getattr(w, key), getattr(reference, key)))
            for key in ("x", "y"):
                self.assertTrue(torch.equal(getattr(w, key)[:, 0], getattr(reference, key)[:, 0]))
            self.assertFalse(torch.equal(w.x[:, 1:], reference.x[:, 1:]))
            # Random sampling is not forced to equal positive/negative counts.
            focal = (-w.x * w.y)[torch.arange(6), :, w.active[:, 0]]
            self.assertTrue(focal.sum(1).any())

    def test_correlation_needs_only_public_inputs_and_observed_prefix(self):
        for random in (False, True):
            w = lessons(17, unstructured=random)[0]
            public = SimpleNamespace(x=w.x, y=w.y, q=w.q)
            pred = correlation(public)
            self.assertEqual(pred.shape, (6, 6, 32, 12))
            self.assertEqual(pred.device.type, "cpu")
            self.assertFalse(pred[:, 0].any())
            self.assertTrue((pred[:, 1:].abs() == 1).all())
            changed = w.y.clone()
            changed[:, 8:] *= -1
            alternate = correlation(SimpleNamespace(x=w.x, y=changed, q=w.q))
            self.assertTrue(torch.equal(pred[:, :5], alternate[:, :5]))
            for col in (0, 19, 31):
                alone = correlation(SimpleNamespace(x=w.x, y=w.y, q=w.q[:, col:col+1]))
                self.assertTrue(torch.equal(pred[:, :, col], alone[:, :, 0]))

    def test_correlation_selects_signed_pair_and_sensor(self):
        x = torch.tensor(list(product((-1., 1.), repeat=4)))
        x = torch.cat((x, torch.ones(16, 8)), 1)[None]
        changes = torch.ones_like(x)
        changes[:, :, 3] = -x[:, :, 1] * x[:, :, 2]
        changes[:, :, 11] = x[:, :, 0]
        probe = -x
        pred = correlation(SimpleNamespace(x=x, y=-x * changes, q=probe))
        torch.testing.assert_close(pred[:, -1, :, 3], -probe[:, :, 1] * probe[:, :, 2])
        torch.testing.assert_close(pred[:, -1, :, 11], probe[:, :, 0])
