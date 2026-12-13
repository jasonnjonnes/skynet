"""Tiny packed-state fixtures. No model or actual circuit trial needed."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from serna.circuit_experience_score import CONDITIONS, FOLLOWUP, SEEDS, STAGES, comparisons, report, score
from serna.circuit_panels import unpack


class ExperienceScoreTests(unittest.TestCase):
    def setUp(self):
        self.truth = torch.arange(24).reshape(3, 2, 4)
        self.right = self.truth.flatten(0, 1).short()
        self.wrong = self.right ^ 1

    def predictions(self, *arms):
        return {f"{c}/{seed}/{a}/{s}": self.wrong.clone()
                for c in CONDITIONS for seed in SEEDS for a in arms for s in STAGES}

    def test_matched_transitions_can_cancel_at_constant_accuracy(self):
        decisions = self.predictions("new_writer")
        for key, guess in decisions.items():
            stage = key.split("/")[-1]
            mask = {"4": [0, 1], "8": [], "12": [1], "16": [1, 2], "slow": [2, 3]}[stage]
            guess[:, mask] = self.right[:, mask]
        result = report(decisions, self.truth)
        self.assertEqual(result["overall"]["paired"], {})
        arm = result["overall"]["accuracy"]["new_writer"]
        self.assertEqual(arm["stages"], {"4": .5, "8": 0., "12": .25, "16": .5, "slow": .5})
        self.assertEqual(arm["initially_missed"], 12*4*3)
        self.assertEqual(arm["recovered"], 6*4*3)
        self.assertEqual(arm["spoiled"], 6*4*3)
        self.assertEqual(arm["recovery_rate"], .5)
        self.assertEqual(arm["spoiled_rate"], .5)
        self.assertEqual(arm["slow_retention"], .5)

    def test_bootstrap_pairs_worlds_after_condition_and_seed_means(self):
        decisions = self.predictions("provisional", "accumulate", "sleep")
        decisions["clean/7/sleep/16"][:2] = self.right[:2]
        decisions["clean/7/provisional/slow"] = self.right
        result = report(decisions, self.truth)
        json.dumps(result, allow_nan=False)
        clean = result["conditions"]["clean"]
        self.assertAlmostEqual(clean["accuracy"]["sleep"]["by_seed"]["7"], 1/3)
        self.assertAlmostEqual(clean["accuracy"]["sleep"]["by_family"]["switch"], 1/3)
        self.assertIsNone(clean["accuracy"]["accumulate"]["slow_retention"])
        diff = result["overall"]["paired"]["sleep_minus_accumulate"]["16"]
        self.assertAlmostEqual(diff["difference"], 1/36)
        for bound in diff["interval"]:
            self.assertAlmostEqual(bound, 1/36)  # One world per family.
        self.assertAlmostEqual(clean["paired"]["sleep_minus_provisional"]["slow"]["difference"], -1/3)

    def test_incomplete_or_malformed_decisions_are_rejected(self):
        decisions = self.predictions("accumulate")
        key = next(iter(decisions))
        decisions.pop(key)
        with self.assertRaises(ValueError):
            report(decisions, self.truth)
        for bad in (self.right.long(), self.right[:-1], self.right+4096, self.right-1):
            with self.assertRaises(ValueError):
                report({**decisions, key: bad}, self.truth)
        with self.assertRaises(ValueError):
            report(self.predictions("delayed"), self.truth, pairs=FOLLOWUP)

    def test_follow_up_is_separate_and_uses_the_requested_signs(self):
        decisions = self.predictions("delayed", "shuffled", "teacher", "random_teacher",
                                     "delayed_teacher", "immediate", "provisional")
        decisions["clean/7/delayed/16"] = self.right.clone()
        decisions["burst/19/random_teacher/slow"] = self.right.clone()
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            save_file(decisions, root/"worlds-6.safetensors")
            with patch("serna.circuit_experience_score.panels",
                       return_value=SimpleNamespace(truth=unpack(self.truth))):
                comparisons(root, 6)
                with self.assertRaises(FileExistsError):
                    comparisons(root, 6)
            self.assertFalse((root/"scores-6.json").exists())
            result = json.loads((root/"comparisons-6.json").read_text())
            overall = result["overall"]["paired"]
            self.assertEqual(len(overall), 5)
            self.assertAlmostEqual(overall["delayed_minus_shuffled"]["16"]["difference"], 1/12)
            self.assertAlmostEqual(overall["delayed_teacher_minus_delayed"]["16"]["difference"], -1/12)
            burst = result["conditions"]["burst"]["paired"]
            self.assertAlmostEqual(burst["teacher_minus_random_teacher"]["slow"]["difference"], -1/3)

    def test_score_recreates_matching_panel_and_writes_exclusively(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            save_file(self.predictions("accumulate"), root/"worlds-6.safetensors")
            with patch("serna.circuit_experience_score.panels",
                       return_value=SimpleNamespace(truth=unpack(self.truth))) as panels:
                result = score(root, 6)
                panels.assert_called_once_with("cpu", offset=6, variable=True)
                saved = json.loads((root/"scores-6.json").read_text())
                self.assertEqual(saved["overall"], result["overall"])
                with self.assertRaises(FileExistsError):
                    score(root, 6)
