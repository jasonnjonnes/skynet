"""Small controlled trajectories for the paired, locked world exam."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from serna.circuit_panels import unpack
from serna.wide_world_score import score


class WideWorldScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.plan = dict(cycles=2, worlds=1, offset=72, seeds=[7, 19], budgets=[4, 8, 32],
                         arms=["wide", "restricted", "lookup", "local", "nearest"],
                         conditions=["clean", "drift"])
        (self.root/"plan.json").write_text(json.dumps(self.plan), encoding="utf-8")
        truth = torch.arange(12).view(3, 1, 4)
        self.right = truth.flatten(0, 1).short()
        panel = patch("serna.wide_world_score.panels", return_value=SimpleNamespace(truth=unpack(truth)))
        self.panels = panel.start()
        self.addCleanup(panel.stop)

    def predictions(self, cycle):
        d = {}
        for cond in self.plan["conditions"]:
            for seed in self.plan["seeds"]:
                for arm in self.plan["arms"]:
                    for t in (4, 8, 32, "slow"):
                        answer = self.right ^ 1
                        if t == "slow":
                            answer = self.right.clone()
                        if arm == "wide" and (cond, seed) == ("clean", 7):
                            if cycle == 0 and t == 32:
                                answer[:, 0] = self.right[:, 0]
                            elif cycle == 2 and t == 8:
                                answer[0, :3] = self.right[0, :3]
                            elif cycle == 2 and t == 32:
                                answer[1, 1:] = self.right[1, 1:]
                        d[f"{cond}/{seed}/{arm}/{t}"] = answer
        return d

    def write(self, cycle, values=None):
        save_file(values if values is not None else self.predictions(cycle),
                  self.root/f"cycle-{cycle}.safetensors")

    def test_crossings_misses_losses_and_paired_changes(self):
        for i in range(3):
            self.write(i)
        with redirect_stdout(io.StringIO()):
            report = score(self.root)
        self.panels.assert_called_once_with("cpu", worlds=1, offset=72, variable=True)
        self.assertEqual(report, json.loads((self.root/"score.json").read_text()))
        curves = report["cycles"]
        self.assertEqual(len(curves), 3)
        self.assertIsNone(curves[1]["overall"]["local"]["mean_budget_if_reached"])
        row = curves[2]["overall"]["wide"]
        self.assertEqual(row["stages"], {"4": 0., "8": 1/16, "32": 1/16, "slow": 1.})
        self.assertEqual(row["reach_rate"], 2/12)
        self.assertEqual(row["mean_budget_if_reached"], (8+32)/2)
        self.assertEqual(row["primary"], 1/24)
        self.assertEqual(curves[2]["conditions"]["clean"]["wide"]["reach_rate"], 2/6)
        self.assertEqual(curves[2]["seeds"]["19"]["wide"]["primary"], 0)
        self.assertEqual(curves[2]["families"]["switch"]["wide"]["primary"], 1/16)
        self.assertEqual(curves[2]["families"]["relay"]["wide"]["stages"]["32"], 3/16)
        self.assertEqual(curves[2]["families"]["coupled"]["wide"]["primary"], 0)
        compare = report["comparisons"]["overall"]
        for arm in ("restricted", "lookup", "local", "nearest"):
            self.assertEqual(compare[f"wide_minus_{arm}"]["difference"], 1/24)
            self.assertEqual(compare["final_budget"][f"wide_minus_{arm}"]["difference"], 1/16)
        self.assertAlmostEqual(compare["initial_to_final"]["wide"]["difference"], 1/48)
        self.assertAlmostEqual(compare["gain_gap"]["difference"], 1/48)
        for bound in compare["gain_gap"]["interval"]:
            self.assertAlmostEqual(bound, 1/48)  # One world per family.
        self.assertEqual(compare["retention"]["wide"],
                         dict(initially_correct=3, lost=3, lost_fraction=1., recovered=3))
        self.assertIsNone(compare["retention"]["restricted"]["lost_fraction"])
        with self.assertRaises(FileExistsError):
            score(self.root)

    def test_no_truth_before_full_lock_and_invalid_predictions_rejected(self):
        self.write(0)
        self.write(1)
        with self.assertRaises(FileNotFoundError):
            score(self.root)
        data = self.predictions(2)
        key, value = data.popitem()
        self.write(2, data)
        with self.assertRaises(ValueError):
            score(self.root)
        self.panels.assert_not_called()
        for invalid in (value.long(), value[:-1], value+4096):
            self.write(2, {**data, key:invalid})
            with self.assertRaises(ValueError):
                score(self.root)
        self.assertFalse((self.root/"score.json").exists())
