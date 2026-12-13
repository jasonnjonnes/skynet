import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from serna.circuit_panels import unpack
from serna.circuit_score import bootstrap
from serna.continual_score import _summarize, score


class ContinualScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = dict(seeds=[7,19], worlds=1, offset=54000, arms=["loop","matched"],
                         conditions=["clean","noisy","drift"], cycles=2, budgets=[4,5,6,7,8])
        (self.root/"plan.json").write_text(json.dumps(self.plan))
        self.panel = SimpleNamespace(q=unpack(torch.arange(128).expand(3, 24, -1)),
                                     truth=unpack(torch.zeros(3, 24, 128, dtype=torch.long)))

    def _records(self, seed, arm, cycle):
        base = torch.ones(72, 128, dtype=torch.int16)
        base[:, :64] = 0
        row = {"clean/retained":base.clone()}
        conditions = ["clean"]
        if cycle != 1:
            conditions += ["drift", "noisy", "passive"]
            row["passive/16"] = torch.zeros_like(base)
            for name in ("local","lookup","nearest"):
                row["clean/"+name] = base.clone()
        for c in conditions:
            for n in self.plan["budgets"]:
                row[f"{c}/{n}"] = base.clone()
            if c != "passive":
                row[f"{c}/steps"] = torch.full((72,), 4, dtype=torch.long)
        if arm == "loop" and seed == 7 and cycle == 2:
            # A gain at just the last observation, in one family of one seed.
            row["clean/8"][48:] = 0
            row["clean/steps"][48:] = 3
            row["clean/retained"][0, 0] = 1
            row["clean/retained"][0, 64] = 0
            row["clean/retained"][0, 65] = 2
            row["drift/6"][:] = 1
        return row

    def test_pair_before_resampling_whole_worlds_and_missing_rates(self):
        rows = torch.arange(36).view(2,18).double() / 64
        missing = rows.clone()
        missing[:, 2::3] = torch.nan
        out = _summarize(dict(auc=rows, pairs8=missing), paired=True)
        expected = bootstrap(rows.mean(0))
        self.assertEqual(out["auc"]["interval"], expected["interval"])
        self.assertEqual(out["auc"]["difference"], expected["difference"])
        self.assertEqual(out["auc"]["per_seed"], rows.mean(1).tolist())
        self.assertIsNone(out["pairs8"]["families"]["coupled"]["difference"])
        json.dumps(out, allow_nan=False)

    def test_unfinished_or_invalid_files_prevent_grading(self):
        with patch("serna.continual_score.panels") as generate:
            with self.assertRaises(RuntimeError):
                score(self.root)
            (self.root/"locked.json").write_text("{}")
            with self.assertRaises(FileNotFoundError):
                score(self.root)
            row = self._records(7, "initial", 0)
            row["noisy/steps"][0] = 5
            save_file(row, self.root/"responses-7-initial-0.safetensors")
            with self.assertRaises(ValueError):
                score(self.root)
            generate.assert_not_called()

    def test_learning_curve_retention_baselines_and_contrasts(self):
        for cycle in range(3):
            for seed in self.plan["seeds"]:
                for arm in self.plan["arms"] if cycle else ["initial"]:
                    save_file(self._records(seed, arm, cycle),
                              self.root/f"responses-{seed}-{arm}-{cycle}.safetensors")
        (self.root/"locked.json").write_text("{}")
        with patch("serna.continual_score.panels", return_value=self.panel) as generate:
            result = score(self.root)
            generate.assert_called_once_with("cpu", worlds=1, offset=54000, variable=True)
            with self.assertRaises(FileExistsError):
                score(self.root)
        self.assertEqual(result, json.loads((self.root/"results.json").read_text()))
        self.assertEqual(result["eligible_pairs"], 72*64)
        initial, middle, final = result["cycles"]
        self.assertEqual(initial["loop"], initial["matched"])
        self.assertNotIn("passive", middle["loop"])
        self.assertEqual(final["loop"]["passive"]["auc"]["mean"], .5)
        self.assertEqual(final["loop"]["passive"]["stages"]["16"]["mean"], 1.)
        clean = final["loop"]["clean"]
        self.assertAlmostEqual(clean["auc"]["mean"], .5+1/60)
        self.assertEqual(clean["step_counts"], [0, 0, 0, 24, 120])
        self.assertEqual(clean["elective"]["mean"], .5)
        self.assertEqual(clean["pairs8"]["families"]["coupled"]["mean"], .75)
        self.assertAlmostEqual(final["loop"]["active_minus"]["local"]["pairs"]["difference"], 1/12)
        growth = final["loop_minus_matched"]["clean"]["growth"]
        self.assertAlmostEqual(growth["difference"], 1/12)
        self.assertEqual(growth["per_seed"], [1/6, 0.])
        self.assertAlmostEqual(result["initial_to_final"]["loop"]["drift"]["auc"]["difference"], -.05)
        trend = result["trends"]["loop_minus_matched"]
        self.assertAlmostEqual(trend["late_minus_early"]["auc"]["difference"], 1/60)
        self.assertAlmostEqual(trend["slope_per_cycle"]["auc"]["difference"], 1/120)
        r = final["loop"]["retention"]
        self.assertEqual((r["changed_predictions"], r["lost"], r["gained"]), (3, 1, 1))
        self.assertEqual(r["change"]["difference"], 0.)


if __name__ == "__main__":
    unittest.main()
