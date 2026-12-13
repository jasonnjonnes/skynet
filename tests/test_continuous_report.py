"""Sealed, one-arm reporting across the full sequence of six matched seeds."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import save_file

from serna.continuous_report import ARMS, BUDGETS, SEEDS, curriculum, summarize
from serna.continuous_unlocked import _completed


class ContinuousReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def fixture(self,arms=("unlocked",)):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name)
        plan = dict(parent="base",arms=arms,seeds=SEEDS,lanes=3,width=16,
                    budgets=BUDGETS,isolated=False)
        (folder/"plan.json").write_text(json.dumps(plan))
        (folder/"sealed.json").write_text(json.dumps(dict(parent="base")))
        for index in range(len(SEEDS)):
            for arm in arms:
                data = curriculum(index,different=arm=="different",lanes=plan["lanes"])
                scores = torch.stack([w.truth for w in data])[:,:,None].repeat(1,1,len(BUDGETS),1,1)
                # Collapse two lanes in the final two blocks, only on the
                # last reading. One always toggles, one always predicts zero.
                for j in range(12,18):
                    for lane in (0,1):
                        scores[j,lane,-1,:,data[j].active[lane,0]] = lane
                path = folder/f"{index}-{arm}-scores.safetensors"
                save_file(dict(scores=scores),path)
                info = dict(index=index,arm=arm,width=16,isolated=False,initial="start",
                            final="start" if arm=="fixed" else "changed",
                            checksum=sha256(path.read_bytes()).hexdigest(),
                            history=[dict(events=5*j,readings=16*j,adam_step=j) for j in range(1,19)])
                (folder/f"{index}-{arm}.json").write_text(json.dumps(info))
        return folder

    def test_unlocked_trend_and_collapsed_decisions(self):
        report = summarize(self.fixture())
        self.assertEqual(report["contrasts"],{})
        self.assertEqual(list(report["mean"]),["unlocked"])
        self.assertEqual(len(report["by_run"]["unlocked"]),len(SEEDS))
        for stage,row in report["mean"]["unlocked"].items():
            self.assertEqual(row["first"]["constant_count"],0)
            self.assertEqual(row["last"]["constant_count"],24)
            self.assertEqual(row["last"]["always_toggle"],12)
            self.assertEqual(row["last"]["always_stay"],12)
            self.assertEqual(row["last"]["task_count"],36)
            self.assertEqual(row["last"]["constant_rate"],2/3)
            self.assertAlmostEqual(row["last"]["final"],2/3)
            self.assertEqual(row["all"]["early"],1.)
            change = report["progression"]["unlocked"][stage]
            self.assertEqual(change["constant_rate"]["by_seed"],[2/3]*len(SEEDS))
            self.assertAlmostEqual(change["final"]["mean"],-1/3)
        json.dumps(report,allow_nan=False)

    def test_restart_only_between_verified_replicas(self):
        folder = self.fixture()
        plan = json.loads((folder/"plan.json").read_text())
        with self.assertRaises(ValueError):
            _completed(folder,plan)
        (folder/"sealed.json").unlink()
        for i in range(2,len(SEEDS)):
            (folder/f"{i}-unlocked.json").unlink()
            (folder/f"{i}-unlocked-scores.safetensors").unlink()
        self.assertEqual(_completed(folder,plan),2)
        with self.assertRaises(ValueError):
            _completed(folder,dict(plan,parent="wrong"))
        with (folder/"1-unlocked-scores.safetensors").open("ab") as f:
            f.write(b"wrong")
        with self.assertRaisesRegex(RuntimeError,"Changed predictions"):
            _completed(folder,plan)

    def test_original_comparisons_still_graded(self):
        report = summarize(self.fixture(ARMS))
        self.assertEqual(list(report["mean"]),list(ARMS))
        comparison = report["contrasts"]["analog"]["different"]["final"]
        self.assertAlmostEqual(comparison["late_minus_early"]["mean"],-1/3)
        self.assertEqual(comparison["change_vs_control"]["mean"],0.)

    def test_reject_partial_comparison_and_changed_predictions(self):
        folder = self.fixture()
        path = folder/"0-unlocked-scores.safetensors"
        with path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(RuntimeError,"Changed predictions"):
            summarize(folder)
        plan = folder/"plan.json"
        plan.write_text(json.dumps(dict(json.loads(plan.read_text()),arms=["related"])))
        with self.assertRaisesRegex(ValueError,"Different benchmark design"):
            summarize(folder)
