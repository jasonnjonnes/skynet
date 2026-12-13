import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.torch import save_file
import torch

from serna.circuit_panels import unpack
from serna.world_recovery import answers, dip, run, windows, wrong_bits


class WorldRecoveryTests(unittest.TestCase):
    def test_deepest_dip_differs_from_peak_drawdown(self):
        counts = [50, 49, 75, 46, 44, 50, 56]
        loss = dip(counts, 100)
        self.assertEqual(loss["depth_pp"], 6)
        self.assertEqual(loss["first_below"], 3)
        self.assertEqual(loss["trough"], 4)
        self.assertEqual(loss["first_return"], 5)
        self.assertEqual(loss["cycles_below"], 2)
        peak = dip(counts, 100, running_peak=True)
        self.assertEqual(peak["depth_pp"], 31)
        self.assertIsNone(peak["first_return"])
        self.assertEqual(peak["cycles_below"], 4)
        self.assertIsNone(dip([3, 3, 4], 10))
        with self.assertRaises(ValueError):
            dip([30, 40], 10)

    def test_answers_relapse_and_open_losses(self):
        hits = np.array([[1, 1, 1, 0, 1], [0, 0, 0, 1, 1], [1, 0, 0, 1, 1],
                         [1, 1, 0, 1, 1], [1, 0, 0, 0, 1]], dtype=bool)
        a = answers(hits)
        self.assertEqual(a["initial"], 4)
        self.assertEqual(a["ever_lost"], 3)
        self.assertEqual(a["cycles_to_first_return"], {"1":1, "2":1})
        self.assertEqual(a["never_returned"], 1)
        self.assertEqual(a["correct_last_three_after_loss"], 1)
        self.assertEqual(a["returned_then_lost_at_end"], 1)
        self.assertEqual(a["per_cycle"][-1]["original_lost"], 2)

    def test_equal_followup_for_early_and_late_lapses(self):
        hits = np.ones((11, 3), dtype=bool)
        hits[1:3, 0] = False
        hits[7:, 1] = False
        hits[9:, 2] = False
        sample = windows(hits)
        self.assertEqual(sample["early"]["loss_cycles"], [1, 3])
        self.assertEqual(sample["late"]["loss_cycles"], [6, 8])
        self.assertEqual(sample["early"]["losses"], 1)
        self.assertEqual(sample["early"]["return_rate"], 1)
        self.assertEqual(sample["early"]["both_rate"], 0)
        self.assertEqual(sample["late"]["losses"], 1)
        self.assertEqual(sample["late"]["return_rate"], 0)

    def test_worst_bit_errors_exclude_initially_wrong_items(self):
        distance = np.array([[0, 0, 0, 2], [0, 2, 1, 3], [0, 0, 4, 0]])
        results = wrong_bits(distance == 0, distance.max(0))
        self.assertEqual(results["ever_lost"], {"2":1, "4":1})
        self.assertEqual(results["correct_at_end_after_loss"], {"2":1})
        self.assertEqual(results["lost_at_end"], {"4":1})

    def test_locked_history_preserves_arm_and_family(self):
        plan = dict(worlds=1, cycles=2, arms=["wide","restricted"], offset=12,
                    conditions=["clean"], seeds=[7], budgets=[32])
        gold = torch.arange(12).view(3, 1, 4)
        values = gold.short().flatten(0,1)
        bad = values.clone()
        bad[1] ^= 1
        with TemporaryDirectory() as folder:
            root = Path(folder)/"exam"
            root.mkdir()
            output = Path(folder)/"report"
            (root/"plan.json").write_text(json.dumps(plan))
            (root/"locked.json").write_text("{}")
            for i in range(3):
                rows = {f"clean/7/{arm}/{stage}":values.clone()
                        for arm in plan["arms"] for stage in (32, "slow")}
                if i:
                    rows["clean/7/wide/32"] = bad
                    save_file({"clean/7/retained":bad if i == 1 else values},
                              root/f"audit-{i}.safetensors")
                save_file(rows, root/f"cycle-{i}.safetensors")
            with patch("serna.world_recovery.panels", return_value=SimpleNamespace(truth=unpack(gold))):
                report = run(root, output)
                with self.assertRaises(FileExistsError):
                    run(root, output)
            self.assertEqual(report, json.loads((output/"recovery.json").read_text()))
            errors = json.loads((output/"bit-depth.json").read_text())
            self.assertEqual(errors["stored"]["correct_at_end_after_loss"], {"1":4})
            loss = report["stored"]["family"]["relay"]["per_task_from_baseline"]
            self.assertEqual(loss["returned"], 1)
            self.assertEqual(loss["worst"]["world"], 13)
            self.assertIsNone(report["restricted"]["overall"]["panel_dip"])
            self.assertEqual(report["wide"]["overall"]["answers"]["never_returned"], 4)
