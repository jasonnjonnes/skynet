import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from serna.circuit_panels import pack, panels, unpack
from serna.wide_recency import controls, run
from serna.wide_tables import challenges, score, tables
from serna.wide_world_exam import histories


class WideTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_prefix_only_and_full_budget_persistence(self):
        x = unpack(torch.arange(32)[None])
        y = unpack((torch.arange(32) ^ 8)[None])
        q = unpack(torch.arange(128)[None])
        controls = tables(x, y, q, [16, 32])
        changed = y.clone()
        changed[:, 16:] *= -1
        revised = tables(x, changed, q, [16, 32])
        self.assertEqual(set(controls), {"lookup", "nearest", "local"})
        for name, rows in controls.items():
            self.assertEqual(set(rows), {"16", "32", "slow"})
            self.assertEqual(rows["16"].dtype, torch.int16)
            self.assertEqual(rows["16"].device.type, "cpu")
            self.assertTrue(torch.equal(rows["16"], revised[name]["16"]))
            self.assertTrue(torch.equal(rows["32"], rows["slow"]))
            self.assertNotEqual(rows["32"].data_ptr(), rows["slow"].data_ptr())
        lookup = controls["lookup"]["16"]
        self.assertTrue(torch.equal(lookup[:, :16], pack(y[:, :16])))
        self.assertTrue(torch.equal(lookup[:, 16:], pack(q[:, 16:])))
        for name in ("nearest", "local"):
            self.assertTrue(torch.equal(controls[name]["16"], pack(q) ^ 8))
        with self.assertRaises(ValueError):
            tables(x, y, q, [33])

    def test_recent_table_uses_only_latest_eight_available_examples(self):
        x = unpack(torch.arange(32)[None])
        y = x.clone()
        y[:, 8:16, 3] *= -1
        recent = controls(x, y, x, 16)
        self.assertTrue(torch.equal(recent["recent"], pack(x) ^ 8))
        self.assertTrue(torch.equal(controls(x, y, x, 4)["recent"], pack(x)))
        self.assertTrue(torch.equal(controls(x, y, x, 24)["recent"], pack(x)))
        for name, pred in controls(x[:, :16], y[:, :16], x, 16).items():
            self.assertTrue(torch.equal(pred, recent[name]))

    def test_matching_exam_is_required_for_historical_controls(self):
        panel = panels("cpu", worlds=1, offset=12, variable=True)
        plan = dict(worlds=1, offset=12, noise_seed=42, seeds=[7], budgets=[16])
        x, q = panel.x.flatten(0, 1), panel.q.flatten(0, 1)
        locked = {f"{k}/7/local/16":tables(x, y, q, [16])["local"]["16"]
                  for k, y in histories(panel, 42).items()}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"plan.json").write_text(json.dumps(plan))
            path = root/"cycle-0.safetensors"
            save_file({**locked, "burst/7/local/16":locked["burst/7/local/16"] ^ 1}, path)
            with self.assertRaisesRegex(ValueError, "Table mismatch"):
                run(root, "cpu")
            self.assertFalse((root/"matched-recent.safetensors").exists())
            save_file(locked, path)
            results = run(root, "cpu")
            self.assertIn("recent", results)
            self.assertEqual(results, json.loads((root/"recency.json").read_text()))

    def test_challenges_require_both_answers_and_different_effects(self):
        x = torch.arange(6, dtype=torch.int16).view(1, 1, -1)
        # Pairs 0 and 1 qualify. Pair 2 has the same toggle on both states.
        truth = x ^ torch.tensor([0, 4, 1, 0, 4, 4], dtype=torch.int16)
        predicted = truth.clone()
        predicted[..., 2] ^= 4
        metrics = challenges(predicted, x, truth)
        self.assertEqual(float(metrics["pairs"]), .5)
        self.assertEqual(float(metrics["changed"]), .75)
        self.assertEqual(float(metrics["unchanged"]), 1.)
        self.assertTrue(challenges(x, x, x)["pairs"].isnan().all())
        with self.assertRaises(ValueError):
            challenges(x-1, x, truth)

    def test_endpoint_reports_by_family_seed_average_and_exclusive_save(self):
        x = torch.arange(4, dtype=torch.int16).repeat(3, 1, 1)
        truth = x.clone()
        truth[..., 1] ^= 2
        truth[-1] = x[-1]  # Family three has no eligible pairs.
        panel = SimpleNamespace(q=unpack(x), truth=unpack(truth))
        plan = dict(offset=123, cycles=10, arms=["wide", "local"], seeds=[7, 19],
                    conditions=["clean"], worlds=1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"plan.json").write_text(json.dumps(plan), encoding="utf-8")
            for cycle in (0, 10):
                decisions = {f"clean/{s}/{a}/{n}":
                             (truth if cycle and s == 19 else x).flatten(0, 1).clone()
                             for s in plan["seeds"] for a in plan["arms"] for n in (16, 32)}
                save_file(decisions, root/f"cycle-{cycle}.safetensors")
            with patch("serna.wide_tables.panels", return_value=panel) as generate:
                result = score(root)
                generate.assert_called_once_with("cpu", worlds=1, offset=123, variable=True)
                with self.assertRaises(FileExistsError):
                    score(root)
            self.assertEqual(result, json.loads((root/"challenges.json").read_text()))
            self.assertEqual(result["eligible_pairs"], 2)
            self.assertEqual(result["cycles"]["0"]["clean"]["wide"]["16"]["pairs"]["mean"], 0.)
            pairs = result["cycles"]["10"]["clean"]["local"]["32"]["pairs"]
            self.assertEqual(pairs, dict(mean=.5, switch=.5, relay=.5, coupled=None))
