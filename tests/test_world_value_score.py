import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from serna.circuit_panels import unpack
from serna.world_value_score import concordance, score


class ValueScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = dict(seeds=[7, 19], worlds=1, offset=15000, conditions=["clean", "drift"],
                         arms=["original", "ranked", "pointwise", "random", "uncertainty",
                               "elective", "matched", "local", "lookup", "nearest"])
        (self.root/"plan.json").write_text(json.dumps(self.plan))
        self.panel = SimpleNamespace(q=unpack(torch.arange(128).expand(3, 24, -1)),
                                     truth=unpack(torch.zeros(3, 24, 128, dtype=torch.long)))

    def locked(self, seed):
        # Every ground-truth next state is zero. Each adjacent pair needs
        # different edits. Exactly the first 64 answers are right by default.
        base = torch.ones(72, 128, dtype=torch.int16)
        base[:, :64] = 0
        records = {}
        for condition in self.plan["conditions"]:
            for arm in self.plan["arms"]:
                records[f"{condition}/{arm}"] = base.clone()
            records[f"{condition}/steps"] = torch.arange(72) % 5
            records[f"{condition}/retention_before"] = base.clone()
            records[f"{condition}/retention_after"] = base.clone()
        if seed == 7:
            records["clean/ranked"][:24] = 0
            records["clean/elective"][:] = 0
            records["drift/retention_after"][0, 0] = 1
            records["drift/retention_after"][0, 64] = 0
            records["drift/retention_after"][0, 65] = 2
        records["audit/before"] = base
        predictions = base[:, None].repeat(1, 16, 1)
        predictions[:, 0, :32] = 1
        predictions[:, 1, 64:] = 0
        records["audit/predictions"] = predictions
        scores = (predictions == 0).float().mean(-1) - .5 - .001
        records["audit/ranked"] = scores
        records["audit/pointwise"] = -scores
        records["audit/original"] = torch.zeros_like(scores)
        records["audit/uncertainty"] = torch.ones_like(scores)
        records["other"] = torch.ones(1)
        return records

    def test_concordance_averages_per_row_and_excludes_true_ties(self):
        truth = torch.tensor([[0, 1, 1], [0, 0, 0], [2, 1, 0]])
        values = torch.tensor([[1., 2., 1.], [2., 1., 0.], [0., 1., 2.]])
        result = concordance(values, truth)
        self.assertEqual(float(result[0]), .75)
        self.assertTrue(result[1].isnan())
        self.assertEqual(float(result[2]), 0.)

    def test_incomplete_or_invalid_predictions_never_open_the_answers(self):
        with patch("serna.world_value_score.panels") as generate:
            with self.assertRaises(RuntimeError):
                score(self.root)
            (self.root/"locked.json").write_text("{}")
            save_file(self.locked(7), self.root/"test-7.safetensors")
            with self.assertRaises(FileNotFoundError):
                score(self.root)
            second = self.locked(19)
            second["audit/pointwise"][0, 0] = torch.nan
            save_file(second, self.root/"test-19.safetensors")
            with self.assertRaises(ValueError):
                score(self.root)
            generate.assert_not_called()

    def test_top_choice_pair_calibration_and_preservation(self):
        (self.root/"locked.json").write_text("{}")
        for seed in self.plan["seeds"]:
            save_file(self.locked(seed), self.root/f"test-{seed}.safetensors")
        with patch("serna.world_value_score.panels", return_value=self.panel) as generate:
            result = score(self.root)
            generate.assert_called_once_with("cpu", worlds=1, offset=15000, variable=True)
            with self.assertRaises(FileExistsError):
                score(self.root)
        self.assertEqual(json.loads((self.root/"results.json").read_text()), result)
        clean = result["conditions"]["clean"]
        self.assertEqual(result["eligible_pairs"], 72*64)
        self.assertEqual(clean["arms"]["ranked"]["pairs"]["switch"], .75)
        self.assertAlmostEqual(clean["ranked_minus"]["pointwise"]["difference"], 1/12)
        self.assertEqual(clean["ranked_minus"]["original"]["per_seed"], [1/6, 0])
        self.assertEqual(clean["elective_minus_matched"]["difference"], .25)
        self.assertTrue(clean["retention"]["identical"])
        self.assertEqual(clean["arms"]["ranked"]["active_change"]["gained"],24*64)
        self.assertEqual(clean["arms"]["ranked"]["active_change"]["lost"],0)
        old = result["conditions"]["drift"]["retention"]
        self.assertFalse(old["identical"])
        self.assertEqual((old["lost"], old["gained"], old["changed_predictions"]), (1, 1, 3))
        self.assertEqual(old["after_minus_before"]["difference"], 0.)
        audit = result["audit"]
        self.assertEqual(audit["oracle_gain"]["mean"], .5)
        self.assertEqual(audit["random_gain"]["mean"], (.5-.25)/16)
        top = audit["methods"]
        self.assertEqual(top["ranked"]["concordance"]["mean"], 1.)
        self.assertEqual(top["pointwise"]["concordance"]["mean"], 0.)
        self.assertEqual(top["original"]["concordance"]["mean"], .5)
        self.assertEqual(top["original"]["gain"]["mean"], -.25)
        self.assertNotIn("mae", top["original"]["calibration"])
        self.assertAlmostEqual(top["ranked"]["calibration"]["rmse"], 0., places=6)
        self.assertEqual(audit["ranked_minus"]["original"]["difference"], .75)


if __name__ == "__main__":
    unittest.main()
