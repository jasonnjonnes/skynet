"""Test grading using sealed synthetic predictions, without invoking a learner."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from safetensors.torch import save
import torch

from serna.grounded_grade import ARMS, STAGES, SINGLE, grade
from serna.grounded_world import course


def fixture(seed):
    """Start wrong and learn all items. Reverse the two participants for an error."""
    exams = [course(seed, i) for i in (0, 1)]
    result = {}
    for stage in STAGES:
        exam = exams[int(stage in ("second", "cold"))]
        for panel in ("words", "commands"):
            batch = getattr(exam, panel)
            for mode, target in (("understand", batch.event), ("say", batch.text)):
                wrong = target.roll(1, 0) if panel == "words" else target.flip(-1)
                rows = [target] if stage in SINGLE else [wrong, target, target]
                result[f"{stage}_{panel}_{mode}"] = torch.stack(rows)
    return result


class GroundedGradeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = dict(seeds=[123, 177], arms=ARMS, budgets=[0, 200, 800])
        self.hashes = {}
        for seed in self.plan["seeds"]:
            data = fixture(seed)
            for arm in ARMS:
                self.write(data, seed, arm)

    def write(self, data, seed=123, arm="natural"):
        path = self.root / f"{seed}-{arm}.safetensors"
        payload = save(data)
        path.write_bytes(payload)
        self.hashes[path.name] = sha256(payload).hexdigest()
        (self.root / "sealed.json").write_text(json.dumps(dict(files=self.hashes)))
        (self.root / "plan.json").write_text(json.dumps(self.plan))

    def test_exact_pairs_count_only_when_both_orders_are_right(self):
        data = fixture(123)
        pred = data["first_commands_understand"]
        pred[2, 1::2] = pred[2, ::2]
        text = data["first_commands_say"]
        text[2, ::2] = text[2, 1::2]
        self.write(data)
        scores = grade(self.root)
        self.assertFalse(scores["perfect_without_examples"])
        first = scores["arms"]["natural"]["first"]
        self.assertEqual(first["actor"]["by_seed"][0], [0., 1., .5])
        self.assertEqual(first["action"]["mean"], [1., 1., 1.])
        self.assertEqual(first["command"]["mean"], [0., 1., .75])
        self.assertEqual(first["pair"]["mean"], [0., 1., .5])
        self.assertEqual(first["say_command"]["by_seed"][0][-1], .5)
        self.assertEqual(first["say_pair"]["by_seed"][0][-1], 0.)
        self.assertAlmostEqual(first["say_token"]["by_seed"][0][-1], 2/3)
        self.assertEqual(first["reversed"]["by_seed"][0][-1], .5)
        diff = scores["paired"]["natural-adam"]["first"]["command"]
        self.assertEqual(diff["by_seed"], [-.5, 0.])
        self.assertEqual((diff["wins"], diff["ties"], diff["losses"]), (0, 1, 1))
        json.dumps(scores, allow_nan=False)

    def test_language_transfer_is_time_weighted_and_uses_same_language_control(self):
        data = fixture(123)
        for mode in ("understand", "say"):
            key = f"cold_words_{mode}"
            data[key][1:].copy_(data[key][0:1])
            data[f"retained_words_{mode}"] = data[f"first_words_{mode}"][:1].clone()
        # A response in the other language counts as wrong without being rejected.
        data["second_words_say"][2, :, 0] -= 100
        self.write(data)
        row = grade(self.root)["arms"]["natural"]
        transfer = row["transfer"]["vocab"]
        self.assertEqual(transfer["auc"]["by_seed"], [.875, 0.])
        self.assertEqual(transfer["final"]["by_seed"], [1., 0.])
        self.assertEqual(transfer["gain"]["mean"], .5)
        self.assertEqual(row["bwt"]["vocab"]["by_seed"], [-1., 0.])
        self.assertEqual(row["restart_delta"]["vocab"]["by_seed"], [0., 0.])
        self.assertEqual(row["second"]["say_vocab"]["by_seed"][0][-1], 0.)

    def test_suspicious_zero_budget_scores_are_identified(self):
        data = fixture(123)
        data["cold_words_understand"][0] = data["cold_words_understand"][1]
        self.write(data)
        self.assertEqual(grade(self.root)["perfect_without_examples"],
                         [dict(seed=123, arm="natural", stage="cold", metric="vocab")])

    def test_unsealed_or_malformed_predictions_are_rejected(self):
        path = self.root / "123-natural.safetensors"
        path.write_bytes(path.read_bytes() + b"bad")
        with self.assertRaisesRegex(ValueError, "seal"):
            grade(self.root)
        for key in ("first_commands_understand", "first_words_understand", "first_words_say",
                    "retained_commands_say"):
            with self.subTest(key=key):
                data = fixture(123)
                data[key][0, 0, -1] = 300
                self.write(data)
                with self.assertRaises(ValueError):
                    grade(self.root)
        data = fixture(123)
        p = data["first_commands_understand"]
        p[1, 0, 0] = p[1, 0, 2]
        self.write(data)
        with self.assertRaisesRegex(ValueError, "distinct"):
            grade(self.root)
