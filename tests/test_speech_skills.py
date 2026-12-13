import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from serna.continual_language import SOURCES, benchmark
from serna.custom import CustomSerena, REGIONS, SerenaConfig
from serna.neural_verifier import NeuralVerifier
from serna.speech_skills import SpeechSkills, _neighborhood, _skill_cue, _wrong


class Letters:
    def token_to_id(self, key):
        return 1

    def get_vocab_size(self):
        return 128

    def encode(self, text, **kwargs):
        return type("Tokens", (), {"ids": list(text.encode("ascii"))})


class SpeechSkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(3411)
            self.model = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
            self.model.verifier.ready.fill_(True)
            self.model.enable_batched()
            self.guard = NeuralVerifier(self.model.verifier, width=32)
        self.system = self.model.verified_learner(128)
        self.bank = SpeechSkills(self.system, "endpoint-A")
        self.matrix = torch.ones_like(self.system.empty(1).slow)
        self.cases = torch.tensor([[1, token, *[8]*6, 77] for token in range(10,19)]).split(3)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root/"library.safetensors"

    @staticmethod
    def scores(prompts, weights, batch, *, damage=False):
        # Synthetic grader for the promotion policy. It receives only prefixes.
        predictions = []
        for x,w in zip(prompts, weights, strict=True):
            memory = w[REGIONS.index("memory")].count_nonzero()
            skill = w[REGIONS.index("prediction")].count_nonzero()
            n = int(x[1])
            right = (n == 12 and memory) or (13 <= n <= 15 and skill)
            if n >= 16:
                right = not (damage and (memory or skill))
            predictions.append((77 if right else 65, .9))
        return predictions

    def test_promotion_reload_masks_and_blank_history(self):
        with patch.object(self.bank, "_scores", self.scores):
            report = self.bank.promote(self.matrix, *self.cases)
        self.assertEqual(set(report), {"skill", "memory"})
        self.assertTrue(all(r["approved"] for r in report.values()))
        self.assertEqual(report["skill"]["checks"]["transfer"]["after"], 3)
        self.bank.save(self.file)
        with self.assertRaises(ValueError):
            SpeechSkills(self.system, "endpoint-B", source=self.file)
        fresh = SpeechSkills(self.system, "endpoint-A", source=self.file)
        probe = torch.tensor([1, 65, *[8]*6])
        state, matched = fresh.recall(probe)
        self.assertEqual(set(matched), {"skill", "memory"})
        torch.testing.assert_close(state.slow, state.fast)
        for region,w in zip(REGIONS, state.fast, strict=True):
            self.assertEqual(bool(w.count_nonzero()), region not in ("monitor","subconscious"))
        self.assertFalse(any(t.count_nonzero() for t in state.tensors()[2:]))
        state.fast.zero_()
        self.assertTrue(fresh.recall(probe)[0].fast.count_nonzero())
        self.assertEqual(fresh.recall(torch.tensor([1, 52, 52, 52]))[1], {})
        # Changing a hidden target must leave the retrieved matrix identical.
        subset = self.cases[1].clone()
        old = fresh.examine(subset)
        subset[:, -1] += 1
        new = fresh.examine(subset)
        self.assertEqual(old["weight_sha256"], new["weight_sha256"])
        self.assertEqual(old["hits"], {"memory": 3, "skill": 3})

    def test_retention_cost_blocks_promotion_without_discarding_live_weights(self):
        old = self.matrix.clone()
        with patch.object(self.bank, "_scores",
                          lambda *args: self.scores(*args, damage=True)):
            report = self.bank.promote(self.matrix, *self.cases)
        for kind,v in report.items():
            self.assertFalse(v["approved"])
            self.assertIn("no net gain on promotion checks", v["reasons"])
            self.assertFalse(self.bank.library.entries(kind))
        torch.testing.assert_close(old, self.matrix)

    def test_transfer_cannot_reuse_training_prefix_with_a_different_answer(self):
        support, transfer, retention = self.cases
        transfer[0, :-1] = support[1, :-1]
        transfer[0, -1] = 66
        with self.assertRaisesRegex(ValueError, "Repeated prefix"):
            self.bank.promote(self.matrix, support, transfer, retention)

    def test_skill_centroid_uses_a_coherent_neighborhood_of_visible_words(self):
        # Repeated themes with different endings and a disjoint group of topics.
        prefixes = [torch.tensor([1, *([theme]*8), ending])
                    for ending, theme in enumerate([30,30,30,30,59,59,78], start=2)]
        cues = [self.bank.cue(row) for row in prefixes]
        key, members = _neighborhood(cues)
        scores = torch.stack([_skill_cue(c) for c in cues]).double() @ key
        self.assertEqual(members, 4)
        self.assertTrue((scores[:4] >= .8).all())
        self.assertTrue((scores[4:] < .8).all())

    def test_neural_confidence_is_for_the_same_prediction_before_seeing_its_target(self):
        bank = SpeechSkills(self.system, "endpoint-A", verifier=self.guard)
        prompts = self.cases[0][:, :-1]
        weights = [self.matrix for _ in prompts]
        with torch.no_grad():
            self.guard.token[-1].bias.fill_(1.75)
        neural = bank._scores(prompts, weights, 2)
        plain = self.bank._scores(prompts, weights, 2)
        for (actual, confidence, scores), (top, raw, prior) in zip(neural, plain, strict=True):
            self.assertEqual(actual, top)
            torch.testing.assert_close(scores, prior, rtol=0, atol=0)
            expected = (torch.logit(torch.tensor(raw)) + 1.75).sigmoid()
            self.assertAlmostEqual(confidence, float(expected), places=6)

    def test_missed_transfer_still_measures_the_candidate_and_wrong_coordinates(self):
        bank = SpeechSkills(self.system, "endpoint-A", verifier=self.guard)
        support, transfer, retention = self.cases
        transfer = transfer.clone()
        transfer[:, 2:-1] = 83
        weights = torch.arange(self.matrix.numel()).float().reshape_as(self.matrix) / 100
        wrong = _wrong(weights)
        self.assertFalse(torch.equal(weights, wrong))
        torch.testing.assert_close(weights @ weights.mT, wrong @ wrong.mT)
        result = bank.promote(weights, support, transfer, retention, batch=4)["skill"]
        self.assertEqual(result["confidence_source"], "neural")
        self.assertEqual(result["retrieved_by_group"]["transfer"], 0)
        self.assertEqual(result["checks"]["transfer"]["nll_gain"], 0)
        self.assertNotEqual(result["forced"]["transfer"]["nll_gain"], 0)
        self.assertNotEqual(result["wrong"]["transfer"]["nll_gain"],
                            result["forced"]["transfer"]["nll_gain"])
        self.assertFalse(result["approved"])
        self.assertFalse(self.model.blocks[-1]._forward_pre_hooks)
        self.assertFalse(hasattr(bank, "_prefixes"))

    def test_calibration_manifest_excludes_documents_and_duplicate_windows_everywhere(self):
        def digest(s):
            return sha256(s.casefold().encode()).hexdigest()
        calibration = {"train": [], "test": []}
        unavailable = set()
        for i,source in enumerate(SOURCES):
            root = self.root/source
            root.mkdir()
            rows = [f"a{i}{k}bcdXXh{i}{k}hef" for k in range(9)]
            # A separate document with the same prompt and a different final token.
            rows.insert(1, f"a{i}0zcdXXy{i}0hef")
            calibration["train"].append(digest(rows[0]))
            unavailable.add(digest(rows[1]))
            (root/"train.txt").write_text("\n".join(rows))
            validation = [f"m{k}{i}hi" for k in range(5)]
            calibration["test"].append(digest(validation[0]))
            (root/"validation.txt").write_text("\n".join([f"old{j}" for j in range(64)] + validation))
        manifest = self.root/"speech.json"
        manifest.write_text(json.dumps(dict(documents=calibration)))
        for group in calibration.values():
            unavailable.update(group)
        report = benchmark(self.system, Letters(), self.model.native_writer, verifier=self.guard,
                           steps=4, length=4, documents=4, data=self.root, checks=3,
                           space="endpoint-A", skill_store=self.file, calibration_manifest=manifest)
        self.assertEqual(report["calibration_excluded"], dict(documents=4, windows=4))
        for group in (report["support_documents"], report["heldout_documents"],
                      report["skills"]["transfer_documents"], report["skills"]["retention_documents"]):
            self.assertFalse(unavailable.intersection(group))
        with self.assertRaisesRegex(ValueError, "speech calibration"):
            benchmark(self.system, Letters(), self.model.native_writer, data=self.root,
                      calibration_manifest={"train": []})

    def test_benchmark_wiring_fixed_controls_repeated_tasks_and_heldout_substitution(self):
        def prepare(letter):
            for i,source in enumerate(SOURCES):
                root = self.root/source
                root.mkdir(exist_ok=True)
                text = [f"a{i}{k}bcdXXh{i}{k}hef" for k in range(8)]
                (root/"train.txt").write_text("\n".join(text))
                rows = [f"old{j}" for j in range(64)] + [f"{letter}{k}{i}hi" for k in range(4)]
                (root/"validation.txt").write_text("\n".join(rows))

        def evaluate(**kwargs):
            return benchmark(self.system, Letters(), self.model.native_writer, verifier=self.guard,
                             steps=4, length=4, documents=4, data=self.root, checks=3, **kwargs)

        prepare("M")
        plain = evaluate()
        report = evaluate(space="endpoint-A", skill_store=self.file)
        json.dumps(report, allow_nan=False)
        self.assertEqual(plain["weight_sha256"], report["weight_sha256"])
        self.assertEqual(plain["heldout"], report["heldout"])
        self.assertEqual(plain["verifier"], report["verifier"])
        data = report["skills"]
        self.assertTrue(self.file.is_file())
        self.assertEqual(data["fresh"]["questions"], 4)
        all_ids = (data["transfer_documents"] + data["retention_documents"]
                   + report["support_documents"] + report["heldout_documents"])
        self.assertEqual(len(set(all_ids)), len(all_ids))
        original = self.file.read_bytes()
        prepare("Z")
        changed = evaluate(space="endpoint-A", skill_store=self.file)
        self.assertNotEqual(changed["heldout"]["sha256"], report["heldout"]["sha256"])
        self.assertEqual(changed["skills"]["promotion"], data["promotion"])
        self.assertNotEqual(changed["skills"]["storage"], str(self.file))
        self.assertEqual(self.file.read_bytes(), original)
