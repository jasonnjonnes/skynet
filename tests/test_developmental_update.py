"""CPU regression checks for the joint regional language curriculum."""
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from serna.base import load_base, verify_files
from serna.developmental_data import Lesson
from serna.developmental_train import run
from serna.developmental_update import Development, paired_loss
from serna.receptive_data import Episode
from tests.test_base import tiny_base


# Vocabulary and special IDs from tiny_base. The two worlds exchange colors.
_A = (1, 4, 6, 5)
_B = (1, 4, 6, 7)
_QUERY = (1, 4, 6)
_PAIR = Lesson("pairs", (), (_A + _QUERY[1:], _B + _QUERY[1:]), ((5, 8), (7, 8)),
               "roles", ((_A, _QUERY), (_B, _QUERY)))
_TEXT = Lesson("text", _A + _B[1:] + (8,), (), (), "story")
_SCIENCE = Lesson("science", _A + (3, 6, 7) * 4, (_QUERY, (1, 3, 6)),
                  ((5, 8), (7, 8)), "squad")


class _Course:
    def __init__(self, rows):
        self.rows = iter(rows)
        self.tokens = Counter()
        self.counts = {}
        self.observed = []

    def next(self, progress):
        row = next(self.rows)
        self.tokens[row.family] += len(row.context) + sum(map(len, row.questions))
        return row

    def feedback(self, topic, loss):
        self.observed.append((topic, loss))


class DevelopmentalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.parent = cls.root / "parent"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(915)
            source = tiny_base(cls.root)
            source.sleep(seed=7)
            source.upgrade_writer()
            source.upgrade_plasticity()
            source.expand_writer(16)
            cls.identity = source.save(cls.parent)

    def test_contrast_rewards_reversals_over_history_independent_favorites(self):
        scores = torch.tensor([[-1., -3.], [-1., -3.]], requires_grad=True)
        cost = paired_loss(scores)
        # The contrast component cancels a different frequency prior per reply.
        self.assertAlmostEqual(float(cost.detach() + scores.diagonal().mean().detach()),
                               math.log(2), places=6)
        cost.backward()
        self.assertTrue((scores.grad.diagonal() < 0).all())
        self.assertTrue((scores.grad.flip(0).diagonal() > 0).all())
        better = scores.detach() - scores.grad
        self.assertLess(paired_loss(better), cost)
        self.assertLess(paired_loss(better), paired_loss(better.flip(0)))

    def test_short_chunks_preserve_shared_passage_and_prior_turn_gradients(self):
        base = load_base(self.parent, device="cpu")
        trainer = Development(base, groups=2, chunk=3)
        self.addCleanup(trainer.close)
        for row in (replace(_SCIENCE, questions=(_A + _QUERY, _B + _QUERY)),
                    replace(_PAIR, turns=((_A, _A + _QUERY), (_B, _A + _QUERY)))):
            result = trainer.step(row)
            self.assertTrue(math.isfinite(result["loss"]))
            for key in ("first", "memory", "transition", "exit"):
                self.assertGreater(result["gradients"][key], 0., key)
        self.assertIsNotNone(result["shift"])
        self.assertTrue(result["separate"])
        self.assertTrue(all(p.grad is None for p in base.net.writer.parameters()))

    def test_practice_sleep_resume_and_verified_child(self):
        base = load_base(self.parent, device="cpu")
        full = base.core.tokens
        original = full.weight.detach().clone()
        vocab = base.system.vocabulary
        old_verifier = int(base.net.verifier.token_steps)
        self.assertLess(vocab, len(original))
        cases = (Episode(("sky is blue", "sea is green"), "sky is", "blue", "green", "roles"),
                 Episode(("sky is green", "sea is blue"), "sky is", "green", "blue", "roles"))
        course = _Course((_PAIR, _SCIENCE, _TEXT, _PAIR, _TEXT))
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            # Only substitute the vocabulary of the training histories. Replay,
            # verifier training and all optimizer steps use the real modules.
            with patch("serna.developmental_train.pair", return_value=cases) as pair, \
                    patch("serna.developmental_train.log"):
                result = run(base, course, out, seconds=300., seed=41, groups=2, lr=.001,
                             chunk=8, max_steps=5, sleep_every=3)
            pair.assert_called_once_with("train", 0, 42)
            self.assertEqual(result["step"], 5)
            self.assertEqual(len(course.observed), 5)
            self.assertEqual(result["stats"]["sleep"], 1)
            self.assertEqual(result["stats"]["shared_passages"], 1)
            self.assertEqual(result["groups"]["updates"], 5)
            self.assertGreater(result["groups"]["modified"], 0)
            self.assertGreater(int(base.net.verifier.token_steps), old_verifier)
            rows = [json.loads(line) for line in (out / "lessons.jsonl").read_text().splitlines()]
            self.assertEqual([r["separate"] for r in rows if r["family"] == "pairs"], [True, False])
            self.assertTrue(all(math.isfinite(r["loss"]) for r in rows))
            self.assertEqual(json.loads((out / "trained.json").read_text())["step"], 5)
            replay = rows[2]["rehearsal"]
            for field in ("writer_changed", "memory_changed"):
                self.assertGreater(replay[field], 0)
            self.assertGreater(replay["actions"]["changed"], 0)
            self.assertIs(base.core.tokens, full)
            self.assertFalse(torch.equal(original[:vocab], full.weight[:vocab]))
            torch.testing.assert_close(full.weight[vocab:], original[vocab:], atol=0, rtol=0)
            self.assertFalse(base.core.training)
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in base.core.parameters()))
            self.assertTrue(all(not block.plastic_indices and block.credit is None
                                for block in base.core.blocks))
            base.refresh()
            identity = base.save(out / "child")
            self.assertNotEqual(identity, self.identity)
            self.assertEqual(verify_files(self.parent)["identity"], self.identity)
            child = load_base(out / "child", device="cpu")
            self.assertEqual(child.identity, identity)
            self.assertEqual(child.metadata["base_parent"], self.identity)
            torch.testing.assert_close(child.core.state_dict(), base.core.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(child.net.verifier.state_dict(), base.net.verifier.state_dict(),
                                       atol=0, rtol=0)
