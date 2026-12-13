from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import re
import unittest

from tokenizers import Tokenizer

from serna.memory_challenge import BLIND_NAMES, NONCE_PLACES, REAL_PLACES
from serna.reading import PLACES
from serna.two_fact_data import COLORS, NEW_COLORS, TRAIN_NAMES, TRAIN_PLACES, episodes


SPLITS = ("train", "standard", "nonce", "reworded", "new_colors", "reversed")
VARIANTS = ("current", "rotate_owners", "rotate_places", "both", "reorder")


def word(sentence, vocabulary):
    found, = vocabulary.intersection(re.findall("[A-Za-z]+", sentence))
    return found


class TwoFactDataTests(unittest.TestCase):
    def test_reconstruct_answers_only_from_text(self):
        for split in SPLITS:
            names = set(TRAIN_NAMES if split == "train" else BLIND_NAMES)
            places = set({"train": TRAIN_PLACES, "nonce": NONCE_PLACES}.get(split, REAL_PLACES))
            colors = set(NEW_COLORS if split == "new_colors" else COLORS)
            for variant in VARIANTS:
                for e in episodes(12, 831, split=split, variant=variant):
                    self.assertEqual((len(e.ownership), len(e.parking), len(e.questions)), (3, 3, 4))
                    owners = {word(s, colors): word(s, names) for s in e.ownership}
                    parked = {word(s, names): word(s, places) for s in e.parking}
                    self.assertEqual(set(owners.values()), set(parked))
                    asked = [word(q, colors) for q in e.questions]
                    self.assertEqual(len(set(asked)), 4)
                    self.assertEqual(len(set(e.answers)), 4)
                    self.assertEqual(e.answers.count("unknown"), 1)
                    links = tuple(owners.get(c, "unknown") for c in asked)
                    self.assertEqual(links, e.links)
                    self.assertEqual(tuple(parked.get(p, "unknown") for p in links), e.answers)

    def test_single_changes_and_cancellation(self):
        for split in SPLITS:
            variants = [episodes(32, 251, split=split, variant=v) for v in VARIANTS]
            for ref, owners, places, both, reorder in zip(*variants, strict=True):
                for changed in (owners, places, both, reorder):
                    self.assertEqual(changed.questions, ref.questions)
                self.assertEqual(ref.parking, owners.parking)
                self.assertEqual(ref.ownership, places.ownership)
                self.assertEqual(ref.links, places.links)
                self.assertEqual(both.ownership, owners.ownership)
                self.assertEqual(both.parking, places.parking)
                self.assertEqual(both.links, owners.links)
                self.assertEqual(both.answers, ref.answers)
                self.assertEqual(reorder.links, ref.links)
                self.assertEqual(reorder.answers, ref.answers)
                for original, reordered in [(ref.ownership, reorder.ownership), (ref.parking, reorder.parking)]:
                    self.assertCountEqual(original, reordered)
                    self.assertTrue(all(a != b for a, b in zip(original, reordered)))
                for i, true in enumerate(ref.answers):
                    if true == "unknown":
                        self.assertEqual(owners.answers[i], places.answers[i])
                        self.assertEqual(owners.answers[i], "unknown")
                    else:
                        self.assertNotEqual(ref.links[i], owners.links[i])
                        self.assertEqual(len({true, owners.answers[i], places.answers[i]}), 3)

    def test_order_coverage_and_matched_transfer_sets(self):
        relative_order, question_order = set(), set()
        base = episodes(512, 931, split="standard")
        for e in base:
            people = [s.split()[0] for s in e.ownership]
            relative_order.add(tuple(people.index(s.split()[0]) for s in e.parking))
            question_order.add(tuple((people + ["unknown"]).index(p) for p in e.links))
        self.assertEqual(len(relative_order), 6)
        self.assertEqual(len(question_order), 24)
        for split in ("nonce", "reworded", "reversed", "new_colors"):
            for ref, other in zip(base, episodes(32, 931, split=split)):
                self.assertEqual(other.links, ref.links)
                if split != "nonce":
                    self.assertEqual(other.answers, ref.answers)
                else:
                    self.assertEqual(other.ownership, ref.ownership)
                    self.assertEqual(other.questions, ref.questions)
                if split == "new_colors":
                    self.assertEqual(other.parking, ref.parking)

    def test_disjoint_labels_and_api(self):
        held = set(NEW_COLORS + REAL_PLACES + NONCE_PLACES + BLIND_NAMES)
        self.assertTrue(held.isdisjoint(TRAIN_NAMES + TRAIN_PLACES + COLORS))
        self.assertTrue(set(PLACES).issubset(TRAIN_PLACES))
        self.assertEqual(episodes(0, 11), [])
        self.assertEqual(episodes(2, 11), episodes(2, 11, split="train", variant="current"))
        with self.assertRaises(FrozenInstanceError):
            episodes(1, 11)[0].links = ()
        for args in ({"split": "invalid"}, {"variant": "invalid"}, {"n": -1}):
            with self.assertRaises(ValueError):
                episodes(seed=11, **({"n": 1} | args))

    def test_token_budget(self):
        default = Path(__file__).resolve().parents[1] / ".serna/regional-stories-4/tokenizer.json"
        path = Path(os.environ.get("SERENA_TOKENIZER", default))
        if not path.exists():
            self.skipTest("Set SERENA_TOKENIZER to the trained tokenizer.json")
        tokenizer = Tokenizer.from_file(str(path))
        for label in TRAIN_NAMES + TRAIN_PLACES + BLIND_NAMES + REAL_PLACES + NONCE_PLACES + ("unknown",):
            ids = tokenizer.encode(" " + label, add_special_tokens=False).ids
            self.assertLessEqual(len(ids) + 1, 9, label)
            self.assertEqual(tokenizer.decode(ids), " " + label)
