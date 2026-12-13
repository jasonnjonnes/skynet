from collections import Counter, defaultdict
import os
from pathlib import Path
import re
import unittest

from tokenizers import Tokenizer

from serna.memory_challenge import BLIND_NAMES, NONCE_PLACES, REAL_PLACES, challenges
from serna.reading import NAMES, PLACES


class MemoryChallengeTests(unittest.TestCase):
    def test_reserved_inventory(self):
        old_places = {"museum", "attic", "harbor", "cinema", "bakery", "stadium", "office", "bridge"}
        words = REAL_PLACES + NONCE_PLACES
        self.assertEqual(len(set(words)), len(words))
        self.assertTrue(all(re.fullmatch("[a-z]+", word) for word in words))
        self.assertTrue(set(words).isdisjoint(old_places.union(PLACES, {"unknown"})))
        self.assertTrue(set(BLIND_NAMES).isdisjoint(NAMES))

    def test_fixed_seed_and_partial_blocks(self):
        self.assertEqual(challenges(3), challenges(3, seed=881))
        self.assertNotEqual(challenges(3), challenges(3, seed=882))
        self.assertTrue(all(len(rows) == 4 * 21 for rows in challenges(21).values()))
        self.assertTrue(all(not rows for rows in challenges(0).values()))
        with self.assertRaises(ValueError):
            challenges(-1)

    def test_answers_from_sentence_order(self):
        splits = challenges()
        self.assertEqual(set(splits), {"standard", "nonce", "rephrased", "reversed", "long_gap"})
        for key, rows in splits.items():
            self.assertEqual(len(rows), 320)
            self.assertEqual(len({q.passage for q in rows}), 80)
            places = NONCE_PLACES if key == "nonce" else REAL_PLACES
            orders = set()
            for i in range(0, len(rows), 4):
                group = rows[i:i+4]
                self.assertEqual(len({q.passage for q in group}), 1)
                self.assertEqual(len({q.question for q in group}), 4)
                self.assertEqual(len({q.answers for q in group}), 4)
                orders.add(tuple(q.family for q in group))
                history = defaultdict(list)
                for sentence in group[0].passage.rstrip(".").split(". "):
                    words = re.findall("[A-Za-z]+", sentence)
                    name, = set(words).intersection(BLIND_NAMES)
                    place, = set(words).intersection(places)
                    history[name].append(place)
                    distance = words.index(place) - words.index(name)
                    self.assertEqual(distance < 0, key == "reversed")
                    self.assertEqual(distance > 12, key == "long_gap")
                self.assertEqual(sorted(map(len, history.values())), [1, 1, 2])
                self.assertEqual(len({p for visits in history.values() for p in visits}), 4)
                for j, q in enumerate(group):
                    name = q.question.rstrip("?").split()[-1]
                    self.assertIn(name, BLIND_NAMES)
                    self.assertEqual(q.family, ("unknown", "stable", "revised")[len(history[name])])
                    self.assertEqual(q.answers, (history[name][-1] if history[name] else "unknown",))
                    reference = splits["standard"][i+j]
                    self.assertEqual(reference.question, f"Where is {name}?")
                    self.assertEqual(q.family, reference.family)
                    if key != "nonce":
                        self.assertEqual(q.answers, reference.answers)
            self.assertEqual(len(orders), 12)
            for family, count in (("stable", 10), ("revised", 5)):
                self.assertEqual(Counter(q.answers[0] for q in rows if q.family == family),
                                 {place: count for place in places})

    def test_trained_tokenizer(self):
        default = Path(__file__).resolve().parents[1] / ".serna/regional-stories-4/tokenizer.json"
        path = Path(os.environ.get("SERENA_TOKENIZER", default))
        if not path.exists():
            self.skipTest("Set SERENA_TOKENIZER to the trained tokenizer.json")
        tokenizer = Tokenizer.from_file(str(path))

        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False)

        for word in REAL_PLACES + NONCE_PLACES + ("unknown",):
            ids = encode(" " + word).ids
            self.assertLessEqual(len(ids) + 1, 9)  # Include the generated EOS.
            self.assertEqual(tokenizer.decode(ids), " " + word)
        for rows in challenges().values():
            for q in rows:
                name = " " + q.question.rstrip("?").split()[-1]
                expected = encode(name).ids
                for text in ("Passage: " + q.passage, "Question: " + q.question):
                    encoding = encode(text)
                    for match in re.finditer(name + r"\b", text):
                        span = [i for i, (a, b) in zip(encoding.ids, encoding.offsets)
                                if a >= match.start() and b <= match.end()]
                        self.assertEqual(span, expected)
