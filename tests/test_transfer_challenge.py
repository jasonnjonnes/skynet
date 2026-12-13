import re
import unittest

from serna.transfer_challenge import challenge
from serna.transfer_memory import training_examples
from serna.transfer_trial import summarize


def from_text(facts, questions):
    """Reconstruct the two edges without the generator's indices or domain labels."""
    links, properties = {}, {}
    for line in facts:
        match line.lower().removesuffix(".").split():
            case (["a", s, "is", "made", "of", b] | ["the", s, "sails", "on", "the", b] |
                  [b, "is", "what", "the", s, "is", "made", "of"]):
                links[s] = b
            case ["a", _, "is", "next", "to", _]:
                continue
            case [b, v, x] | ["the", b, v, x]:
                properties[b, v.removesuffix("s")] = x
            case [x, "is", v, "by", b]:
                properties[b, v] = x
            case _:
                raise AssertionError(line)
    for q in questions:
        match q.lower().replace("'s ship", "").removesuffix("?").split():
            case ["what", "does", "the", s, v] | ["what", "is", v, "by", "the", s]:
                b = links.get(s, "unknown")
                yield b, properties.get((b, v), "unknown")
            case _:
                raise AssertionError(q)


class TransferChallengeTests(unittest.TestCase):
    def test_paired_interventions_keep_vocabulary_and_queries(self):
        facts, queries, key = challenge()
        self.assertIn("Copper conducts electricity.", facts[0])
        self.assertIn("A wire is made of copper.", facts[0])
        self.assertEqual(queries[0][0], "What does the wire conduct?")
        for i in range(0, len(key), 2):
            a, b = key[i:i+2]
            self.assertEqual((a["domain"], a["pair"]), (b["domain"], b["pair"]))
            self.assertEqual(queries[i], queries[i+1])
            self.assertCountEqual(" ".join(facts[i]).split(), " ".join(facts[i+1]).split())
            for x, y in zip(a["answers"], b["answers"], strict=True):
                if "unknown" in (x, y):
                    self.assertEqual(x, y)
                else:
                    self.assertNotEqual(x, y)

    def test_answers_and_unknowns_follow_supplied_facts(self):
        for facts, queries, row in zip(*challenge(), strict=True):
            self.assertEqual((len(facts), len(queries)), (9, 3))
            self.assertEqual(list(from_text(facts, queries)), list(zip(row["links"], row["answers"], strict=True)))
            self.assertEqual(row["answers"].count("unknown"), int(row["domain"] in ("missing", "invalid")))
            self.assertEqual(row["links"].count("unknown"), int(row["domain"] == "invalid"))

    def test_material_terms_absent_from_training(self):
        held = set(("wire copper silver glass iron tin brass steel gold lead zinc electricity made material materials "
                    "conduct conducts conducted conducting conductivity reflect reflects reflected").split())
        for seed in (7, 19, 41):
            tokens = {w for text, _, _ in training_examples(seed) for w in re.findall(r"[a-z]+", text.lower())}
            self.assertFalse(held & tokens, (seed, held & tokens))

    def test_pair_requires_all_six_answers(self):
        rows = [dict(domain="missing", pair=0, answers=[a, b, "unknown"])
                for a, b in (("heat", "light"), ("light", "heat"))]
        matched = [r["answers"].copy() for r in rows]
        guesses = dict(matched=matched, swapped=matched[::-1])
        stats = summarize(rows, guesses, "missing")
        self.assertEqual((stats["perfect_pairs"], stats["swapped"]["correct"]), (1, 2))
        self.assertTrue(stats["swapped_follows_other"])
        matched[1][2] = "heat"
        stats = summarize(rows, guesses, "missing")
        self.assertEqual((stats["perfect_pairs"], stats["matched"]["abstained"]), (0, 1))
