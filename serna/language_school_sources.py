"""Deterministic English practice and document-disjoint reading checks.

The original QA files supply free answers. Alternatives come from the question
or other items on the same side of the split. Some ROPES questions name two
candidates outright, so the nominal four-way chance rate is optimistic.
"""
from collections import defaultdict
from itertools import zip_longest
import json
from pathlib import Path
import random
import re

from .language_school_data import Lesson


_QA = ("squad", "ropes")
_SPLITS = ("validation", "test")


def _lines(path):
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            if line.strip():
                yield line.strip()


def _read(path):
    for line in _lines(path):
        row = json.loads(line)
        if row["family"] in _QA:
            yield row


def _normal(text):
    return " ".join(text.casefold().split())


def _alias(text):
    return re.sub(r"^(?:a|an|the) ", "", " ".join(re.findall(r"\w+", text.casefold())))


def _sentences(text):
    # Keep punctuation and closing quotes. Never cut a passage at a token index.
    return re.split(r'(?<!Mr\.)(?<!Mrs\.)(?<!Dr\.)(?:(?<=[.!?])|(?<=[.!?]["”]))\s+(?=[A-Z0-9"“])', text)


def _dialogue(text):
    turns = re.split(r" (?=User: )", text)
    # The second exchange usually introduces the actual subject after greetings.
    for turn in turns[1:] + turns[:1]:
        prompt, tag, reply = turn.partition(" Assistant: ")
        if tag and reply and prompt.startswith("User: "):
            yield prompt + " Assistant:", " " + reply


def _prose(text):
    sentences = _sentences(text)
    for previous, following in zip(sentences, sentences[1:]):
        if (re.search(r'[.!?]["”]?$', following)
                and all(re.search(r"[a-zA-Z]{2}", s) and not re.search(r"#|https?://|_", s)
                        for s in (previous, following))):
            yield previous, " " + following


def _background(passage, question):
    """Short ROPES fallback using only question and situation, never the key."""
    background, sep, situation = passage.partition(" Situation: ")
    if not sep or not background.startswith("Background: "):
        return None

    def terms(text):
        return set(re.findall(r"[a-z]{4,}", text.lower())) - {
            "what", "which", "when", "that", "than", "will", "have", "would", "with", "this"}

    query, scene = terms(question), terms(situation)

    def score(sentence):
        words = terms(sentence)
        return 2 * len(query & words) + len(scene & words)

    # Retain the entire situation and the most relevant complete premise.
    sentence = max(_sentences(background.removeprefix("Background: ")), key=score)
    if score(sentence):
        return "Background: " + sentence + sep + situation
    return None


def _alternatives(pool, row, gold):
    # Do not omit the named alternative when the question offers a binary choice.
    if row["family"] == "ropes":
        for a, b in re.findall(r"([\w'-]+) or ([\w'-]+)", row["question"]):
            if gold.casefold() in (a.casefold(), b.casefold()):
                yield b if gold.casefold() == a.casefold() else a

    def rank(other):
        text = other["answers"][0].strip()
        return (text[:1].isdigit() != gold[:1].isdigit(),
                text[:1].isupper() != gold[:1].isupper(),
                other["passage"] != row["passage"],
                abs(len(text.split()) - len(gold.split())),
                other["group"] != row["group"])

    for other in sorted(pool, key=rank):
        yield other["answers"][0].strip()


class Corpus:
    def __init__(self, tokenizer, foundation: Path, prose: Path, seed: int, limit: int = 256):
        if type(seed) is not int or type(limit) is not int or limit < 3:
            raise ValueError("Expected integer seed and a budget for BOS, prompt and continuation")
        self.tokenizer, self.limit, self.seed = tokenizer, limit, seed
        self.special = {tokenizer.token_to_id(s) for s in ("<pad>", "<bos>", "<eos>", "<unk>")}
        train = {"prose": list(_lines(prose / "train.txt")),
                 "dialogue": list(_lines(prose / "train-dialogue.txt")), "squad": [], "ropes": []}
        groups = set()
        passages = {_normal(text) for source in ("prose", "dialogue") for text in train[source]}
        for row in _read(foundation / "train-reading.jsonl"):
            groups.add(row["group"])
            passages.add(_normal(row["passage"]))
            train[row["family"]].append(row)
        self._held = {s: [] for s in _SPLITS}
        by_group = defaultdict(list)
        for row in _read(foundation / "validation-reading.jsonl"):
            if row["group"] not in groups and _normal(row["passage"]) not in passages:
                by_group[row["group"]].append(row)
        owner = {}
        for family in _QA:
            keys = sorted(k for k, rows in by_group.items() if rows[0]["family"] == family)
            random.Random(f"{seed}:{family}:groups").shuffle(keys)
            for i, key in enumerate(keys):
                split = _SPLITS[i % 2]
                for row in by_group[key]:
                    if owner.setdefault(_normal(row["passage"]), split) == split:
                        self._held[split].append(row)
        # Tokenize only the requested prefix of each shuffled training pool.
        # Counts describe source records before the tokenizer fit check.
        self.counts = {name: len(rows) for name, rows in train.items()}
        self.counts["heldout_groups"] = {s: len({r["group"] for r in rows})
                                          for s, rows in self._held.items()}
        self._streams, self._cache = {}, {}
        for name, rows in train.items():
            random.Random(f"{seed}:{name}:train").shuffle(rows)
            self._streams[name] = self._examples(name, rows)
            self._cache[name] = []

    def _ids(self, text):
        return tuple(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def _fits(self, prompt, continuation):
        x, y = self._ids(prompt), self._ids(continuation)
        return (x and y and len(x) + len(y) < self.limit and not self.special.intersection(x + y)
                and self._ids(prompt + continuation) == x + y)

    def _qa(self, row):
        passage, question = row["passage"], row["question"]
        suffix = f"\nQuestion: {question}\nAnswer:"
        if row["family"] == "ropes" and len(self._ids(passage + suffix)) >= self.limit - 12:
            passage = _background(passage, question)
            if not passage:
                return
        prompt = passage + suffix
        for answer in row["answers"]:
            if answer.strip() and self._fits(prompt, " " + answer.strip()):
                return passage, prompt, answer.strip()

    def _examples(self, source, rows):
        for row in rows:
            if source in _QA:
                result = self._qa(row)
                if result:
                    _, prompt, answer = result
                    yield prompt, " " + answer, ""
            else:
                for prompt, tail in (_dialogue if source == "dialogue" else _prose)(row):
                    if self._fits(prompt, tail):
                        yield prompt, tail, ""
                        break

    def get(self, source: str, index: int) -> tuple[str, str, str]:
        if source not in self._cache or type(index) is not int or index < 0:
            raise ValueError("Expected a training source and nonnegative index")
        cache = self._cache[source]
        while index >= len(cache):
            item = next(self._streams[source], None)
            if item is None:
                break
            cache.append(item)
        if not cache:
            raise ValueError(f"No complete {source} examples fit the token budget")
        return cache[index % len(cache)]

    def exam(self, split: str, n: int) -> list[Lesson]:
        if split not in _SPLITS or type(n) is not int or n < 0:
            raise ValueError("Expected validation or test and a nonnegative count")
        if not n:
            return []
        rng = random.Random(f"{self.seed}:{split}:exam")
        rows = self._held[split].copy()
        rng.shuffle(rows)
        pools = [[r for r in rows if r["family"] == family] for family in _QA]
        results, used = [], set()

        # Take distinct situations first, alternating sources whenever possible.
        def eligible(pool):
            for row in pool:
                key = _normal(row["passage"])
                if key in used:
                    continue
                sample = self._qa(row)
                if not sample:
                    continue
                passage, prompt, gold = sample
                seen = {_alias(a) for a in row["answers"]}
                ids = {self._ids(" " + gold)}
                choices = [gold]
                for text in _alternatives(pool, row, gold):
                    key_text = _alias(text)
                    if not key_text or key_text in seen or not self._fits(prompt, " " + text):
                        continue
                    code = self._ids(" " + text)
                    if code in ids:
                        continue
                    choices.append(text)
                    ids.add(code)
                    seen.add(key_text)
                    if len(choices) == 4:
                        rng.shuffle(choices)
                        used.add(key)
                        yield Lesson(row["family"], passage, row["question"], gold, "", tuple(choices))
                        break

        for pair in zip_longest(*(eligible(pool) for pool in pools)):
            for item in pair:
                if item:
                    results.append(item)
                    if len(results) == n:
                        return results
        raise ValueError(f"Only {len(results)} complete {split} questions fit the token budget")
