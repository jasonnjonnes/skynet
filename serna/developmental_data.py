"""Streaming train-only curriculum for the regional language experiment."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re

from .receptive_data import TOPICS, pair


@dataclass(frozen=True)
class Lesson:
    family: str
    context: tuple[int, ...]
    questions: tuple[tuple[int, ...], ...]
    answers: tuple[tuple[int, ...], ...]
    topic: str = ""
    turns: tuple[tuple[tuple[int, ...], ...], ...] = ()


_SHARES = {"text": 30, "pairs": 25, "dialogue": 20, "science": 15, "weakness": 10}


def _lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield line.strip()


def _dialogue(path):
    # Retain the first substantial request per conversation. Later replies
    # often need previous answers and repeated greetings dominate the corpus.
    for line in _lines(path):
        for turn in re.split(r"(?:^|\s)User:\s*", line)[1:]:
            request, marker, reply = turn.partition("Assistant:")
            request, reply = request.strip(), reply.strip()
            if marker and reply and request and len(request.split()) >= 4:
                if len(request) <= 240 and len(reply) <= 320:
                    yield request, reply
                break


class Curriculum:
    def __init__(self, tokenizer, foundation: Path, text: Path, seed: int):
        self.tokenizer = tokenizer
        self.bos = tokenizer.token_to_id("<bos>")
        self.eos = tokenizer.token_to_id("<eos>")
        if self.bos is None or self.eos is None:
            raise ValueError("Tokenizer needs <bos> and <eos>")
        self.seed = seed
        self.rng = random.Random(seed)
        self.tokens = Counter()
        self.losses = {}
        self.indices = Counter()
        self.stories = list(_lines(text / "train.txt"))
        self.prose = list(_lines(foundation / "train.txt"))
        self.dialogues = sorted(set(_dialogue(text / "train-dialogue.txt")),
                                key=lambda p: (len(p[0]) + len(p[1]), p))
        self.groups = defaultdict(list)
        qa_counts = Counter()
        for line in _lines(foundation / "train-reading.jsonl"):
            row = json.loads(line)
            family = row["family"]
            question = row["question"].strip()
            answer = row["answers"][0].strip()
            passage = row["passage"].strip()
            if not all((question, answer, passage)):
                raise ValueError("Incomplete training example")
            self.groups[family, passage].append((question, answer))
            qa_counts[family] += 1
        if not all((self.groups, self.dialogues, self.stories, self.prose)):
            raise ValueError("Empty training source")
        self.counts = dict(stories=len(self.stories), expository=len(self.prose),
                           dialogue=len(self.dialogues), passages=len(self.groups),
                           science=sum(qa_counts.values()), **qa_counts)
        self.queue = []
        self.mixed = False

    def _ids(self, value):
        return tuple(self.tokenizer.encode(value, add_special_tokens=False).ids)

    def _message(self, value):
        return (self.bos, *self._ids(value))

    def _reply(self, value):
        return (*self._ids(" " + value), self.eos)

    def _science(self, progress):
        # One shuffled visit per question per epoch. Group by actual evidence,
        # not document ID, since a ROPES background spans distinct situations.
        if not self.queue:
            for (family, passage), group in self.groups.items():
                rows = self.rng.sample(group, len(group))
                for start in range(0, len(rows), 3):
                    self.queue.append((family, passage, rows[start:start + 3]))
            self.rng.shuffle(self.queue)
            self.mixed = progress >= .3
            if not self.mixed:
                self.queue.sort(key=lambda row: len(row[1]) // 100, reverse=True)
        if progress >= .3 and not self.mixed:
            self.rng.shuffle(self.queue)
            self.mixed = True
        family, passage, rows = self.queue.pop()
        return Lesson("science", self._message(passage),
                      tuple(self._message(q) for q, _ in rows),
                      tuple(self._reply(a) for _, a in rows), family)

    def _text(self, progress):
        story = self.rng.random() < (.85 if progress < .1 else .45)
        line = self.rng.choice(self.stories if story else self.prose)
        # Sample contiguous sentences throughout the document, including
        # middle and final sections. A long single sentence gets a window.
        sentences = re.split(r'(?<=[.!?])\s+', line)
        start = self.rng.randrange(len(sentences))
        part = " ".join(sentences[start:])[:900]
        ids = self._ids(part)
        if len(ids) > 126:
            ends = [m.end() for m in re.finditer(r'[.!?](?=\s)', part)]
            for end in reversed(ends):
                if end > 450:
                    continue
                short = self._ids(part[:end])
                if len(short) <= 126:
                    ids = short
                    break
            else:
                offset = self.rng.randrange(len(ids) - 125)
                ids = ids[offset:offset + 126]
        return Lesson("text", (self.bos, *ids, self.eos), (), (),
                      "story" if story else "expository")

    def _pair(self, family, progress):
        topics = TOPICS if progress >= .2 else ("roles", "reference", "ownership", "time")
        if family == "weakness" and self.losses:
            weights = [1 + self.losses.get(t, 0) for t in topics]
            topic = self.rng.choices(topics, weights=weights)[0]
        else:
            topic = self.rng.choice(topics)
        index = self.indices[topic] * len(TOPICS) + TOPICS.index(topic)
        self.indices[topic] += 1
        worlds = pair("train", index, self.seed)
        # Apply the same paraphrase to both worlds. Preserve a space before
        # each name so reversing them cannot change the token histogram.
        prefix = self.rng.choice(("Listen.", "Remember this.", "Here's what happened."))
        follow = self.rng.choice(("", "Think back. ", "Tell me. "))
        messages = [(x.facts[0].replace("Listen.", prefix, 1), x.facts[1], follow + x.question)
                    for x in worlds]
        return Lesson(family, (), tuple(self._message(" ".join(row)) for row in messages),
                      tuple(self._reply(x.answer) for x in worlds), topic,
                      tuple(tuple(map(self._message, row)) for row in messages))

    def feedback(self, topic: str, loss: float):
        """Track recent training difficulty, with a floor for exploration."""
        if topic in TOPICS and math.isfinite(loss):
            value = max(0., min(12., float(loss)))
            self.losses[topic] = .8 * self.losses.get(topic, value) + .2 * value

    def next(self, progress: float) -> Lesson:
        # Choose the family furthest behind its target input-token budget.
        family = min(_SHARES, key=lambda k: self.tokens[k] / _SHARES[k])
        if family == "science":
            row = self._science(progress)
        elif family == "dialogue":
            size = len(self.dialogues)
            if progress < .2:
                size = max(1, size // 3)
            question, reply = self.dialogues[self.rng.randrange(size)]
            row = Lesson(family, (self.bos,), (self._message(question),),
                         (self._reply(reply),), family)
        elif family == "text":
            row = self._text(progress)
        else:
            row = self._pair(family, progress)
        self.tokens[family] += len(row.context) + sum(map(len, row.questions))
        return row
