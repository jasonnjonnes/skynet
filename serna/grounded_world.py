"""Two counterbalanced miniature languages grounded in the same action space.

Only text and visible scene precede the event. During study the teacher can
reveal that event afterwards. Exam events and the grammar/lexicon stay private.
"""
from dataclasses import dataclass
import random

import torch


@dataclass(frozen=True)
class Batch:
    text: torch.Tensor    # [N, 3] shuffled word IDs in surface order, -1 padding
    event: torch.Tensor   # [N, 3] actor, action, patient, -1 for missing fields
    scene: torch.Tensor   # [N, 6] shuffled objects, including all participants


@dataclass(frozen=True)
class Course:
    study: Batch
    words: Batch
    commands: Batch


def _pairs(seed, language):
    """Divide unordered pairs across both courses before choosing verbs or roles.

    A round-robin schedule over 80 objects yields 79 disjoint matchings.
    Shuffle labels and matchings. Each object occurs ten times in sentences
    and at least once on the command exam, in each language.
    """
    rng = random.Random(f"pairing:{seed}")
    ids = rng.sample(range(80), 80)
    order = rng.sample(range(79), 24)
    start = 12 * language

    def matching(i):
        return [(ids[79], ids[i])] + [
            (ids[(i - j) % 79], ids[(i + j) % 79]) for j in range(1, 40)]

    selected = [matching(i) for i in order[start:start + 12]]
    study = [pair for group in selected[:10] for pair in group]
    exam = selected[10] + rng.sample(selected[11], 24)
    return study, exam


def _batch(rows):
    return Batch(*(torch.tensor(column, dtype=torch.long) for column in zip(*rows, strict=True)))


def course(seed: int, language: int) -> Course:
    """Build four rounds of 100 naming examples then 100 witnessed actions.

    The second language uses a fresh word permutation and new scenarios.
    The same seed keeps the surface order shared between the two languages.
    """
    if type(seed) is not int or type(language) is not int or language not in (0, 1):
        raise ValueError("Expected an integer seed and language 0 or 1")
    grammar = random.Random(f"order:{seed}").getrandbits(1)
    lexicon = random.Random(f"lexicon:{seed}:{language}").sample(
        range(100 * language, 100 * (language + 1)), 100)
    training, withheld = _pairs(seed, language)
    seen = set()

    def scene(rng, *participants):
        others = [obj for obj in range(80) if obj not in participants]
        while True:
            visible = list(participants) + rng.sample(others, 6 - len(participants))
            signature = frozenset(visible)
            if signature not in seen:
                seen.add(signature)
                rng.shuffle(visible)
                return tuple(visible)

    def names(rng):
        for i in rng.sample(range(100), 100):
            if i < 80:
                event, visible = (i, -1, -1), scene(rng, i)
            else:
                event, visible = (-1, i - 80, -1), scene(rng)
            yield (lexicon[i], -1, -1), event, visible

    def actions(rng, pairs, paired):
        verbs = (list(range(20)) * (len(pairs) // 20)
                 + rng.sample(range(20), len(pairs) % 20))
        rng.shuffle(verbs)
        rng.shuffle(pairs)
        for (a, b), verb in zip(pairs, verbs, strict=True):
            if rng.getrandbits(1):
                a, b = b, a
            visible = scene(rng, a, b)
            text = (lexicon[a], lexicon[80 + verb], lexicon[b])
            if grammar:
                text = text[::-1]
            yield text, (a, verb, b), visible
            if paired:
                yield text[::-1], (b, verb, a), visible

    study = random.Random(f"study:{seed}:{language}")
    exam = random.Random(f"exam:{seed}:{language}")
    study.shuffle(training)
    rows = []
    for start in range(0, 400, 100):
        rows.extend(names(study))
        rows.extend(actions(study, training[start:start + 100], False))
    return Course(_batch(rows), _batch(names(exam)), _batch(actions(exam, withheld, True)))
