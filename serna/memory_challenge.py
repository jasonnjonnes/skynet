"""Matched held-out location updates for the neural memory trial.

The vocabularies are reserved from supervised binding training. No claim is
made about which words the underlying language model saw in pretraining.
"""

import random

from .reading import Question
from .revision_trial import BLIND_NAMES


REAL_PLACES = ("brewery", "factory", "airport", "hotel", "market", "farm", "beach", "station",
               "garage", "theater", "chapel", "bank", "temple", "zoo", "port", "depot")
NONCE_PLACES = ("zelvo", "mavik", "tazun", "kelro", "nupel", "rixam", "lodvi", "befro",
                "vunal", "gazit", "pexil", "jorva", "sifek", "wemur", "dalpo", "huvex")

_STANDARD = ("{} went to the {}.", "Then {} walked to the {}.", "Where is {}?")
_GAP = ", after taking a short break to watch the clouds drift slowly across the sky,"
_TEMPLATES = {
    "standard": _STANDARD,
    "nonce": _STANDARD,
    "rephrased": ("{} traveled to the {}.", "After that, {} reached the {}.",
                  "What is the current location of {}?"),
    "reversed": ("The {1} was the destination of {0}.", "The {1} was the next destination of {0}.",
                 _STANDARD[2]),
    "long_gap": ("{}" + _GAP + " went to the {}.", "Then {}" + _GAP + " walked to the {}.",
                 _STANDARD[2]),
}


def _draws(rng, vocabulary, n):
    """Balance each role across the vocabulary once per complete block."""
    size = len(vocabulary)
    for _ in range(0, n, size):
        words = rng.sample(vocabulary, size)
        for start in rng.sample(range(size), size):
            yield tuple(words[(start + offset) % size] for offset in range(4))


def challenges(n=80, seed=881, *, stale=False, rotate=False) -> dict[str, list[Question]]:
    """Generate n four-query passages per condition, matched by group index."""
    if n < 0:
        raise ValueError("The number of passages cannot be negative")
    rng = random.Random(seed)
    if stale and rotate:
        raise ValueError("Use one counterfactual at a time")
    splits = {key: [] for key in _TEMPLATES}
    people = _draws(rng, BLIND_NAMES, n)
    real = _draws(rng, REAL_PLACES, n)
    nonce = _draws(rng, NONCE_PLACES, n)
    for _ in range(n):
        names, places, invented = next(people), next(real), next(nonce)
        # Statements 0 and 3 are the first and last location of person 0.
        # The other two facts can come before, between or after them.
        order = rng.sample(range(4), 4)
        if order.index(0) > order.index(3):
            order.reverse()
        queries = rng.sample(range(4), 4)
        for key, (first, update, query) in _TEMPLATES.items():
            labels = invented if key == "nonce" else places
            if rotate:
                labels = labels[1:] + labels[:1]
            facts = [first.format(names[i], labels[i]) for i in range(3)]
            facts.append(update.format(names[0], labels[3]))
            passage = " ".join(facts[i] for i in order if not (stale and i == 3))
            answers = (labels[0 if stale else 3], labels[1], labels[2], "unknown")
            families = ("revised", "stable", "stable", "unknown")
            for i in queries:
                splits[key].append(Question(passage, query.format(names[i]), (answers[i],), families[i]))
    return splits
