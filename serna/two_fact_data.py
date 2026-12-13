"""Paired counterfactuals for retrieving a car's location through its owner."""

from dataclasses import dataclass
import random

from .memory_challenge import BLIND_NAMES, NONCE_PLACES, REAL_PLACES
from .reading import NAMES, PLACES


@dataclass(frozen=True)
class Episode:
    ownership: tuple[str, ...]
    parking: tuple[str, ...]
    questions: tuple[str, ...]
    answers: tuple[str, ...]
    links: tuple[str, ...]  # Gold intermediate labels for training and auditing only.


COLORS = ("red", "blue", "green", "yellow", "black", "white", "orange", "purple",
          "brown", "gray", "pink", "silver")
NEW_COLORS = ("teal", "gold", "maroon", "navy", "violet", "beige", "tan", "coral",
              "ivory", "bronze", "olive", "cyan")
_RESERVED = {word.lower() for word in BLIND_NAMES + REAL_PLACES + NONCE_PLACES + COLORS + NEW_COLORS}
_STEMS = tuple(c + v for c in "bcdfghjklmnprstvwz" for v in "aeiou")
TRAIN_NAMES = tuple(sorted(set(NAMES) | {
    (stem + suffix).capitalize() for stem in _STEMS
    for suffix in ("n", "m", "ra", "lo", "da", "ly", "ten", "nis", "din", "son", "wen", "vik")
    if stem + suffix not in _RESERVED
}))
TRAIN_PLACES = tuple(sorted(set(PLACES) | {
    stem + suffix for stem in _STEMS
    for suffix in ("za", "ro", "et", "kam", "dal", "ton", "bay", "ford", "port", "ville", "shire")
    if stem + suffix not in _RESERVED
}))

_STANDARD = ("{name} owns the {color} car.", "{name} parked their car at the {place}.",
             "Where is the {color} car?")
_TRAIN_ALTERNATE = ("{name} is the owner of the {color} car.", "{name} left their car at the {place}.",
                    "Where can I find the {color} car?")
_REWORDED = ("{name} is the registered owner of the {color} car.",
             "{name} parked their vehicle at the {place}.", "Where did the {color} car end up?")
_REVERSED = ("The {color} car belongs to {name}.", "At the {place}, {name} parked their car.",
             _STANDARD[2])


def _rotate(values, step):
    return values[step:] + values[:step]


def episodes(n, seed, *, split="train", variant="current") -> list[Episode]:
    """Draw a fixed scenario per seed and index, then intervene without further sampling.

    Changing owners and parking sites uses opposite cycles. Together they
    preserve each car's location while changing every intermediate owner.
    """
    if n < 0:
        raise ValueError("The number of episodes cannot be negative")
    if split not in {"train", "standard", "nonce", "reworded", "new_colors", "reversed"}:
        raise ValueError(f"Unknown split {split!r}")
    if variant not in {"current", "rotate_owners", "rotate_places", "both", "reorder"}:
        raise ValueError(f"Unknown variant {variant!r}")
    rng = random.Random(seed)
    people = TRAIN_NAMES if split == "train" else BLIND_NAMES
    destinations = TRAIN_PLACES if split == "train" else NONCE_PLACES if split == "nonce" else REAL_PLACES
    palette = NEW_COLORS if split == "new_colors" else COLORS
    phrasing = {"reworded": _REWORDED, "reversed": _REVERSED}.get(split, _STANDARD)
    result = []
    for _ in range(n):
        names = rng.sample(people, 3)
        colors = rng.sample(palette, 4)
        pool = PLACES if split == "train" and rng.random() < .15 else destinations
        places = rng.sample(pool, 3)
        own, park, ask = phrasing
        if split == "train":
            own, park, ask = (alt if rng.random() < .25 else base
                              for base, alt in zip(_STANDARD, _TRAIN_ALTERNATE))
        ownership_order = rng.sample(range(3), 3)
        parking_order = rng.sample(range(3), 3)
        queries = rng.sample(colors, 4)
        step = rng.choice((-1, 1))

        owners = _rotate(names, step) if variant in {"rotate_owners", "both"} else names
        if variant in {"rotate_places", "both"}:
            places = _rotate(places, -step)
        if variant == "reorder":
            ownership_order = _rotate(ownership_order, step)
            parking_order = _rotate(parking_order, -step)

        by_color = dict(zip(colors[:3], owners))
        by_name = dict(zip(names, places))
        links = tuple(by_color.get(color, "unknown") for color in queries)
        result.append(Episode(
            ownership=tuple(own.format(name=owners[i], color=colors[i]) for i in ownership_order),
            parking=tuple(park.format(name=names[i], place=places[i]) for i in parking_order),
            questions=tuple(ask.format(color=color) for color in queries),
            answers=tuple(by_name.get(name, "unknown") for name in links),
            links=links,
        ))
    return result
