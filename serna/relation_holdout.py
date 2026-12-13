"""Blind evaluation of two-person relationships. This module has no train split.

Adjacent pairs (2k, 2k+1) ask complementary questions about the same two
histories. Start fresh for every episode. The four rankings together make
one scene. A fixed name, a fixed mention position or ignoring the question
cannot solve a scene. Only facts and the question belong in the input.
"""
import random

from .receptive_data import Episode


TOPICS = ("active", "passive", "owner_first", "item_first")

# Each answer is a single token including its leading space in checkpoint
# 7152. Names and question templates are disjoint between the two panels.
_NAMES = {
    "validation": ("Jane", "Sara", "Bob", "Timmy"),
    "test": ("John", "Anna", "Jack", "Lucy"),
}
_ACTIONS = {
    "validation": (
        ("followed", "Who did the following?", "Who was followed?"),
        ("called", "Who made the call?", "Who got the call?"),
    ),
    "test": (
        ("hugged", "Who gave the hug?", "Who received the hug?"),
        ("thanked", "Who said thanks?", "Who was thanked?"),
    ),
}
_THINGS = {
    "validation": (("bike", "sled"), ("rabbit", "fish")),
    "test": (("dog", "cat"), ("boat", "truck")),
}
_ASIDES = {
    "validation": (
        "The day was sunny.", "A bird flew past.", "The wind died down.",
        "It was almost dark.",
    ),
    "test": (
        "The sky was blue.", "It was a warm day.", "A light rain started.",
        "The trees were still.",
    ),
}


def pair(split: str, index: int, seed: int = 7) -> tuple[Episode, Episode]:
    """Return one question with two reversed histories, balanced in blocks of 32."""
    if (split not in ("validation", "test") or type(index) is not int
            or index < 0 or type(seed) is not int):
        raise ValueError("Expected validation or test, a nonnegative index and integer seed")

    scene, target = divmod(index, 2)
    block, offset = divmod(scene, 16)
    variant, construction = divmod(offset, len(TOPICS))
    topic = TOPICS[construction]
    rng = random.Random(f"holdout:{split}:{seed}:{block}:{topic}")
    # Each name occupies both positions equally within each construction.
    names = rng.sample(_NAMES[split], 4)
    a, b = names[variant], names[(variant + 1) % 4]
    aside = rng.sample(_ASIDES[split], 4)[variant]
    kind, reverse = divmod(variant, 2)

    if topic in ("active", "passive"):
        verb, agent, patient = _ACTIONS[split][kind]
        question = (agent, patient)[target]
        if split == "validation":
            when, where = "Yesterday", "after lunch"
        else:
            when, where = "One day", "outside"
        action = "{a} " + verb + " {b}" if topic == "active" else "{b} was " + verb + " by {a}"
        template = f"{when} {action} {where}."
    else:
        # Both items appear in either position across the four scenes.
        x, y = _THINGS[split][kind][::-1] if reverse else _THINGS[split][kind]
        item = (x, y)[target]
        if split == "validation":
            question = f"Who is the owner of the {item}?"
            if topic == "owner_first":
                template = f"Here {{a}} has a pet {x} and {{b}} has a pet {y}." if kind else (
                    f"Here {{a}} has a new {x} and {{b}} has a new {y}.")
            else:
                template = f"The {y} belongs to {{b}} and the {x} belongs to {{a}} alone."
        else:
            question = f"Who does the {item} belong to?"
            if topic == "owner_first":
                template = f"My friend {{a}} owns a {x} and my friend {{b}} owns a {y}."
            else:
                template = f"The {y} is owned by {{b}} and the {x} is owned by {{a}} alone."

    def render(first, second):
        facts = (template.format(a=first, b=second), aside)
        answer, foil = (first, second) if target == 0 else (second, first)
        return Episode(facts, question, answer, foil, topic)

    return render(a, b), render(b, a)
