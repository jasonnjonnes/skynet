"""Training conversations for learning which earlier words to recall."""
import random

from .receptive_data import _NAMES


_PEOPLE = _NAMES[0].split()
_OBJECTS = "pencil shirt scarf lamp basket drum blanket spoon bowl coin notebook camera towel radio".split()
_COLORS = "red green silver purple white orange blue yellow black pink".split()
_VERBS = "helped called thanked followed greeted visited hugged invited warned encouraged surprised noticed".split()
_INTRO = ("", "", "Yesterday, ", "At lunch, ", "Earlier today, ", "As I recall, ",
          "After the meeting, ", "In our story, ")
_ASIDES = ("It was sunny outside.", "The room was quiet.", "We heard music nearby.",
           "The clock struck three.", "A train passed in the distance.", "It was getting late.",
           "We took a break.", "The doors were open.")


def _people(rng, n):
    if rng.random() < .55:
        return rng.sample(_PEOPLE, n)
    # Invent pronounceable names independently of the event and its roles.
    people = []
    while len(people) < n:
        name = "".join(rng.choice("bcdfghjklmnprstvz") + rng.choice("aeiou")
                       for _ in range(rng.choice((2, 3))))
        if rng.random() < .4:
            name += rng.choice("lnrs")
        name = name.capitalize()
        if name not in people:
            people.append(name)
    return people


def _event(rng):
    actor, recipient = _people(rng, 2)
    verb = rng.choice(_VERBS)
    fact = rng.choice((f"{actor} {verb} {recipient}.", f"{recipient} was {verb} by {actor}."))
    if rng.random() < .5:
        question = rng.choice((f"Who {verb}?", f"Which person {verb}?",
                               f"Who {verb} {recipient}?", f"Who was it that {verb}?"))
        return fact, question, actor
    question = rng.choice((f"Who was {verb}?", f"Which person was {verb}?",
                           f"Who did {actor} {verb[:-2]}?" if verb in ("helped", "followed", "called")
                           else f"Who was it that was {verb}?"))
    return fact, question, recipient


def _ownership(rng, *, missing=False):
    n = 3 if rng.random() < .25 else 2
    people = _people(rng, n)
    objects = rng.sample(_OBJECTS, n + 1)
    form = rng.choice(("{} owns the {}.", "{} has the {}.", "The {1} belongs to {0}.",
                       "{} brought the {}."))
    fact = " ".join(form.format(name, obj) for name, obj in zip(people, objects[:n]))
    i = n if missing else rng.randrange(n)
    obj = objects[i]
    if "brought" in form:
        question = f"Who brought the {obj}?"
    elif "has" in form:
        question = rng.choice((f"Who has the {obj}?", f"Which person has the {obj}?"))
    else:
        question = rng.choice((f"Who owns the {obj}?", f"Who does the {obj} belong to?",
                               f"Whose {obj} is it?"))
    return fact, question, None if missing else people[i]


def _ordinary(rng):
    one, two = rng.sample(_OBJECTS, 2)
    color, other = rng.sample(_COLORS, 2)
    chosen = rng.randrange(2)
    return rng.choice((
        (f"I packed the {one} and left the {two} behind.", "What did I pack?", one),
        (f"I saw the {one} but bought the {two}.", "What did I buy?", two),
        (f"I painted the {one} {color} and the {two} {other}.",
         f"What color did I paint the {(one, two)[chosen]}?", (color, other)[chosen]),
        (f"I left the {one} in the kitchen and the {two} in the bedroom.",
         f"Which room did I leave the {(one, two)[chosen]} in?", ("kitchen", "bedroom")[chosen]),
        (f"My favorite color is {color}.", "What is my favorite color?", color),
        (f"I found a {one} under the bench.", "What did I find?", one),
    ))


def sample(rng: random.Random) -> tuple[tuple[str, ...], str | None]:
    """Return incoming turns and a separate teacher label. None leaves the reply to the LM."""
    draw = rng.random()
    if draw < .05:
        return (rng.choice(("Can you tell me a joke?", "How are you doing today?",
                            "What makes the sky blue?", "How does a bicycle work?",
                            "What should we have for lunch?", "Can you help me plan a trip?")),), None
    if draw < .10:
        fact, question, answer = _ownership(rng, missing=True)
    else:
        task = rng.choices((_event, _ownership, _ordinary), weights=(45, 35, 20))[0]
        fact, question, answer = task(rng)
        if draw < .15:
            question = rng.choice(("Why does it rain?", "What should I cook tonight?",
                                   "How do plants grow?", "How many days are in a week?"))
            answer = None
    intro = rng.choice(_INTRO)
    if fact.startswith("My favorite"):
        intro = ""
    if intro and fact.startswith("The "):
        fact = fact[0].lower() + fact[1:]
    messages = [intro + fact]
    before, between, extra = rng.sample(_ASIDES, 3)
    if rng.random() < .2:
        messages.insert(0, before)
    if rng.random() < .65:
        messages.append(between)
        if rng.random() < .1:
            messages.append(extra)
    messages.append(question)
    return tuple(messages), answer
