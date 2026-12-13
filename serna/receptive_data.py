"""Matched, two-turn English comprehension examples.

The episode fields answer, foil and topic are for scoring only. Both members
of a pair have the same words, follow-up and question. Solving both requires
remembering how the people or things were related in the first turn.
"""
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Episode:
    facts: tuple[str, ...]
    question: str
    answer: str
    foil: str
    topic: str


TOPICS = ("roles", "reference", "ownership", "correction",
          "inference", "prediction", "spatial", "time")
_SPLITS = ("train", "validation", "test")
_NAMES = (
    "Amy Sam Leo Ella Zoe Ben Max Rio Evan Joy Tom Sue Mia Dan Pat Lily Theo Nina",
    "Eve Ana Gus Jay Rosa Hal Noah Gail Ash Ravi Meg Tess Jin Hugo Iris Luke Ray Kim",
    "Eva Tim Rob Vera Kit Tia Ian Bea Jill Emma Ali Mina Lou Ida Joe Lena Finn Ada",
)
_ITEMS = (
    "cup book key pen coin hat bag map ball bell kite ring",
    "mug tape spoon brush comb fork scarf belt jar card pot mask",
    "plate bowl bead sock stamp glove tray doll pin drum box watch",
)
_PLACES = (
    "park beach farm school library garden market shop museum pool",
    "lake bakery tower mall station hotel barn theater pier zoo",
    "hill bridge cafe gallery river castle bank dock mill pond",
)


def pair(split: str, index: int, seed: int = 7) -> tuple[Episode, Episode]:
    """Return a reversal pair, cycling through all topics before repeating.

    Within each block of four pairs per topic, both question polarities
    occur with both variants of the scene, including changes vs confirmations.
    Neither lexical identity nor the ordering of the two episodes is a label.
    """
    if split not in _SPLITS or type(index) is not int or index < 0 or type(seed) is not int:
        raise ValueError("Expected train, validation or test, a nonnegative index and integer seed")
    s = _SPLITS.index(split)
    step, slot = divmod(index, len(TOPICS))
    topic = TOPICS[slot]
    block, offset = divmod(step, 4)
    rng = random.Random(f"receptive:{split}:{seed}:{topic}:{block}")
    variant, target = divmod(rng.sample(range(4), 4)[offset], 2)
    rng = random.Random(f"receptive:{split}:{seed}:{index}")
    names = rng.sample(_NAMES[s].split(), 2)
    x, y = rng.sample(_ITEMS[s].split(), 2)
    place, other = rng.sample(_PLACES[s].split(), 2)

    # A and B are replaced in the first turn alone. The index of the
    # correct participant is derived from the event and question together.
    labels = names
    correct = target
    if topic == "roles":
        verb = ("helped", "guided", "rescued")[s]
        first = ("{A} " + verb + " {B}.", "{B} was " + verb + " by {A}.")[variant]
        second = (f"It happened at the {place}.", f"They were at the {place}.",
                  f"This took place near the {place}.")[s]
        question = (("Who gave help?", "Who got help?"),
                    ("Who was the guide?", "Who had a guide?"),
                    ("Who came to the rescue?", "Who was saved?"))[s][target]

    elif topic == "reference":
        line = (f"I found your {x}.", f"I fixed your {x}.", f"I brought your {x}.")[s]
        first = (('{A} told {B}, "' + line + '"', 'To {B}, {A} said, "' + line + '"'),
                 ('"' + line[:-1] + '," {A} said to {B}.', '"Hey {B}, ' + line[:-1] + '," said {A}.'),
                 ('{A} turned to {B} and said, "' + line + '"', 'Facing {B}, {A} said, "' + line + '"'))[s][variant]
        second = (f"They looked at the {x}.", f"The {x} was on the desk.",
                  f"Both could see the {x}.")[s]
        word = ("I", "your")[target]
        question = (f'Who does "{word}" refer to?', f'Who is meant by "{word}"?',
                    f'Which person does "{word}" stand for?')[s]

    elif topic == "ownership":
        first = (f"{{A}} owns the {x}. {{B}} owns the {y}.",
                 f"The {x} belongs to {{A}} and the {y} to {{B}}.",
                 f"The {x} is {{A}}'s. The {y} is {{B}}'s.")[s]
        second = (("They kept their things.", "They traded them."),
                  ("They decided against a trade.", "They made a trade."),
                  ("Neither gave anything away.", "They swapped for good."))[s][variant]
        item = (x, y)[target]
        question = (f"Who owns the {item} now?", f"Who ended up owning the {item}?",
                    f"Whose {item} is it now?")[s]
        correct = target ^ variant

    elif topic == "correction":
        first = (f"{{A}} went to the {place}. {{B}} stayed home.",
                 f"{{A}} visited the {place}, but {{B}} stayed in.",
                 f"{{A}} left for the {place}. {{B}} remained at home.")[s]
        second = (("I checked. I got that right.", "I checked. I had the names backwards."),
                  ("That report was correct.", "Sorry, the two names were reversed."),
                  ("I can confirm that story.", "My mistake. Switch the two names."))[s][variant]
        question = ((f"Who really went to the {place}?", "Who actually stayed home?"),
                    (f"Who visited the {place}?", "Who stayed in?"),
                    (f"Who left for the {place}?", "Who remained at home?"))[s][target]
        correct = target ^ variant

    elif topic == "inference":
        first = ("{A} is on the bus. {B} is on the train.",
                 "{A} is in the car and {B} is in the van.",
                 "{A} is in the taxi. {B} is in the truck.")[s]
        p, q = (place, other) if not variant else (other, place)
        second = (f"The bus is at the {p}. The train is at the {q}.",
                  f"The car is by the {p} and the van by the {q}.",
                  f"The taxi is near the {p}. The truck is near the {q}.")[s]
        location = (place, other)[target]
        question = (f"Who is at the {location}?", f"Who is by the {location}?",
                    f"Who is near the {location}?")[s]
        correct = target ^ variant

    elif topic == "prediction":
        first = (f"{{A}} has the {x}. {{B}} has the {y}.",
                 f"{{A}} picked the {x} and {{B}} picked the {y}.",
                 f"{{A}} drew the {x}. {{B}} drew the {y}.")[s]
        item = (x, y)[variant]
        second = (f"Whoever has the {item} goes first. The other goes last.",
                  f"Whoever chose the {item} will sing. The other will dance.",
                  f"The artist who drew the {item} will read. The other will write.")[s]
        question = (("Who will go first?", "Who will go last?"),
                    ("Who will sing?", "Who will dance?"),
                    ("Who will read?", "Who will write?"))[s][target]
        correct = target ^ variant

    elif topic == "spatial":
        labels = (x, y)
        first = ("The {A} is left of the {B}.", "The {A} sits above the {B}.",
                 "The {A} lies in front of the {B}.")[s]
        second = (("Neither moved.", "They switched places."),
                  ("Both stayed put.", "I swapped their positions."),
                  ("They are still in place.", "I put each where the other was."))[s][variant]
        question = (("What is on the left now?", "What is on the right now?"),
                    ("Which is higher now?", "Which is lower now?"),
                    ("What is in front now?", "What is behind the other now?"))[s][target]
        correct = target ^ variant

    else:  # time
        first = ("{A} arrived before noon. {B} arrived after noon.",
                 "{A} came before sunset and {B} came after sunset.",
                 "{A} got there before dawn. {B} got there after dawn.")[s]
        event = (("game", "show"), ("party", "concert"), ("race", "hike"))[s][variant]
        second = (f"The {event} started at noon.", f"The {event} began at sunset.",
                  f"The {event} kicked off at dawn.")[s]
        question = ((f"Who was early for the {event}?", f"Who was late for the {event}?"),
                    (f"Who came before the {event} began?", f"Who missed the start of the {event}?"),
                    (f"Who got there ahead of the {event}?", f"Who arrived too late for the start of the {event}?"))[s][target]

    def render(a, b):
        # Byte-level BPE encodes a name differently at the start of a
        # string or just after a quote. Give both mentions a space boundary.
        facts = ("Listen. " + first.format(A=a, B=b), second)
        return Episode(facts, question, (a, b)[correct], (b, a)[correct], topic)

    a, b = labels
    return render(a, b), render(b, a)
