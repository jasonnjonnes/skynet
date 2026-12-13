"""Short English lessons. Each split owns its names, props, places and phrasing.

The choices are for grading. A teacher should hold back the answer and
explanation until the learner has made a prediction.
"""
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Lesson:
    topic: str
    passage: str
    question: str
    answer: str
    explanation: str
    choices: tuple[str, ...]


_SPLITS = ("train", "validation", "test")
_PEOPLE = (
    "Ben Rosa Leo Zoe Max Emma Sam Lily Ravi Jin Tom Nina Ana Finn Theo Sara Kit Lucy Mia Jay",
    "Eva Hugo Nia Arun Luis Edie Tara Gus Omar Maya Remy Tess Joel Inez Asha Axel Erik Kira",
    "Ada Noah Bea Ivan Lia Ezra Cleo Juan Suki Hank Vera Arlo Pia Tia Seth Jade Nico Nell",
)
_PROPS = (
    "cup hat pen bag book drum ring coin ball scarf kite bell key map",
    "plate jar comb spoon sock watch card shoe brush mug belt mask",
    "bowl fork vase stamp mirror glove bead doll pin tray pot ribbon",
)
_PLACES = (
    "park library school farm shop garden cafe market museum beach bridge station",
    "bakery pond tower barn hotel lake theater pool mill palace gallery zoo",
    "plaza dock stadium orchard church harbor factory fountain castle inn mall bank",
)
_SYNONYMS = (
    ("tiny", "small"), ("huge", "large"), ("costly", "expensive"),
    ("lovely", "beautiful"), ("odd", "unusual"), ("filthy", "dirty"),
    ("damp", "slightly wet"), ("fragile", "delicate"), ("ancient", "very old"),
    ("cheap", "inexpensive"), ("brand new", "unused"), ("broken", "damaged"),
)


def _join(rng, *sentences):
    return " ".join(rng.sample(sentences, len(sentences)))


def _either(rng):
    return bool(rng.getrandbits(1))


def _transfer(s, r, names, items, places):
    a,b,c,d = names
    x,y = items[:2]
    def hand(sender, recipient, thing):
        if _either(r):
            return (f"{sender} gave the {thing} to {recipient}.",
                    f"{sender} passed {recipient} the {thing}.",
                    f"{sender} handed the {thing} over to {recipient}.")[s]
        return (f"{recipient} got the {thing} from {sender}.",
                f"The {thing} was passed to {recipient} by {sender}.",
                f"{recipient} accepted the {thing} from {sender}.")[s]
    story = _join(r, hand(a,b,x), hand(c,d,y))
    if _either(r):
        q = (f"Who gave away the {x}?", f"Who passed on the {x}?",
             f"Who handed over the {x}?")[s]
        answer = a
    else:
        q = (f"Who got the {x}?", f"Who received the {x}?",
             f"Who ended up with the {x}?")[s]
        answer = b
    return story, q, answer, f"The {x} went from {a} to {b}.", names


def _dialogue(s, r, names, items, places):
    a,b,c,d = names
    x,y = items[:2]
    def exchange(asker, other, thing):
        return (f'"May I use the {thing}?" {asker} asked. "Sure," said {other}.',
                f'{asker} asked, "Can I borrow the {thing}?" {other} replied, "Yes."',
                f'"Could I take the {thing}?" asked {asker}. "Go ahead," {other} said.')[s]
    story = _join(r, exchange(a,b,x), exchange(c,d,y))
    if _either(r):
        q = (f"Who asked to use the {x}?", f"Who wanted to borrow the {x}?",
             f"Who asked for permission to take the {x}?")[s]
        answer = a
    else:
        q = (f"Who said yes about the {x}?", f"Who agreed to lend the {x}?",
             f"Who gave permission to take the {x}?")[s]
        answer = b
    return story, q, answer, f"{a} asked about the {x} and {b} agreed.", names


def _pronoun(s, r, names, items, places):
    a,b,c,d = names
    x = items[0]
    line = r.choice((f"I saved a {x} for you.", f"I think you lost the {x}.",
                     f"I can show you the {x}.", f"I brought you a {x}."))
    onlookers = (f'{c} and {d} were nearby.', f'{c} and {d} watched.',
                 f'{c} and {d} listened.')[s]
    speaker = (f'{a} told {b}, "{line}"',
               f'"{line[:-1]}," {a} said to {b}.',
               f'Turning to {b}, {a} said, "{line}"')[s]
    story = _join(r, onlookers, speaker)
    word, answer = r.choice((("I",a), ("you",b)))
    question = (f'Who does "{word}" refer to?', f'Who is meant by "{word}" here?',
                f'Which person does "{word}" stand for?')[s]
    return story, question, answer, f'{a} is speaking to {b}. So "{word}" means {answer}.', names


def _synonyms(s, r, names, items, places):
    # Each description modifies exactly one prop. Only use distinct concepts.
    x,y,z,w = items
    pairs = r.sample(_SYNONYMS, 4)
    a,b,c,d = [pair[0] for pair in pairs]
    story = (f"The {a} {x} lay by the {b} {y}. Nearby were the {c} {z} and the {d} {w}.",
             f"{names[0]} saw the {a} {x} and the {b} {y}. Then came the {c} {z} and the {d} {w}.",
             f"The {a} {x} sat beside the {b} {y}. {names[0]} held the {c} {z} and the {d} {w}.")[s]
    i = r.randrange(4)
    source, target = pairs[i]
    q = (f"Which item was {target}?", f"Which object was described as {target}?",
         f"Which thing could also be called {target}?")[s]
    return story, q, items[i], f'Here "{source}" means "{target}". It describes the {items[i]}.', items


def _spatial(s, r, names, items, places):
    # Each adjacent pair can be stated from either direction.
    def compare(left, right):
        a, side, b = r.choice(((left,"left",right),(right,"right",left)))
        return (f"The {a} is to the {side} of the {b}.",
                f"The {a} sits on the {side} of the {b}.",
                f"The {a} lies just to the {side} of the {b}.")[s]
    facts = [compare(a,b) for a,b in zip(items, items[1:])]
    story = _join(r, *facts)
    side, ordered = r.choice((("left",items),("right",items[::-1])))
    i = r.randrange(2)
    place = ("first", "second")[i]
    q = (f"Which item is {place} from the {side}?",
         f"Counting from the {side}, what comes {place}?",
         f"From the {side}, which object is {place} in line?")[s]
    explain = f"From the {side} the order is {', '.join(ordered)}."
    return story, q, ordered[i], explain, items


def _temporal(s, r, names, items, places):
    a,b,c,d = places
    who = names[0]
    story = (f"{who} went from the {a} to the {b}. After the {b} came the {c}, then the {d}.",
             f"{who} visited the {a} and then the {b}. Before reaching the {d}, {who} stopped at the {c}.",
             f"{who} started at the {a} and finished at the {d}. In between came the {b}, then the {c}.")[s]
    delta = r.choice((-1, 1))
    i = r.randrange(1,4) if delta == -1 else r.randrange(3)
    when = "before" if delta == -1 else "after"
    q = (f"Where was {who} just {when} the {places[i]}?",
         f"Which stop came right {when} the {places[i]}?",
         f"What place did {who} visit immediately {when} the {places[i]}?")[s]
    return story, q, places[i+delta], f"The stops in order were {a}, {b}, {c} and {d}.", places


def _negation(s, r, names, items, places):
    a,b,c,d = names
    x,y = places[:2]
    yes = _either(r)
    def visit(went, missed, place):
        if _either(r):
            return (f"{went} went to the {place}, but {missed} did not.",
                    f"{went} visited the {place} while {missed} skipped it.",
                    f"{went} stopped at the {place}, unlike {missed}.")[s]
        return (f"{missed} did not go to the {place}, but {went} did.",
                f"{missed} skipped the {place} while {went} visited it.",
                f"Unlike {missed}, {went} stopped at the {place}.")[s]
    story = _join(r, visit(a,b,x), visit(c,d,y))
    q = ((f"Who went to the {x}?", f"Who visited the {x}?", f"Who stopped at the {x}?") if yes
         else (f"Who did not go to the {x}?", f"Who skipped the {x}?", f"Who missed the {x} stop?"))[s]
    return story, q, a if yes else b, f"{a} went to the {x} and {b} did not.", names


def _quantity(s, r, names, items, places):
    # Transfer objects within a group and require a unique final ranking.
    unit = r.choice((("shells","buttons","marbles"),("plums","pebbles","pears"),
                     ("tickets","stickers","tokens"))[s])
    while True:
        start = r.sample(range(2,11),4)
        giver, receiver = r.sample(range(4), 2)
        amount = r.randint(2,min(5,start[giver]))
        end = start.copy()
        end[giver] -= amount
        end[receiver] += amount
        if len(set(end)) == 4:
            break
    a,b,c,d = names
    e,f,g,h = start
    move = f"{names[giver]} gave {amount} to {names[receiver]}."
    story = (f"{a} had {e} {unit}, {b} had {f}, {c} had {g} and {d} had {h}. {move}",
             f"{a} started with {e} {unit} and {b} with {f}. {c} had {g} and {d} had {h}. Then {move}",
             f"They counted their {unit}. {a} had {e}, {b} had {f}, {c} had {g} and {d} had {h}. Later {move}")[s]
    which, value = r.choice((("most", max(end)), ("fewest", min(end))))
    q = (f"Who has the {which} {unit} now?", f"Who finished with the {which} {unit}?",
         f"After the gift, who had the {which} {unit}?")[s]
    counts = ", ".join(f"{who} has {n}" for who,n in zip(names,end,strict=True))
    return story, q, names[end.index(value)], f"After the change, {counts}.", names


def _science(s, r, names, items, places):
    # Independent melting points keep the hottest sample from always winning.
    limits = r.sample(range(32, 59), 4)
    hotter = _either(r)
    temps = [limit + (1 if (i == 0) == hotter else -1) * r.randint(1, 5)
             for i,limit in enumerate(limits)]
    phrase = ("Each wax sample melts above its own limit.",
              "The solids turn to liquid above their limits.",
              "Each solid melts if heated past its limit.")[s]
    data = [f"{name}'s reached {t} C (limit {limit} C)."
            for name,t,limit in zip(names,temps,limits,strict=True)]
    story = f"{phrase} {_join(r, *data)}"
    state = "melted" if hotter else "stayed solid"
    q = (f"Whose sample {state}?", f"Which student's sample {state}?",
         f"Who had the one sample that {state}?")[s]
    why = f"{names[0]}'s sample reached {temps[0]} C, {'above' if hotter else 'below'} its limit of {limits[0]} C."
    return story, q, names[0], why, names


_TOPICS = (_transfer, _dialogue, _pronoun, _synonyms, _spatial, _temporal,
           _negation, _quantity, _science)


def lessons(split: str, seed: int, n: int) -> list[Lesson]:
    """Generate an individually shuffled topic cycle and independent answer positions."""
    if split not in _SPLITS or type(seed) is not int or type(n) is not int or n < 0:
        raise ValueError("Expected train, validation or test, integer seed and nonnegative count")
    s = _SPLITS.index(split)
    r = random.Random(f"school:{split}:{seed}")
    pools = tuple(group[s].split() for group in (_PEOPLE, _PROPS, _PLACES))
    seen, rows = set(), []
    while len(rows) < n:
        for topic in r.sample(_TOPICS, len(_TOPICS)):
            if len(rows) == n:
                break
            for _ in range(1000):
                names, items, places = (r.sample(pool,4) for pool in pools)
                passage, question, answer, why, choices = topic(s,r,names,items,places)
                key = passage, question
                if key not in seen:
                    break
            else:
                raise ValueError("Exhausted unique lessons for this topic")
            seen.add(key)
            rows.append(Lesson(topic.__name__[1:], passage, question, answer, why,
                               tuple(r.sample(choices, len(choices)))))
    return rows
