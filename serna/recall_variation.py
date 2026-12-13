"""Additional train-only English practice with variable clause boundaries."""
from .recall_curriculum import _ASIDES, _INTRO, _OBJECTS, _people


_ACTIONS = (
    ("catch","caught","catching"), ("find","found","finding"), ("chase","chased","chasing"),
    ("visit","visited","visiting"), ("invite","invited","inviting"), ("call","called","calling"),
    ("follow","followed","following"), ("greet","greeted","greeting"), ("warn","warned","warning"),
    ("teach","taught","teaching"), ("push","pushed","pushing"), ("help","helped","helping"),
    ("lift","lifted","lifting"), ("thank","thanked","thanking"), ("stop","stopped","stopping"),
    ("see","saw","seeing"), ("hold","held","holding"), ("choose","chose","choosing"),
)
_NOUNS = _OBJECTS + ("apple photo vase chair desk suitcase truck boat sock piano flute "
                     "pillow bracelet poster boot crayon bottle necklace jacket").split()
_MOD = ("", "", "", "small ", "new ", "old ", "big ", "yellow ", "spare ", "blue ")
_SUFFIX = ("", "", " yesterday", " this morning", " after dinner", " in the hall",
           " before the game", " at the park", " again", " on Monday", " today")
_PREFIX = _INTRO + ("Today ", "Earlier ", "This afternoon ", "I heard that ",
                    "Someone said ", "Just now ", "Look. ", "Apparently ", "At home ", "So ")


def extra(rng):
    actor, other = _people(rng,2)
    pick = rng.choice
    target = rng.randrange(2)
    people = [actor,other]
    if rng.random()<.47:
        verb, past, gerund = pick(_ACTIONS)
        participle = {"saw":"seen","chose":"chosen"}.get(past,past)
        adverb = pick(("", "", "", "just ", "also ", "really "))
        sentence = pick((f"{actor} {adverb}{past} {other}",
                         f"{other} was {adverb}{participle} by {actor}"))
        question = pick((f"Who {past}?", f"Which one {past}?", f"Who {past} {other}?",
                         f"Who was {gerund}?", f"Who did the {gerund}?",
                         f"Which person did the {gerund}?", f"Who was the one who {past}?")
                        if target==0 else
                        (f"Who was {participle}?",f"Which one was {participle}?",
                         f"Who did {actor} {verb}?",f"Who got {participle}?",
                         f"Who was being {participle}?",f"Who was {participle} by {actor}?"))
    else:
        # Also coin nouns so the reader has to connect repeated mentions.
        items = (rng.sample(_NOUNS,2) if rng.random()<.55 else
                 [word.lower() for word in _people(rng,2)])
        form = pick(("{p} owns {x}", "{p} has {x}", "{x} belongs to {p}",
                     "{p} is the owner of {x}", "{x} is owned by {p}"))
        statements = [form.format(p=p, x=pick(("the ","the ","a "))+pick(_MOD)+word)
                      for p,word in zip(people,items)]
        sep = pick((" and ",", and ",", while "," but ",". ",". "))
        sentence = statements[0]+sep+statements[1]
        item = items[target]
        question = pick((f"Who has the {item}?", f"Who owns the {item}?",
                         f"Who does the {item} belong to?",f"Whose {item} is this?",
                         f"Who is the owner of the {item}?",f"Who is the {item} owned by?",
                         f"Which of them owns the {item}?",f"Which one has the {item}?"))
    first = pick(_PREFIX)+sentence+pick(_SUFFIX)+"."
    first = first[0].upper()+first[1:]
    messages = [first]
    if rng.random()<.18:
        messages.insert(0,pick(_ASIDES))
    if rng.random()<.75:
        messages.append(pick(_ASIDES))
    return (*messages,question), people[target]
