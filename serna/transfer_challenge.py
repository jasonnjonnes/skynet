"""Held-out synthetic worlds for two-fact transfer.

Property assignments, including those about ordinary materials, can be
fictional. Only the supplied facts count. Material properties carry over
through composition, never through proximity. A missing premise gives
"unknown". No training generator or model is used here.
"""
import random


_PANELS = ("materials", "nonce", "shipping", "reworded", "missing", "invalid")
_MATERIALS = (
    "wire rod pipe bolt ring chain plate cup bead disk".split(),
    "copper silver glass iron tin brass steel gold lead zinc".split(),
    "electricity heat sound light power energy force motion noise steam".split(),
)
_NONCE = (
    "vop lenk darp nesk wug fep zutt pavo miv kelpum".split(),
    "jovik natel perzo daxel mimor ruvin tazek bulor kovem silun".split(),
    "zevlo rupal neska pifor lunex bovik titam mevan xorel vahim".split(),
)
_SHIPPING = (
    "cook sailor captain medic diver guide clerk pilot guard steward".split(),
    "comet heron wren petrel kestrel daphne merlin robin swift raven".split(),
    "rice tea coffee flour salt wool sugar oil timber silk barley cotton".split(),
)


def _sample(rng, pool, count, fixed):
    if fixed:
        return [pool[0], *rng.sample(pool[1:], count - 1)]
    return rng.sample(pool, count)


def _templates(domain):
    if domain == "shipping":
        return ("The {s} sails on the {b}.", "The {b} {v} {x}.",
                "What does the {s}'s ship {v}?", ("deliver", "collect"), ("delivers", "collects"))
    if domain == "reworded":
        return ("{b} is what the {s} is made of.", "{x} is {v} by {b}.",
                "What is {v} by the {s}?", ("conducted", "reflected"), ("conducted", "reflected"))
    return ("A {s} is made of {b}.", "{b} {v} {x}.", "What does the {s} {v}?",
            ("conduct", "reflect"), ("conducts", "reflects"))


def _pair(domain, seed, index):
    # Match material worlds across wording and missing/invalid premise panels.
    rng = random.Random(f"{seed}/{index}")
    vocab = {"shipping": _SHIPPING, "nonce": _NONCE}.get(domain, _MATERIALS)
    subjects, bridges, values = [_sample(rng, pool, n, index == 0)
                                 for pool, n in zip(vocab, (3, 3, 6))]
    link, fact, ask, verbs, forms = _templates(domain)
    relation = rng.randrange(2) if index else 0
    # Two queries share a verb. Some also share a subject but ask for
    # different properties, so neither cue alone can resolve all three.
    requests = [(0, relation), (1, 1 - relation), (1 if index % 2 else 2, relation)]
    if index:
        rng.shuffle(requests)
    queries = [ask.format(s=subjects[i], v=verbs[j]) for i, j in requests]
    step = rng.choice((1, 2))
    rotations = (step, rng.choice((1, 2)))
    order = list(range(9))
    rng.shuffle(order)
    for changed in (False, True):
        mapping = [0, 1, 2]
        attributes = values[:]
        if changed and index % 2:
            # Change only the bridges. Preserve any absent property on the
            # first bridge while changing both of the other assignments.
            mapping = [0, 2, 1] if domain == "missing" else [(i + step) % 3 for i in mapping]
        elif changed:
            # Change only property bindings. Keep every value and every verb.
            attributes = [values[2 * ((i + rotations[j]) % 3) + j] for i in range(3) for j in range(2)]

        facts = []
        for i, s in enumerate(subjects):
            template = "A {s} is next to {b}." if domain == "invalid" and i == 0 else link
            b = bridges[mapping[i]]
            facts.append(template.format(s=s, b=b.capitalize() if domain in ("shipping", "reworded") else b))
        for i, b in enumerate(bridges):
            for j, verb in enumerate(forms):
                # Keep nine facts and two distinct properties per bridge.
                # The missing verb remains present on the other two bridges.
                if domain == "missing" and (i, j) == (0, relation):
                    verb = "absorbs"
                value = attributes[2 * i + j]
                subject = b if domain == "reworded" else b.capitalize()
                facts.append(fact.format(b=subject, v=verb, x=value.capitalize() if domain == "reworded" else value))

        answers, links = [], []
        for i, j in requests:
            bridge = mapping[i]
            invalid = domain == "invalid" and i == 0
            missing = domain == "missing" and (bridge, j) == (0, relation)
            links.append("unknown" if invalid else bridges[bridge])
            answers.append("unknown" if invalid or missing else attributes[2 * bridge + j])
        yield [facts[k] for k in order], list(queries), answers, links


def challenge(seed=92830, groups=8):
    """Return observations, questions and a separate evaluator key.

    Each panel contributes groups consecutive pairs. A pair changes one
    binding type while preserving sentence order, vocabulary and questions.
    Links identify valid intermediate entities even if the requested
    property is missing.
    """
    if not isinstance(groups, int) or groups < 1:
        raise ValueError("Expected a positive number of pairs per panel")
    observations, questions, key = [], [], []
    for domain in _PANELS:
        for index in range(groups):
            pair = len(key) // 2
            for facts, queries, answers, links in _pair(domain, seed, index):
                observations.append(facts)
                questions.append(queries)
                key.append(dict(domain=domain, pair=pair, answers=answers, links=links))
    return observations, questions, key
