"""Short reading tasks with unseen passages and balanced role swaps."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import random
import re

import torch


NAMES = ("Ben", "Tom", "Sam", "Jack", "Tim", "Max", "Emma", "Lily", "Mia", "Lucy", "Anna", "Sally")
PLACES = ("kitchen", "garden", "park", "library", "bedroom", "school", "shop", "hall", "yard", "bathroom")
OBJECTS = ("book", "ball", "cup", "apple", "hat", "bag", "box", "pen", "cake", "flower", "rock", "toy")
FAMILIES = ("location", "recipient", "latest_location")


@dataclass(frozen=True)
class Question:
    passage: str
    question: str
    answers: tuple[str, ...]
    family: str = "squad"
    pair: int | None = None

    @property
    def prompt(self):
        return f"Question: {self.question}\nPassage: {self.passage}\nAnswer:"


def _swap_pair(rng, family, index, *, paraphrase):
    person, other, distractor = rng.sample(NAMES, 3)
    left, right, third = rng.sample(PLACES, 3)
    item, unrelated = rng.sample(OBJECTS, 2)
    distract_first = rng.choice((True, False))

    if family == "recipient":
        questions = (f"Who was given the {item}?", f"Who ended up with the {item}?") if paraphrase else (
            f"Who got the {item}?", f"Who received the {item}?", f"Who did the {item} go to?",
        )
        unrelated_fact = f"{distractor} kept a {unrelated}."
        verb = rng.choice(("handed", "passed")) if paraphrase else rng.choice(("gave", "handed", "sent"))
        statements = (f"{person} {verb} the {item} to {other}.", f"{other} {verb} the {item} to {person}.")
        answers = (other, person)
        signature = family, tuple(sorted((person, other))), item
    elif family == "location":
        questions = (f"Which place did {person} go to?", f"Where did {person} end up?") if paraphrase else (
            f"Where is {person}?", f"Where did {person} go?", f"Where can you find {person}?",
        )
        verb = rng.choice(("walked to", "went to", "headed to"))
        unrelated_fact = f"{distractor} is in the {third}."
        statements = (
            f"{person} {verb} the {left}. {other} {verb} the {right}.",
            f"{other} {verb} the {left}. {person} {verb} the {right}.",
        )
        answers = (left, right)
        signature = family, tuple(sorted((person, other))), tuple(sorted((left, right)))
    else:
        questions = (f"Where did {person} end up in the end?", f"Where could you find {person} now?") if paraphrase else (
            f"Where is {person} now?", f"Which place is {person} in now?", f"Where did {person} go last?",
        )
        verb = rng.choice(("went to", "walked to", "moved to"))
        unrelated_fact = f"{distractor} {verb} the {third}."
        statements = (
            f"{person} {verb} the {left}. Later, {person} {verb} the {right}.",
            f"{person} {verb} the {right}. Later, {person} {verb} the {left}.",
        )
        answers = (right, left)
        signature = family, person, tuple(sorted((left, right)))

    question = rng.choice(questions)
    return signature, tuple(
        Question(f"{unrelated_fact} {text}" if distract_first else f"{text} {unrelated_fact}",
                 question, (answer,), family, index)
        for text, answer in zip(statements, answers)
    )


def paired_curriculum(seed, pairs=48, training_pairs=3600):
    evaluation_rng = random.Random(seed)
    train_rng = random.Random(seed + 1)
    withheld = set()
    evaluation = []
    for index in range(pairs):
        family = FAMILIES[index % len(FAMILIES)]
        signature, examples = _swap_pair(evaluation_rng, family, index, paraphrase=index % 2 == 0)
        while signature in withheld:
            signature, examples = _swap_pair(evaluation_rng, family, index, paraphrase=index % 2 == 0)
        withheld.add(signature)
        evaluation.extend(examples)
    training = []
    for index in range(training_pairs):
        family = FAMILIES[index % len(FAMILIES)]
        signature, examples = _swap_pair(train_rng, family, index, paraphrase=False)
        while signature in withheld:
            signature, examples = _swap_pair(train_rng, family, index, paraphrase=False)
        training.extend(examples)
    return training, evaluation


def squad_questions(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))["data"]
    for article in data:
        for paragraph in article["paragraphs"]:
            for record in paragraph["qas"]:
                answers = tuple(dict.fromkeys(item["text"].strip() for item in record["answers"] if item["text"].strip()))
                if answers:
                    yield Question(" ".join(paragraph["context"].split()), record["question"].strip(), answers)


def reading_questions(path):
    if path.suffix.lower() != ".jsonl":
        yield from squad_questions(path)
        return
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                yield Question(row["passage"], row["question"], tuple(row["answers"]), row["family"])


def encoded_questions(questions, tokenizer, *, length, limit):
    bos = tokenizer.token_to_id("<bos>")
    eos = tokenizer.token_to_id("<eos>")
    encoded = []
    for item in questions:
        prefix = [bos] + tokenizer.encode(item.prompt, add_special_tokens=False).ids
        answers = [tokenizer.encode(" " + answer, add_special_tokens=False).ids for answer in item.answers]
        shortest = min(answers, key=len)
        if 0 < len(shortest) <= 12 and len(prefix) + len(shortest) <= length:
            encoded.append((item, prefix, shortest + [eos]))
        if len(encoded) == limit:
            break
    return encoded


def question_batch(records, pad, device):
    window = max(len(prefix) + len(answer) - 1 for _, prefix, answer in records)
    inputs, targets = [], []
    for _, prefix, answer in records:
        padding = [pad] * (window - len(prefix) - len(answer) + 1)
        inputs.append(prefix + answer[:-1] + padding)
        targets.append([pad] * (len(prefix) - 1) + answer + padding)
    return torch.tensor(inputs, device=device), torch.tensor(targets, device=device)


def _normalize(text):
    text = "".join(character for character in text.lower() if character not in r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~""")
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def score_answers(records, guesses):
    if len(records) != len(guesses):
        raise ValueError("The number of generated answers differs from the number of reading questions.")
    groups = defaultdict(list)
    pairs = defaultdict(list)
    examples = []
    for (item, _, _), guess in zip(records, guesses):
        actual = _normalize(guess)
        references = [_normalize(answer) for answer in item.answers]
        correct = actual in references
        f1 = max((2 * sum((Counter(actual) & Counter(ref)).values()) / max(len(actual) + len(ref), 1)
                  for ref in references), default=0.0)
        groups[item.family].append((correct, f1))
        if item.pair is not None:
            pairs[item.pair].append(correct)
        examples.append({"passage": item.passage, "question": item.question, "expected": item.answers,
                         "generated": guess, "correct": correct, "family": item.family, "pair": item.pair})
    scores = {family: {"questions": len(results), "exact": sum(hit for hit, _ in results) / len(results),
                       "f1": sum(f1 for _, f1 in results) / len(results)} for family, results in groups.items()}
    if pairs:
        scores["paired"] = {"pairs": len(pairs), "both_correct": sum(all(hits) for hits in pairs.values()) / len(pairs)}
    return {"scores": scores, "examples": examples}
