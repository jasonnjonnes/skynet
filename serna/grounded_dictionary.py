"""Symbolic controls for the first language of an existing grounded trial.

One method translates each symbol independently and infers a fixed permutation
from observed complete commands. The other requires an exact utterance match.
Both use discrete word boundaries and demonstrated sensor values directly.
"""
from argparse import ArgumentParser
from itertools import permutations
import json
from pathlib import Path
from statistics import mean

from .grounded_world import course


class Dictionary:
    """Learn word meanings from singletons, never from test input frequencies."""

    def __init__(self):
        self.meanings = {}
        self.orders = tuple(permutations(range(3)))

    def _translate(self, text):
        if any(token not in self.meanings for token in text):
            return None
        # Strip the singleton's padding. The object and action inventories
        # overlap numerically, so one example might permit multiple orders.
        return tuple(next(x for x in self.meanings[token] if x >= 0) for token in text)

    def observe(self, text, event):
        if text[1:] == (-1, -1):
            self.meanings[text[0]] = event
            return
        translated = self._translate(text)
        if translated is not None:
            self.orders = tuple(order for order in self.orders
                                if tuple(translated[i] for i in order) == event)

    def predict(self, text):
        if text[1:] == (-1, -1):
            return self.meanings.get(text[0])
        if len(self.orders) != 1:
            return None
        translated = self._translate(text)
        if translated is None:
            return None
        return tuple(translated[i] for i in self.orders[0])


class Lookup:
    """Memorize whole utterances, including labeled singletons."""

    def __init__(self):
        self.rows = {}

    def observe(self, text, event):
        self.rows[text] = event

    def predict(self, text):
        return self.rows.get(text)


def _responses(model, panel):
    return [model.predict(tuple(row)) for row in panel.text.tolist()]


def _metrics(words, commands, exam):
    def matches(predictions, panel):
        return [p == tuple(y) for p,y in zip(predictions, panel.event.tolist(), strict=True)]
    correct = matches(commands, exam.commands)
    return dict(vocab=mean(matches(words, exam.words)), command=mean(correct),
                pair=mean(a and b for a,b in zip(correct[::2], correct[1::2], strict=True)),
                abstain=mean(p is None for p in commands))


def trial(exam, budgets):
    """Resolve hypotheses from each prefix and lock guesses before grading."""
    dictionary = Dictionary()
    arms = dict(dictionary=dictionary, lookup=Lookup())
    forecasts = {name: [] for name in arms}
    count, previous, resolved = [], 0, None
    for budget in budgets:
        if budget > len(exam.study.text):
            raise ValueError("Requested more observations than exist")
        for index in range(previous, budget):
            x = tuple(exam.study.text[index].tolist())
            y = tuple(exam.study.event[index].tolist())
            for model in arms.values():
                model.observe(x, y)
            if resolved is None and len(dictionary.orders) == 1:
                resolved = index + 1
        previous = budget
        count.append(len(dictionary.orders))
        for name, model in arms.items():
            forecasts[name].append((_responses(model, exam.words),
                                    _responses(model, exam.commands)))
    scores = {name: [_metrics(words, commands, exam) for words,commands in rows]
              for name,rows in forecasts.items()}
    return scores, dict(orders_remaining=count, first_unique_order_at=resolved)


def compare(folder):
    """Use the neural trial's exact seeds and budgets without modifying its files."""
    plan = json.loads((Path(folder) / "plan.json").read_text())
    seeds, budgets = plan["seeds"], plan["budgets"]
    if (not seeds or any(type(i) is not int for i in seeds) or len(set(seeds)) != len(seeds)
            or not budgets or any(type(n) is not int or n < 0 for n in budgets)
            or any(a >= b for a,b in zip(budgets, budgets[1:]))):
        raise ValueError("Invalid seeds or observation budgets")
    scores, diagnostics = zip(*(trial(course(seed, 0), budgets) for seed in seeds), strict=True)
    result = {}
    for name in scores[0]:
        metrics = {}
        for key in scores[0][name][0]:
            values = [[step[key] for step in row[name]] for row in scores]
            metrics[key] = dict(mean=[mean(col) for col in zip(*values, strict=True)], by_seed=values)
        result[name] = dict(first=metrics)
    return dict(seeds=seeds, budgets=budgets, arms=result, diagnostics=diagnostics)


def run(folder):
    result = compare(folder)
    with (Path(folder) / "dictionary.json").open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    for name, arm in result["arms"].items():
        print(name, {k: v["mean"] for k,v in arm["first"].items()})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("trial", type=Path)
    run(cli.parse_args().trial)
