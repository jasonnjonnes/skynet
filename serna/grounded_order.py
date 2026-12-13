"""How far can one get on demonstrations alone with a fixed-order grammar prior?"""
from argparse import ArgumentParser
from itertools import permutations
import json
from pathlib import Path
from statistics import mean

from .grounded_dictionary import _metrics, _responses
from .grounded_world import course


class ConsistentOrders:
    """Keep a separate word table for every still-consistent ordering."""

    def __init__(self):
        self.tables = {order:{} for order in permutations(range(3))}

    def observe(self, text, event):
        if min(text) < 0 or min(event) < 0:
            raise ValueError("Only whole commands can be demonstrated")
        # Event roles are observed after the utterance. Object and action
        # readings have separate identities, just as in the neural codebook.
        readings = ((event[0],-1,-1), (-1,event[1],-1), (event[2],-1,-1))
        for order,table in list(self.tables.items()):
            for pos,value in zip(order,readings,strict=True):
                if table.setdefault(text[pos],value) != value:
                    del self.tables[order]
                    break

    def predict(self, text):
        if len(self.tables) != 1:
            return None
        order, table = next(iter(self.tables.items()))
        if text[1:] == (-1,-1):
            return table.get(text[0])
        if any(w not in table for w in text):
            return None
        return tuple(max(table[text[pos]]) for pos in order)


def compare(seed, budgets):
    exam = course(seed,0)
    model = ConsistentOrders()
    locked = []
    count = 0
    resolved = None
    for x,y in zip(exam.study.text.tolist(),exam.study.event.tolist(),strict=True):
        if x[2] < 0:
            continue
        model.observe(tuple(x),tuple(y))
        count += 1
        if resolved is None and len(model.tables)==1:
            resolved = count
        if count in budgets:
            locked.append((_responses(model,exam.words),_responses(model,exam.commands)))
    return resolved, [_metrics(w,c,exam) for w,c in locked]


def run(trial):
    seeds = json.loads((trial/"plan.json").read_text())["seeds"]
    budgets = [100,200,300,400]
    resolved, rows = zip(*(compare(s,budgets) for s in seeds),strict=True)
    curves = {k:[mean(row[i][k] for row in rows) for i in range(len(budgets))]
              for k in rows[0][0]}
    result = dict(seeds=seeds,budgets=budgets,first_unique_order=resolved,by_seed=rows,mean=curves)
    with (trial/"demonstrations"/"dictionary.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(resolved,curves)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("trial",type=Path)
    run(cli.parse_args().trial)
