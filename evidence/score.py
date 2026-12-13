"""Rescore the published decisions with Python 3.10+ and its standard library."""
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path


def score(filename, seeds, panels, methods, is_rule):
    expected = set(product(seeds, panels, range(6), range(6))) if is_rule else set(
        product(seeds, panels, range(128)))
    hits = defaultdict(Counter)
    with Path(__file__).with_name(filename).open(encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            seed = int(row["seed"])
            if is_rule:
                panel = int(row["examples"])
                key = (seed, panel, int(row["stream"]), int(row["lesson"]))
            else:
                panel = row["study"]
                key = (seed, panel, int(row["item"]))
            if key not in expected:
                raise ValueError(f"Invalid or duplicate row {key}")
            expected.remove(key)
            target = row["target"]
            for name in methods:
                guess = row[name]
                if is_rule:
                    if len(guess) != 32 or len(target) != 32 or set(guess + target) - set("01"):
                        raise ValueError(f"Malformed rule decisions for {key}")
                    hits[panel, seed][name] += sum(a == b for a, b in zip(guess, target))
                else:
                    if any(len(t.split()) != 3 for t in (target, guess)):
                        raise ValueError(f"Malformed command for {key}")
                    hits[panel, seed][name] += int(guess == target)
    if expected:
        raise ValueError(f"Missing {len(expected)} rows from {filename}")
    size = len(seeds) * (6 * 6 * 32 if is_rule else 128)
    print(f"\n{filename}  {len(seeds)} seeds, {size} answers per condition")
    print("condition".ljust(12), *(name.rjust(14) for name in methods))
    for panel in panels:
        totals = [sum(hits[panel, s][m] for s in seeds) for m in methods]
        print(str(panel).ljust(12), *(f"{n:5} {n / size:7.2%}" for n in totals))
    if is_rule:
        for control in methods[1:]:
            wins = sum(hits[16, s]["writer"] > hits[16, s][control] for s in seeds)
            print(f"Writer ahead of {control} at 16 examples on {wins}/{len(seeds)} seeds")


if __name__ == "__main__":
    score("rules.csv", [421423, 421433, 421447, 421459, 421469, 421483, 421493, 421501],
          [0, 1, 2, 4, 8, 16], ["writer", "adam", "sgd", "correlation"], True)
    score("commands.csv", [76213, 76219, 76223, 76243],
          ["live", "restart", "after_l2", "all80"], ["writer", "adam", "sleep", "association"], False)
