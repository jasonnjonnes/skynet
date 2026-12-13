"""Summarize the matched regional feedback trial without retraining or GPU use."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean


def paired_range(deltas, *, block=8, draws=5000, seed=439):
    """Average seeds first, then resample entire within-domain shuffle groups."""
    if not deltas or not deltas[0] or len(deltas[0]) % block:
        raise ValueError("Expected complete within-domain groups")
    rows = [mean(x) for x in zip(*deltas, strict=True)]
    groups = [mean(rows[i:i+block]) for i in range(0, len(rows), block)]
    rng = random.Random(seed)
    samples = sorted(mean(rng.choices(groups, k=len(groups))) for _ in range(draws))
    return dict(mean=mean(rows), low=samples[int(.025*draws)], high=samples[draws-1-int(.025*draws)])


def compare(left, right):
    return [x-y for x, y in zip(left["losses"], right["losses"], strict=True)]


def summarize(report):
    out = {}
    for domain in ("dialogue", "stories"):
        arms = {}
        for trial in report["trials"]:
            scores = arms.setdefault(trial["arm"], {})
            if trial["seed"] in scores:
                raise ValueError("Duplicate trial seed")
            scores[trial["seed"]] = trial["scores"][domain]
        if arms["bank"].keys() != arms["cosine"].keys():
            raise ValueError("Incomplete pairing")
        result = dict(bank_minus_cosine=paired_range([
            compare(r["correct"], arms["cosine"][seed]["correct"]) for seed, r in arms["bank"].items()]))
        for name, rows in arms.items():
            deltas = {k: paired_range([compare(r[k], r["correct"]) for r in rows.values()])
                      for k in ("shuffle_pred", "shuffle_sub", "shuffle_both", "zero_both")}
            result[name] = dict(seeds=sorted(rows), nll=mean(r["correct"]["nll"] for r in rows.values()),
                                accuracy=mean(r["correct"]["accuracy"] for r in rows.values()),
                                change_from_correct=deltas)
        out[domain] = result
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(json.loads(args.report.read_text())), indent=2, allow_nan=False))
