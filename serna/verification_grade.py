"""Grade locked verification decisions against fresh circuit outcomes."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import torch
from safetensors.torch import load_file

from .circuit_panels import pack, panels
from .circuit_score import bootstrap, summarize
from .circuit_world import BITS, FAMILIES
from .retention_probe import dump


CONDITIONS = ("clean", "noisy", "drift", "burst")
SEEDS = (7, 19, 41)
ARMS = ("original", "gated", "random", "slow", "slow_gated", "uniform", "feedback", "shuffled")
COMPARISONS = (("gated", "original"), ("gated", "random"), ("random", "original"),
               ("slow_gated", "slow"), *combinations(("feedback", "uniform", "shuffled", "original"), 2))


def _codes(values, shape):
    if (values.shape != shape or values.dtype != torch.int16
            or (values < 0).any() or (values >= 1 << BITS).any()):
        raise ValueError("Expected packed int16 state IDs matching the evaluation panel")
    return values


def transaction_counts(truth, prior, candidate, accept, reject):
    """Compare exact correct counts, treating a net tie as neither gain nor harm."""
    shape = (len(truth), 4, truth.size(1))
    if (any(t.shape != shape[:2] or t.dtype != torch.bool for t in (accept, reject))
            or (accept & reject).any()):
        raise ValueError("Invalid transaction decisions")
    old = (_codes(prior, shape) == truth[:, None]).sum(-1)
    new = (_codes(candidate, shape) == truth[:, None]).sum(-1)
    counts = Counter()
    for name, mask in (("accepted", accept), ("rejected", reject), ("deferred", ~(accept | reject))):
        for kind, outcome in (("helpful", new > old), ("harmful", new < old), ("tied", new == old)):
            counts[f"{name}_{kind}"] = int((mask & outcome).sum())
    return counts


def audit_summary(counts):
    row = dict(counts)
    for decision in ("accepted", "rejected", "deferred"):
        row[decision] = sum(counts[f"{decision}_{k}"] for k in ("helpful", "harmful", "tied"))
    for kind in ("helpful", "harmful", "tied"):
        row["blocked_" + kind] = counts["rejected_" + kind] + counts["deferred_" + kind]
    total = row["accepted"] + row["rejected"] + row["deferred"]
    row.update(total=total, acceptance_rate=row["accepted"]/total,
               coverage=(row["accepted"] + row["rejected"])/total,
               false_positives=row["accepted_harmful"], false_negatives=row["blocked_helpful"])
    return row


def aggregate(scores, counts):
    # Per-arm values are [seed, world]. Average each training seed equally
    # before resampling paired worlds, never individual decisions or queries.
    accuracy = {}
    for name, values in scores.items():
        accuracy[name] = dict(**summarize(values.mean(0)),
                              by_seed={str(s): summarize(v) for s, v in zip(SEEDS, values, strict=True)})
    paired = {}
    for a, b in COMPARISONS:
        delta = scores[a] - scores[b]
        worlds = delta.mean(0)
        paired[f"{a}_minus_{b}"] = dict(
            **bootstrap(worlds),
            by_family={family: float(worlds[i::len(FAMILIES)].mean()) for i, family in enumerate(FAMILIES)},
            by_seed={str(s): float(v.mean()) for s, v in zip(SEEDS, delta, strict=True)},
        )
    return dict(accuracy=accuracy, paired=paired, audit=audit_summary(counts))


def report(decisions, truth):
    worlds, actions, queries = truth.shape
    target = truth.flatten(0, 1)
    conditions, all_counts = {}, Counter()
    summaries = {name: [] for name in ARMS}
    pending = dict(decisions)
    for scenario in CONDITIONS:
        counts = Counter()
        scores = {name: [] for name in ARMS}
        for seed in SEEDS:
            prefix = f"{scenario}/{seed}/"
            for arm in ARMS:
                guess = _codes(pending.pop(prefix + arm), target.shape)
                hits = (guess == target).reshape_as(truth)
                scores[arm].append(hits.double().mean((1, 2)))
            audit = [pending.pop(prefix + "audit/" + f) for f in ("prior", "candidate", "accept", "reject")]
            counts.update(transaction_counts(target, *audit))
        values = {name: torch.stack(rows) for name, rows in scores.items()}
        conditions[scenario] = aggregate(values, counts)
        all_counts.update(counts)
        for name in ARMS:
            summaries[name].append(values[name])
    if pending:
        raise ValueError("Unexpected decision keys")
    means = {name: torch.stack(rows).mean(0) for name, rows in summaries.items()}
    overall = aggregate(means, all_counts)
    return dict(worlds=worlds, actions=actions, queries_per_action=queries, seeds=SEEDS,
                primary=overall["paired"]["gated_minus_original"], overall=overall, conditions=conditions,
                audit_definitions=dict(coverage="Accepted or rejected fraction, excluding deferrals",
                                       false_positives="Harmful writes accepted",
                                       false_negatives="Helpful writes rejected or deferred",
                                       tied="Unchanged count of exactly correct next states"))


def grade(root):
    decisions = load_file(root / "native-decisions.safetensors", device="cpu")
    data = panels("cpu", offset=3000, variable=True)
    results = report(decisions, pack(data.truth))
    dump(root / "verification-report.json", results)
    print("Exact %", *ARMS, "accepted % / deferred / harmful let through / helpful blocked")
    for name, row in [*results["conditions"].items(), ("overall", results["overall"])]:
        audit = row["audit"]
        print(name, *(f"{100*row['accuracy'][arm]['mean']:.2f}" for arm in ARMS),
              f"{100*audit['acceptance_rate']:.1f}", audit["deferred"],
              audit["accepted_harmful"], audit["blocked_helpful"])
    print("Paired differences and 95% intervals in percentage points")
    for name, stats in results["overall"]["paired"].items():
        print(name, *(f"{100*v:+.2f}" for v in (stats["difference"], *stats["interval"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    torch.set_num_threads(3)
    grade(parser.parse_args().store)
