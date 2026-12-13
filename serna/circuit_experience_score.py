"""Grade frozen experience predictions on regenerated CPU circuit worlds."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from .circuit_panels import pack, panels
from .circuit_score import bootstrap
from .circuit_world import FAMILIES
from .retention_probe import dump
from .verification_grade import CONDITIONS, SEEDS, _codes


STAGES = ("4", "8", "12", "16", "slow")
REFERENCES = ("accumulate", "provisional")
FOLLOWUP = (("delayed", "shuffled"), ("teacher", "random_teacher"),
            ("delayed_teacher", "delayed"), ("delayed_teacher", "immediate"),
            ("provisional", "immediate"))


def _counts(decisions, prefix, truth):
    target = truth.flatten(0, 1)
    hits = {stage: (_codes(decisions[prefix + stage], target.shape) == target).reshape_as(truth)
            for stage in STAGES}
    first, last = hits["4"], hits["16"]
    # Compare the same query at each boundary. A gain in net accuracy alone
    # could hide the simultaneous loss of previously correct predictions.
    rows = (*hits.values(), ~first & last, first & ~last, last & hits["slow"])
    return torch.stack([r.sum((1, 2)) for r in rows], dim=-1)


def _aggregate(counts, queries_per_world, pairs):
    # Each tensor is [condition, seed, world, metric]. Average the paired
    # conditions and writer seeds before resampling worlds within each family.
    scores, accuracy = {}, {}
    for arm, rows in counts.items():
        rates = rows[..., :len(STAGES)].double().mean(0) / queries_per_world
        scores[arm] = dict(zip(STAGES, rates.mean(0).unbind(-1), strict=True))
        final = rates[..., STAGES.index("16")]
        first, _, _, last, _, recovered, spoiled, kept = rows.sum((0, 1, 2)).tolist()
        missed = rows[..., 0].numel() * queries_per_world - first
        accuracy[arm] = dict(
            stages={s: float(v.mean()) for s, v in scores[arm].items()},
            by_seed={str(seed): float(v.mean()) for seed, v in zip(SEEDS, final, strict=True)},
            by_family={f: float(final[:, i::len(FAMILIES)].mean()) for i, f in enumerate(FAMILIES)},
            initially_missed=missed, recovered=recovered, recovery_rate=recovered/missed if missed else None,
            initially_correct=first, spoiled=spoiled, spoiled_rate=spoiled/first if first else None,
            correct_at_16=last, slow_retained=kept, slow_retention=kept/last if last else None,
        )
    paired = {f"{arm}_minus_{ref}": {s: bootstrap(scores[arm][s] - scores[ref][s])
                                    for s in ("16", "slow")} for arm, ref in pairs}
    return dict(accuracy=accuracy, paired=paired)


def report(decisions, truth, *, pairs=None):
    """Return exact-state rates, pooled transitions and paired 95% intervals."""
    if truth.ndim != 3 or not truth.numel() or len(truth) % len(FAMILIES):
        raise ValueError("Expected balanced circuit worlds, actions and queries")
    keys = [k.split("/") for k in decisions]
    if not keys or any(len(parts) != 4 or not all(parts) for parts in keys):
        raise ValueError("Expected condition/seed/arm/stage predictions")
    arms = sorted({parts[2] for parts in keys})
    if pairs is None:
        pairs = [(a, ref) for ref in REFERENCES if ref in arms for a in arms if a != ref]
    if any(a not in arms or ref not in arms for a, ref in pairs):
        raise ValueError("Missing writer for a paired comparison")
    expected = {f"{c}/{seed}/{arm}/{s}" for c in CONDITIONS for seed in SEEDS
                for arm in arms for s in STAGES}
    if decisions.keys() != expected:
        raise ValueError("Mismatched conditions, seeds, arms or stages")
    counts = {}
    for arm in arms:
        counts[arm] = torch.stack([
            torch.stack([_counts(decisions, f"{c}/{seed}/{arm}/", truth) for seed in SEEDS])
            for c in CONDITIONS])
    worlds, actions, queries = truth.shape
    conditions = {c: _aggregate({a: v[i:i+1] for a, v in counts.items()}, actions*queries, pairs)
                  for i, c in enumerate(CONDITIONS)}
    return dict(worlds=worlds, actions=actions, queries_per_action=queries, seeds=SEEDS,
                arms=arms, overall=_aggregate(counts, actions*queries, pairs), conditions=conditions)


def _evaluate(root, offset, pairs=None):
    predictions = load_file(root/f"worlds-{offset}.safetensors", device="cpu")
    panel = panels("cpu", offset=offset, variable=True)
    results = report(predictions, pack(panel.truth), pairs=pairs)
    results["offset"] = offset
    return results


def comparisons(root: Path, offset: int):
    """Exploratory follow-up on the same locked predictions and world strata."""
    results = _evaluate(root, offset, FOLLOWUP)
    dump(root/f"comparisons-{offset}.json", results)
    print("Paired differences and 95% intervals in percentage points")
    for name, stages in results["overall"]["paired"].items():
        for stage, row in stages.items():
            print(name, stage, *(f"{100*v:+.3f}" for v in (row["difference"], *row["interval"])))
    return results


def score(root: Path, offset: int):
    results = _evaluate(root, offset)
    dump(root/f"scores-{offset}.json", results)
    print("Exact % after 16", *results["arms"])
    for name, row in [*results["conditions"].items(), ("overall", results["overall"])]:
        print(name, *(f"{100*row['accuracy'][arm]['stages']['16']:.2f}" for arm in results["arms"]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--comparisons", action="store_true", help="Score follow-up pairs separately")
    args = parser.parse_args()
    torch.set_num_threads(3)
    (comparisons if args.comparisons else score)(args.store, args.offset)
