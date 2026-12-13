"""Grade locked learning curves on a fixed panel of unfamiliar circuits."""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch

from .circuit_panels import MAX_TRAIN, pack, panels
from .circuit_score import bootstrap
from .circuit_world import FAMILIES
from .retention_probe import dump
from .verification_grade import _codes


def _locked(root, plan):
    """Require the complete comparison on disk before regenerating the answer key."""
    for name in ("seeds", "arms", "conditions", "budgets"):
        keys = plan[name]
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Missing or duplicate " + name)
    budgets = plan["budgets"]
    if (plan["cycles"] < 1 or plan["worlds"] < 1
            or not {"restricted", "wide"}.issubset(plan["arms"])
            or any(type(b) is not int or not 0 < b <= MAX_TRAIN for b in budgets)
            or budgets != sorted(budgets)):
        raise ValueError("Invalid learning-curve plan")
    paths = [root / f"cycle-{i}.safetensors" for i in range(plan["cycles"] + 1)]
    expected = {f"{condition}/{seed}/{arm}/{stage}" for condition in plan["conditions"]
                for seed in plan["seeds"] for arm in plan["arms"] for stage in (*budgets, "slow")}
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as f:
            if set(f.keys()) != expected:
                raise ValueError(f"Mismatched locked predictions in {path.name}")
    return paths


def _grade(path, plan, truth, keep_hits):
    # Keep only the per-world rates and, at both endpoints, exact final-budget
    # hits for matching lost answers. Each file can then be released.
    target = truth.flatten(0, 1)
    shape = (len(plan["arms"]), len(plan["conditions"]), len(plan["seeds"]), len(truth))
    stages = (*plan["budgets"], "slow")
    rates = torch.empty(*shape, len(stages), dtype=torch.float64)
    hits = torch.empty(*shape, *truth.shape[1:], dtype=torch.bool) if keep_hits else None
    with safe_open(path, framework="pt", device="cpu") as f:
        for a, arm in enumerate(plan["arms"]):
            for c, condition in enumerate(plan["conditions"]):
                for s, seed in enumerate(plan["seeds"]):
                    for i, stage in enumerate(stages):
                        pred = f.get_tensor(f"{condition}/{seed}/{arm}/{stage}")
                        ok = _codes(pred, target.shape).eq(target).view_as(truth)
                        rates[a, c, s, :, i] = ok.sum((1, 2)).double() / ok[0].numel()
                        if keep_hits and stage == stages[-2]:
                            hits[a, c, s] = ok
    return rates, hits


def _splits(plan, summarize):
    all_rows = slice(None)
    return dict(overall=summarize(all_rows, all_rows),
                conditions={c: summarize(slice(i, i+1), all_rows)
                            for i, c in enumerate(plan["conditions"])},
                seeds={str(s): summarize(all_rows, slice(i, i+1))
                       for i, s in enumerate(plan["seeds"])})


def _curve(rates, budgets):
    # One learning trajectory per world, condition and seed.
    # Count the first sampled crossing even if it later regresses. Never
    # assign a fictitious time to worlds that did not reach the threshold.
    reached = rates[..., :-1] >= .75
    hit = reached.any(-1)
    first = torch.tensor(budgets)[reached.long().argmax(-1)[hit]]
    means = rates.mean((0, 1, 2))
    return dict(stages=dict(zip(map(str, (*budgets, "slow")), means.tolist(), strict=True)),
                primary=float(means[:-1].mean()), reached=int(hit.sum()), trajectories=hit.numel(),
                reach_rate=float(hit.double().mean()),
                mean_budget_if_reached=float(first.double().mean()) if first.numel() else None)


def _comparisons(plan, first, last):
    # Average scores over paired conditions, seeds and active budgets *before*
    # bootstrapping worlds. Do not resample individual predictions or cycles.
    def summarize(c, s):
        def primary(rates):
            return rates[:, c, s, :, :-1].mean((1, 2, 4))
        initial, final = primary(first[0]), primary(last[0])
        gain = final - initial
        retention, gains = {}, {}
        for i, arm in enumerate(plan["arms"]):
            old, new = first[1][i, c, s], last[1][i, c, s]
            prior, lost = int(old.sum()), int((old & ~new).sum())
            retention[arm] = dict(initially_correct=prior, lost=lost,
                                  lost_fraction=lost/prior if prior else None,
                                  recovered=int((new & ~old).sum()))
            gains[arm] = bootstrap(gain[i])
        w, r = plan["arms"].index("wide"), plan["arms"].index("restricted")
        final_budget = last[0][:, c, s, :, -2].mean((1, 2))
        def paired(values):
            return {f"wide_minus_{arm}": bootstrap(values[w]-values[i])
                    for i, arm in enumerate(plan["arms"]) if i != w}
        return dict(**paired(final), final_budget=paired(final_budget),
                    initial_to_final=gains, gain_gap=bootstrap(gain[w]-gain[r]),
                    retention=retention)
    return _splits(plan, summarize)


def score(root: Path):
    output = root/"score.json"
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads((root/"plan.json").read_text(encoding="utf-8"))
    paths = _locked(root, plan)
    truth = pack(panels("cpu", worlds=plan["worlds"], offset=plan["offset"], variable=True).truth)
    if truth.ndim != 3 or not truth.numel() or len(truth) != plan["worlds"] * len(FAMILIES):
        raise ValueError("Expected a balanced panel of circuit worlds")
    curves = []
    for i, path in enumerate(paths):
        current = _grade(path, plan, truth, i in (0, plan["cycles"]))
        if i == 0:
            first = current
        def summary(c, s, worlds=slice(None)):
            return {arm: _curve(rows[c, s, worlds], plan["budgets"])
                    for arm, rows in zip(plan["arms"], current[0], strict=True)}
        families = {name: summary(slice(None), slice(None), slice(j, None, len(FAMILIES)))
                    for j, name in enumerate(FAMILIES)}
        curves.append(dict(cycle=i, families=families, **_splits(plan, summary)))
    results = dict(worlds=len(truth), actions=truth.size(1), queries_per_action=truth.size(2),
                   offset=plan["offset"], budgets=plan["budgets"], threshold=.75,
                   cycles=curves, comparisons=_comparisons(plan, first, current))
    dump(output, results)
    print("Cycle / mean exact accuracy (%)", *plan["arms"])
    for row in curves:
        print(row["cycle"], *(f"{100*v['primary']:.3f}" for v in row["overall"].values()))
    difference = results["comparisons"]["overall"]["gain_gap"]
    print("Paired gain gap and 95% interval (points)",
          *(f"{100*v:+.3f}" for v in (difference["difference"], *difference["interval"])))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    torch.set_num_threads(3)
    score(parser.parse_args().store)
