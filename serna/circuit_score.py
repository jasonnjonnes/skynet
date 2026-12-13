"""Grade locked decisions independently, giving each world equal weight."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from .circuit_exam import ARMS, BUDGETS, METHODS, SCENARIOS, SEEDS
from .circuit_panels import HORIZONS, panels, pack
from .circuit_world import BITS, FAMILIES
from .retention_probe import dump


def ratio(num, den):
    return torch.where(den > 0, num.double() / den, torch.nan)


def metrics(x, truth, predicted):
    """Integer states, dimensions [world, action, query]."""
    if predicted.shape != truth.shape or x.shape != truth.shape:
        raise ValueError("Mismatched decisions")
    if (predicted < 0).any() or (predicted >= 1 << BITS).any():
        raise ValueError("Invalid decision code")
    pred = predicted ^ x
    needed = truth ^ x
    ok = pred == needed
    changed = needed != 0
    def count(a):
        return a.flatten(1).sum(1)
    # Both predictions must be right when the intervention should
    # have a different effect on two neighboring configurations.
    challenge = needed[..., 0::2] != needed[..., 1::2]
    both = ok[..., 0::2] & ok[..., 1::2]
    population = torch.tensor([i.bit_count() for i in range(1 << BITS)])
    correct_bits = count(population[pred & needed])
    return dict(exact=ok.double().mean((1, 2)),
                changed=ratio(count(ok & changed), count(changed)),
                unchanged=ratio(count(ok & ~changed), count(~changed)),
                pairs=ratio(count(both & challenge), count(challenge)),
                precision=ratio(correct_bits, count(population[pred])),
                recall=ratio(correct_bits, count(population[needed])))


def summarize(v):
    def mean(a):
        return float(a.nanmean()) if a.isfinite().any() else None
    return {"mean": mean(v), **{f: mean(v[i::len(FAMILIES)]) for i, f in enumerate(FAMILIES)}}


def bootstrap(gap, draws=10000):
    """Conditional on fixed training seeds, resample paired worlds within family."""
    groups = gap.reshape(-1, len(FAMILIES))
    gen = torch.Generator().manual_seed(54819)
    ids = torch.randint(len(groups), (draws, *groups.shape), generator=gen)
    estimates = groups[ids, torch.arange(groups.size(1))].mean((1, 2))
    bounds = torch.quantile(estimates, estimates.new_tensor([.025, .975]))
    return dict(difference=float(gap.mean()), interval=bounds.tolist())


def aggregate(scores):
    for method in ARMS:
        components = [scores[f"{method}-{s}"] for s in SEEDS]
        scores[method] = {k: torch.stack([c[k] for c in components]).nanmean(0)
                          for k in components[0]}
    return {m: {k: summarize(v) for k, v in row.items()} for m, row in scores.items()}


def grade(root):
    decisions = load_file(root / "circuit-decisions.safetensors")
    panel = panels("cpu")
    truth, x = pack(panel.truth), pack(panel.q)
    needed = truth ^ x
    pairs = needed[..., 0::2] != needed[..., 1::2]
    report = dict(worlds=len(x), per_method=truth.numel(), eligible_pairs=int(pairs.sum()),
                  worlds_with_pairs=int(pairs.flatten(1).any(1).sum()), changed=int((truth != x).sum()),
                  paths=len(x)*panel.routes.size(1), scenarios={})
    names = METHODS + tuple(f"{arm}-{s}" for arm in ARMS for s in SEEDS)
    for scenario in SCENARIOS:
        for n in (BUDGETS if scenario == "clean" else (16,)):
            key = f"{scenario}/{n}"
            scores = {m: metrics(x, truth, decisions.pop(f"{key}/{m}").long().view_as(truth))
                      for m in names}
            report["scenarios"][key] = aggregate(scores)
            if key == "clean/16":
                full = scores["full"]["exact"]
                report["primary_by_world"] = {m: s["exact"].tolist() for m, s in scores.items()}
                report["paired_full_minus"] = {
                    m: bootstrap(full - scores[m]["exact"]) for m in METHODS + ("early", "durable")
                }
    paths = {}
    for m in names:
        hit = decisions.pop("path/" + m).long() == panel.ends
        paths[m] = {str(h): hit[:, :, i].double().mean(1) for i, h in enumerate(HORIZONS)}
    report["trajectory"] = aggregate(paths)
    if decisions:
        raise ValueError("Unexpected prediction keys")
    dump(root / "circuit-report.json", report)
    print("Method     clean 4/8/16/32   noisy drift   changed pairs   switch relay coupled   paths 1/3/10/20/30")
    rows = report["scenarios"]
    for m in METHODS + ARMS + tuple(f"full-{s}" for s in SEEDS):
        primary = rows["clean/16"][m]
        values = ([v[m]["exact"]["mean"] for v in rows.values()] +
                  [primary[k]["mean"] for k in ("changed", "pairs")] +
                  [primary["exact"][f] for f in FAMILIES] +
                  [v["mean"] for v in report["trajectory"][m].values()])
        print(f"{m:<10}", " ".join(f"{100*x:5.1f}" for x in values))
    for m, row in report["paired_full_minus"].items():
        print("vs", m, *(round(x*100, 2) for x in (row["difference"], *row["interval"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    torch.set_num_threads(3)
    grade(p.parse_args().store)
