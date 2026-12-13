"""Independent CPU check of frozen writers on unseen small-world observations."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .plastic_lessons import lesson
from .subconscious import effect, features, forecast
from .subconscious_sleep import SEEDS, replay, writer


PANELS = {
    "clean": dict(seed=173280211, noise=0., drift=False),
    "noisy": dict(seed=173280217, noise=.05, drift=False),
    "drift": dict(seed=173280223, noise=0., drift=True),
}
SIZE = dict(batch=128, bits=7, steps=16, probes=24)
ITERATIONS = (0, 100, 1000)
ABLATIONS = ("strategy", "protect", "commit", "critic")


def _ranks(values):
    """Average ranks for ties, centered for a Spearman correlation."""
    _, idx, counts = torch.unique(values, sorted=True, return_inverse=True, return_counts=True)
    return (counts.cumsum(0).double() - counts.double() / 2)[idx] - len(values) / 2


def _ratio(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else None


def calibration(expected, gain):
    # A critic prediction concerns one output bit, averaged over held-out queries.
    expected, gain = expected.flatten().double(), gain.flatten().double()
    a, b = _ranks(expected), _ranks(gain)
    low, high = torch.quantile(expected, .25), torch.quantile(expected, .75)
    harmful, flagged = gain < 0, expected < 0
    detected = (harmful & flagged).sum()
    return dict(
        count=len(gain), spearman=_ratio(a @ b, a.norm() * b.norm()),
        actual_gain=float(gain.mean()), bottom_quartile_gain=float(gain[expected <= low].mean()),
        top_quartile_gain=float(gain[expected >= high].mean()),
        harmful=int(harmful.sum()), flagged=int(flagged.sum()),
        harm_precision=_ratio(detected, flagged.sum()), harm_recall=_ratio(detected, harmful.sum()))


def _score(predicted, changed):
    correct = (predicted == changed).all(-1)
    affected = changed.any(-1)
    found = (predicted & changed).sum()
    return dict(exact=float(correct.float().mean()), correct=int(correct.sum()),
                changed_exact=_ratio((correct & affected).sum(), affected.sum()),
                unchanged_exact=_ratio((correct & ~affected).sum(), (~affected).sum()),
                change_precision=_ratio(found, predicted.sum()), change_recall=_ratio(found, changed.sum()))


@torch.inference_mode()
def evaluate(model, data, ablate=None):
    """Observe first. Compute counterfactual gains on independent probes afterward."""
    records = []
    step = 0

    def record(module, args, result):
        nonlocal step
        step += 1
        if step % 4 == 0:
            updated, decision = result
            records.append((step, args[0].fast, updated.fast, decision.expected_gain))

    handle = model.register_forward_hook(record)
    try:
        observations = {name: data[name] for name in ("x", "y")}
        state, _ = replay(model, observations, ablate=ablate, interval=4)
    finally:
        handle.remove()

    query = features(data["query"])
    target = effect(data["query"], data["answer"])
    changed = target > 0
    fast = forecast(state.fast, query) > 0
    slow = forecast(state.reset_to_slow().fast, query) > 0

    def cost(weights):
        return F.softplus(-target * forecast(weights, query)).mean(1)

    by_step, scores, gains = {}, [], []
    for t, before, after, expected in records:
        gain = cost(before) - cost(after)
        by_step[str(t)] = calibration(expected, gain)
        scores.append(expected)
        gains.append(gain)
    critic = calibration(torch.stack(scores), torch.stack(gains))
    critic["by_step"] = by_step
    return dict(fast=_score(fast, changed), slow=_score(slow, changed), critic=critic)


def check(root, seed):
    panels = {name: lesson(**options, **SIZE, device="cpu") for name, options in PANELS.items()}
    report = dict(seed=seed, size=SIZE, panels={})
    for name, data in panels.items():
        changed = data["query"] != data["answer"]
        report["panels"][name] = dict(
            **PANELS[name], queries=changed.shape[0] * changed.shape[1],
            changed_states=int(changed.any(-1).sum()), changed_bits=int(changed.sum()),
            copy=_score(torch.zeros_like(changed), changed), arms={})
    for iteration in ITERATIONS:
        model = writer(root, seed, iteration, device="cpu")
        variants = (None, *ABLATIONS) if iteration == 1000 else (None,)
        for ablate in variants:
            label = str(iteration) if ablate is None else f"{iteration}-without-{ablate}"
            for name, data in panels.items():
                arms = report["panels"][name]["arms"]
                result = evaluate(model, data, ablate)
                arms[label] = result
                reference = arms["0" if ablate is None else "1000"]
                result["delta_vs_initial" if ablate is None else "delta_vs_full"] = {
                    path: result[path]["exact"] - reference[path]["exact"] for path in ("fast", "slow")}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(3)
    for seed in args.seeds:
        path = args.store / f"small-{seed}.json"
        if path.exists():
            raise FileExistsError(path)
        report = check(args.store, seed)
        serialized = json.dumps(report, indent=2, allow_nan=False)
        with path.open("x", encoding="utf-8") as out:
            out.write(serialized + "\n")
        for name, panel in report["panels"].items():
            values = " ".join(f"{k} {v['fast']['exact']:.1%}/{v['slow']['exact']:.1%}"
                              for k, v in panel["arms"].items())
            rho = panel["arms"]["1000"]["critic"]["spearman"]
            print(seed, name, f"copy {panel['copy']['exact']:.1%}", "fast/slow", values,
                  "critic rho", round(rho, 3) if rho is not None else "undefined", flush=True)


if __name__ == "__main__":
    main()
