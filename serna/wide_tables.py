"""Matched table baselines and paired-state scoring for the wide world trial."""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch

from .circuit_baselines import fit, predict
from .circuit_exam import local_table
from .circuit_panels import MAX_TRAIN, pack, panels
from .circuit_score import metrics, summarize
from .circuit_world import BITS
from .retention_probe import dump
from .verification_grade import _codes


@torch.no_grad()
def tables(x, seen, queries, budgets):
    """Fit each control using exactly the same observation prefix as the writer."""
    budgets = tuple(budgets)
    if (x.ndim != 3 or seen.shape != x.shape or x.shape[1:] != (MAX_TRAIN, BITS)
            or queries.ndim != 3 or len(queries) != len(x) or queries.size(-1) != BITS
            or any(type(n) is not int or not 1 <= n <= MAX_TRAIN for n in budgets)):
        raise ValueError("Expected matching 32-step histories and valid observation budgets")
    results = {name: {} for name in ("lookup", "nearest", "local")}
    for n in dict.fromkeys((*budgets, MAX_TRAIN)):
        a, b = x[:, :n], seen[:, :n]
        for name, out in results.items():
            if name == "local":
                answer = predict(local_table(a, b), queries)
            else:
                answer = fit(name, a, b)(queries)
            packed = pack(answer).to(device="cpu", dtype=torch.int16)
            if n in budgets:
                out[str(n)] = packed
            if n == MAX_TRAIN:
                # Persist the fitted table. Safetensors requires separate storage.
                out["slow"] = packed.clone()
    return results


def challenges(predicted, inputs, truth):
    """One score per world. Both members of a qualifying pair must be correct."""
    if inputs.ndim != 3 or inputs.size(-1) % 2:
        raise ValueError("Expected pairs of neighboring configurations")
    rows = [_codes(x, inputs.shape).long() for x in (inputs, truth, predicted)]
    rates = metrics(*rows)
    return {name: rates[name] for name in ("exact", "changed", "unchanged", "pairs")}


def score(root):
    output = root / "challenges.json"
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    paths = {str(i): root / f"cycle-{i}.safetensors" for i in (0, plan["cycles"])}
    if not all(p.is_file() for p in paths.values()):
        raise ValueError("Lock both endpoint predictions before grading")
    data = panels("cpu", worlds=plan["worlds"], offset=plan["offset"], variable=True)
    inputs, truth = pack(data.q).short(), pack(data.truth).short()
    effect = inputs ^ truth
    pairs = effect[..., ::2] != effect[..., 1::2]
    report = dict(worlds=len(inputs), offset=plan["offset"], eligible_pairs=int(pairs.sum()),
                  worlds_with_pairs=int(pairs.flatten(1).any(1).sum()),
                  changed=int((effect != 0).sum()), unchanged=int((effect == 0).sum()), cycles={})
    for cycle, path in paths.items():
        results = {c: {a: {} for a in plan["arms"]} for c in plan["conditions"]}
        with safe_open(path, framework="pt", device="cpu") as f:
            for condition, arms in results.items():
                for arm, stages in arms.items():
                    for n in ("16", "32"):
                        rows = []
                        for seed in plan["seeds"]:
                            pred = f.get_tensor(f"{condition}/{seed}/{arm}/{n}")
                            if pred.shape != inputs.flatten(0, 1).shape:
                                raise ValueError("Mismatched prediction dimensions")
                            rows.append(challenges(pred.view_as(inputs), inputs, truth))
                        stages[n] = {k: summarize(torch.stack([r[k] for r in rows]).nanmean(0))
                                     for k in rows[0]}
        report["cycles"][cycle] = results
    dump(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    torch.set_num_threads(3)
    report = score(parser.parse_args().store)
    print("Eligible pairs", report["eligible_pairs"], "in", report["worlds_with_pairs"], "worlds")
