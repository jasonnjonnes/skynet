"""Additional historical controls. A recent table cannot see the switch time."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .circuit_baselines import fit, predict
from .circuit_exam import local_table
from .circuit_panels import pack, panels
from .circuit_score import summarize
from .learning_curve import save_new
from .retention_probe import dump
from .wide_tables import challenges
from .wide_world_exam import histories


@torch.no_grad()
def controls(x, y, q, n):
    if x.shape != y.shape or not 1 <= n <= x.size(1):
        raise ValueError("Invalid observation budget")
    a, b = x[:, :n], y[:, :n]
    recent = predict(local_table(a[:, -8:], b[:, -8:]), q)
    out = {"recent": pack(recent).short()}
    for name in ("rules", "ridge", "majority"):
        out[name] = pack(fit(name, a, b)(q)).short()
    return out


def run(root, device="cuda"):
    plan = json.loads((root/"plan.json").read_text())
    panel = panels(device, worlds=plan["worlds"], offset=plan["offset"], variable=True)
    x, q = panel.x.flatten(0, 1), panel.q.flatten(0, 1)
    decisions = {}
    # A seed alone does not ensure matching burst noise across CPU and CUDA.
    with safe_open(root/"cycle-0.safetensors", framework="pt", device="cpu") as original:
        for condition, observations in histories(panel, plan["noise_seed"]).items():
            for n in plan["budgets"]:
                check = predict(local_table(x[:, :n], observations[:, :n]), q)
                key = f"{condition}/{plan['seeds'][0]}/local/{n}"
                if not torch.equal(pack(check).short().cpu(), original.get_tensor(key)):
                    raise ValueError("Table mismatch. Use the same device as wide_world_exam.")
                for name, decision in controls(x, observations, q, n).items():
                    decisions[f"{condition}/{name}/{n}"] = decision.cpu()
    save_new(root, "matched-recent", decisions)
    inputs, truth = pack(panel.q).short().cpu(), pack(panel.truth).short().cpu()
    return grade(root, inputs, truth, plan["budgets"])


def grade(root, inputs, truth, budgets):
    report = {}
    for key, pred in load_file(root/"matched-recent.safetensors").items():
        condition, name, n = key.split("/")
        bucket = report.setdefault(name, {}).setdefault(condition, {})
        metrics = challenges(pred.view_as(inputs), inputs, truth)
        bucket[n] = {k:summarize(v) for k,v in metrics.items()}
    for name, conditions in report.items():
        primary = [row[str(n)]["exact"]["mean"] for row in conditions.values() for n in budgets]
        conditions["primary"] = sum(primary)/len(primary)
        print(name, "primary", round(100*conditions["primary"], 3),
              "drift at 16", round(100*conditions["drift"]["16"]["exact"]["mean"], 3))
    dump(root/"recency.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    torch.set_num_threads(2)
    args = p.parse_args()
    run(args.store, args.device)
