"""Original lossless sensor path with matched practice, independent of core edits."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .circuit_panels import pack, panels, unpack
from .circuit_score import bootstrap, summarize
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious import features
from .subconscious_sleep import writer
from .wide_world_core import sleep_step
from .wide_world_exam import histories, predict
from .wide_world_train import save_writer
from .wide_tables import challenges


def run(root, device):
    plan = json.loads((root/"plan.json").read_text())
    panel = panels(device, worlds=plan["worlds"], offset=plan["offset"], variable=True)
    x, q = panel.x.flatten(0, 1), panel.q.flatten(0, 1)
    sets = histories(panel, plan["noise_seed"])
    del panel
    values = features(unpack(torch.arange(4096, device=device)))
    decisions = {}
    for seed in plan["seeds"]:
        net = writer(Path(plan["source"]), seed, 1000, device).requires_grad_(True)
        optimizer = torch.optim.AdamW(net.parameters(), lr=.0007, weight_decay=.001)
        for cycle in range(plan["cycles"]+1):
            if cycle:
                net.train()
                for kind in range(4):
                    key = plan["key"] + seed * 10000 + 4*cycle + kind
                    sleep_step(net, optimizer, values, key, kind)
            if cycle in (0, plan["cycles"]):
                for condition, y in sets.items():
                    preds, _, _ = predict(net.eval(), values, x, y, q, plan["budgets"])
                    decisions.update({f"{cycle}/{condition}/{seed}/{s}":value for s,value in preds.items()})
        save_writer(root, f"direct-{seed}", net)
        print("Direct inputs locked", seed, flush=True)
    save_new(root, "direct", decisions)
    grade(root, plan)


def grade(root, plan):
    decisions = load_file(root/"direct.safetensors")
    truth = pack(panels("cpu", worlds=plan["worlds"], offset=plan["offset"], variable=True).truth)
    report = {}
    for cycle in (0,plan["cycles"]):
        conditions = {}
        for condition in plan["conditions"]:
            hits = []
            for stage in (*plan["budgets"], "slow"):
                preds = torch.stack([decisions[f"{cycle}/{condition}/{s}/{stage}"].view_as(truth)
                                     for s in plan["seeds"]])
                hits.append((preds == truth).double().mean((0, 2, 3)))
            conditions[condition] = torch.stack(hits)
        conditions["overall"] = torch.stack(list(conditions.values())).mean(0)
        report[cycle] = {name:dict(primary=summarize(values[:-1].mean(0)),
                                  stages={str(n):summarize(v) for n,v in zip((*plan["budgets"],"slow"),values)})
                         for name,values in conditions.items()}
        print("Direct", cycle, report[cycle]["overall"]["primary"])
    dump(root/"direct.json", report)


def compare(root):
    """Post-hoc comparisons using only the locked test predictions."""
    plan = json.loads((root/"plan.json").read_text())
    panel = panels("cpu", worlds=plan["worlds"], offset=plan["offset"], variable=True)
    x, truth = pack(panel.q).short(), pack(panel.truth).short()
    cases, seeds, budgets = plan["conditions"], plan["seeds"], plan["budgets"]
    direct = load_file(root/"direct.safetensors")
    last = plan["cycles"]
    rows = {}
    paired = {}
    for cycle in (0, last):
        def get_direct(condition, seed, n):
            return direct[f"{cycle}/{condition}/{seed}/{n}"].view_as(truth)
        rows[str(cycle)] = torch.stack([
            torch.stack([torch.stack([(get_direct(c, s, n) == truth).double().mean((1,2))
                                      for n in budgets]) for s in seeds]) for c in cases])
        paired[str(cycle)] = summarize(torch.stack([
            challenges(get_direct("clean", s, 16), x, truth)["pairs"] for s in seeds]).nanmean(0))
    with safe_open(root/f"cycle-{last}.safetensors", framework="pt", device="cpu") as f:
        for arm in ("local", "wide"):
            def rate(c, s, n):
                pred = f.get_tensor(f"{c}/{s}/{arm}/{n}").view_as(truth)
                return (pred == truth).double().mean((1,2))
            rows[arm] = torch.stack([torch.stack([torch.stack([rate(c, s, n) for n in budgets])
                                                  for s in seeds]) for c in cases])
    final = rows[str(last)]
    results = dict(clean_pairs=paired, comparisons={})
    for arm in ("0", "wide", "local"):
        gap = final - rows[arm]
        results["comparisons"][arm] = dict(
            overall=bootstrap(gap.mean((0,1,2))),
            per_seed=dict(zip(map(str, seeds), gap.mean((0,2,3)).tolist(), strict=True)),
            conditions={c:bootstrap(gap[i].mean((0,1))) for i,c in enumerate(cases)})
    dump(root/"direct-comparisons.json", results)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--compare-only", action="store_true")
    torch.set_num_threads(3)
    args = p.parse_args()
    if not args.compare_only:
        run(args.store, args.device)
    compare(args.store)
