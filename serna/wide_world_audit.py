"""Recheck prior skills and isolate the effect of changed query representations."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .circuit_panels import pack, panels
from .circuit_score import bootstrap
from .retention_probe import dump


def audit(root):
    plan = json.loads((root/"plan.json").read_text())
    if not (root/"locked.json").exists():
        raise RuntimeError("Incomplete world lock")
    worlds = panels("cpu", worlds=plan["worlds"], offset=plan["offset"], variable=True)
    truth = pack(worlds.truth).short()
    tags = [f"{c}/{s}" for c in plan["conditions"] for s in plan["seeds"]]
    before = []
    with safe_open(root/"cycle-0.safetensors", framework="pt", device="cpu") as initial:
        for tag in tags:
            before.append(initial.get_tensor(tag+"/restricted/slow").view_as(truth))
    old = torch.stack(before)
    correct = old == truth
    rows = []
    for index in range(1, plan["cycles"]+1):
        saved = load_file(root/f"audit-{index}.safetensors")
        fixed = torch.stack([saved[t+"/retained"].view_as(truth) for t in tags])
        reverted = torch.stack([saved[t+"/original_query"].view_as(truth) for t in tags])
        with safe_open(root/f"cycle-{index}.safetensors", framework="pt", device="cpu") as f:
            new = torch.stack([f.get_tensor(t+"/wide/32").view_as(truth) for t in tags])
            control = torch.stack([f.get_tensor(t+"/restricted/32").view_as(truth) for t in tags])
        ok = fixed == truth
        difference = (new == truth).double() - (reverted == truth).double()
        row = dict(cycle=index, prior_correct=int(correct.sum()), measurements=new.numel(),
                   old_skill_lost=int((correct & ~ok).sum()), old_skill_gained=int((~correct & ok).sum()),
                   old_skill_retention=float((correct & ok).sum().double()/correct.sum()),
                   query_effect=bootstrap(difference.mean((0, 2, 3))),
                   changed_by_query=int((new != reverted).sum()), changed_vs_restricted=int((new != control).sum()))
        rows.append(row)
    dump(root/"stability.json", rows)
    print("Final prior-skill and query audit", rows[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    torch.set_num_threads(3)
    audit(parser.parse_args().store)
