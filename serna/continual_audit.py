"""Check which policy was active and how often it changed the observations."""
import argparse
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from .retention_probe import dump


def compare(a, b):
    """Separate ordering, set membership and the complete four-step history."""
    for x in (a, b):
        if (x.ndim != 2 or x.shape != a.shape or x.shape[1] != 4 or x.dtype != torch.long
                or (x < 0).any() or (x >= 16).any() or (x.sort().values.diff() == 0).any()):
            raise ValueError("Expected four distinct choices per row, numbered from 0 to 15")
    return dict(rows=len(a), different_positions=int((a != b).sum()),
                different_histories=int((a != b).any(1).sum()),
                different_sets=int((a.sort().values != b.sort().values).any(1).sum()))


def check_head(learner, expected):
    prefix = "inquiry_value."
    active = {k[len(prefix):]:v for k,v in learner.items() if k.startswith(prefix)}
    if (not expected or active.keys() != expected.keys() or
            any(not torch.equal(active[k], v) for k,v in expected.items())):
        raise ValueError("Incorrect deployed inquiry policy")


def audit(root):
    if not (root/"locked.json").is_file():
        raise RuntimeError("Wait for the last predictions")
    plan = json.loads((root/"plan.json").read_text())
    rows = []
    for seed in plan["seeds"]:
        original = load_file(Path(plan["policies"])/f"ranked-{seed}.safetensors")
        for cycle in range(1, plan["cycles"]+1):
            practice, clean = [], []
            for arm in ("loop", "matched"):
                tag = f"{seed}-{arm}-{cycle}"
                learner = load_file(root/f"learner-{tag}.safetensors")
                challenger = load_file(root/f"challenger-{tag}.safetensors")
                check_head(learner, challenger if arm == "loop" else original)
                practice.append(load_file(root/f"choices-{tag}.safetensors")["selected"])
                response = load_file(root/f"responses-{tag}.safetensors")
                if "passive/4" in response and not torch.equal(response["passive/4"], response["clean/4"]):
                    raise ValueError("Fixed and active histories have different initial predictions")
                clean.append(response["clean/choices"]-4)
            rows.append(dict(seed=seed, cycle=cycle, practice=compare(*practice),
                             clean=compare(*clean)))
    report = dict(policy_checks=len(rows)*2, by_seed=rows)
    for stage in ("practice", "clean"):
        report[stage] = []
        for cycle in range(1, plan["cycles"]+1):
            cases = [r[stage] for r in rows if r["cycle"] == cycle]
            counts = {k:sum(r[k] for r in cases) for k in cases[0]}
            report[stage].append(dict(cycle=cycle, **counts))
    dump(root/"audit.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    torch.set_num_threads(1)
    print(audit(parser.parse_args().store)["clean"])
