"""Remove all single-word instruction. Test individual meanings and new commands."""
from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from .grounded_grade import _metrics, _summary
from .grounded_learning import Learner, components
from .grounded_study import put, teach
from .grounded_world import course, Batch
from .lesson_study import checksum
from .uncapped_study import save


def demonstrations(exam):
    study = exam.study
    keep = study.text[:, 2] >= 0
    return replace(exam, study=Batch(study.text[keep], study.event[keep], study.scene[keep]))


def run(root, trial, device):
    plan = json.loads((trial/"plan.json").read_text())
    if checksum(root/"origin.json") != plan["origin"]:
        raise ValueError("Changed source")
    folder = trial/"demonstrations"
    folder.mkdir(exist_ok=False)
    budgets = [0,100,200,300,400]
    parts = components(root,device)
    files = {}
    for seed in plan["seeds"]:
        exam = demonstrations(course(seed,0))
        for arm in plan["arms"]:
            model = Learner(*parts, arm, lr=plan["lr"])
            predictions = teach(model, parts[0], exam, budgets)
            put(folder, f"{seed}-{arm}.safetensors",
                {"first_"+k:v for k,v in predictions.items()}, files)
            del model
        print(seed, "complete", flush=True)
    save(folder/"sealed.json",dict(files=files))
    results = {}
    for arm in plan["arms"]:
        rows = []
        for seed in plan["seeds"]:
            name = f"{seed}-{arm}.safetensors"
            if checksum(folder/name) != files[name]:
                raise ValueError("Changed predictions")
            rows.append(_metrics(load_file(folder/name), "first", course(seed,0), len(budgets)))
        results[arm] = {k:_summary(torch.stack([r[k] for r in rows])) for k in rows[0]}
        print(arm, {m:results[arm][m]["mean"][-1] for m in ("vocab","command","pair","say_command")})
    save(folder/"results.json",dict(seeds=plan["seeds"],budgets=budgets,arms=results))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("trial")
    cli.add_argument("--device",default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.root/args.trial, args.device)
