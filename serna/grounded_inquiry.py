"""Can the verifier pick more useful demonstrations at a fixed teacher budget?"""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .grounded_grade import _metrics
from .grounded_learning import components, Learner
from .grounded_study import put, responses
from .grounded_world import course
from .lesson_study import checksum
from .subconscious import Synapses
from .uncapped_study import save


@torch.no_grad()
def select(model, offers, lottery=None):
    """Only public utterances are available. Each is scored from the same state."""
    if lottery is not None:
        return int(torch.randint(len(offers), (1,), generator=lottery))
    batch = Synapses(*(v.expand(len(offers), *v.shape[1:]) for v in model.memory.tensors()))
    _, confidence = model.confidence(batch, offers)
    return int(confidence.mean(-1).argmin())


@torch.no_grad()
def explore(parts, study, seed, mode):
    codes = parts[0]
    learner = Learner(*parts, "natural")
    x = codes.text(study.text.to(codes.words.device))
    # A teacher demonstrates the selected example only after the choice.
    def teach(index):
        y = codes.event(study.event[index:index+1].to(x.device))
        learner.observe(x[index], y[0])
    for i in range(120):
        teach(i)
    options = torch.where(study.text[120:,2] >= 0)[0][:320].view(-1,4) + 120
    lottery = torch.Generator().manual_seed(seed + 1137) if mode=="random" else None
    decisions = []
    for group in options.tolist():
        choice = select(learner, x[group], lottery)
        decisions.append(group[choice])
        teach(decisions[-1])
    if learner.updates != 200:
        raise RuntimeError("Unexpected teacher budget")
    return learner.fast, decisions


def run(root, trial, device):
    plan = json.loads((trial/"plan.json").read_text())
    if checksum(root/"origin.json") != plan["origin"]:
        raise ValueError("Changed components")
    parts = components(root, device)
    folder = trial / "inquiry"
    folder.mkdir(exist_ok=False)
    modes = ("random","uncertainty")
    files, decisions = {}, {}
    for seed in plan["seeds"]:
        exam = course(seed, 0)
        for mode in modes:
            key = f"{seed}-{mode}"
            head, decisions[key] = explore(parts, exam.study, seed, mode)
            out = {"first_"+k:v[None] for k,v in responses(parts[0],head,exam).items()}
            put(folder, key+".safetensors", out, files)
    save(folder/"sealed.json", dict(files=files, decisions=decisions))
    rows = {mode:[] for mode in modes}
    for seed in plan["seeds"]:
        exam = course(seed,0)
        for mode in modes:
            name = f"{seed}-{mode}.safetensors"
            if checksum(folder/name) != files[name]:
                raise ValueError("Forecasts changed")
            scores = _metrics(load_file(folder/name), "first", exam, 1)
            rows[mode].append({k:float(v) for k,v in scores.items()})
    save(folder/"results.json",dict(seeds=plan["seeds"],scores=rows))
    for mode in modes:
        print(mode, [r["command"] for r in rows[mode]])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("trial")
    cli.add_argument("--device",default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.root/args.trial, args.device)
