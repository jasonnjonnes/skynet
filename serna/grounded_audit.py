"""Test all ordered participant pairs from 80 objects, with no six-object scene hint."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .grounded_demonstrations import demonstrations
from .grounded_learning import components, Learner
from .grounded_readout import understand
from .grounded_study import put, teach
from .grounded_world import course
from .lesson_study import checksum
from .uncapped_study import save


def unrestricted(codes, head, text):
    scene = torch.arange(80, device=head.device).expand(len(text),-1)
    return understand(codes,head,text.to(head.device),scene).cpu()


def run(root, trial, device, repeat):
    plan = json.loads((trial/"plan.json").read_text())
    if checksum(root/"origin.json") != plan["origin"]:
        raise ValueError("Changed codebook")
    src = trial/"demonstrations" if repeat else trial
    hashes = json.loads((src/"sealed.json").read_text())["files"]
    folder = src/"unrestricted"
    folder.mkdir(exist_ok=False)
    parts = components(root,device)
    files = {}
    if not repeat:
        states = json.loads((trial/"awake.json").read_text())["files"]
    for seed in plan["seeds"]:
        exam = course(seed,0)
        for arm in plan["arms"]:
            key = f"{seed}-{arm}"
            if repeat:
                # The no-naming study stored predictions only. Recompute the
                # final head, requiring agreement with the original responses.
                m = Learner(*parts,arm,lr=plan["lr"])
                teach(m,parts[0],demonstrations(exam),[0,100,200,300,400])
                head = m.fast
            else:
                name = key+"-state.safetensors"
                if checksum(trial/name) != states[name]:
                    raise ValueError("Changed matrix")
                head = load_file(trial/name,device=device)["first"]
            name = key+".safetensors"
            if checksum(src/name) != hashes[name]:
                raise ValueError("Changed forecasts")
            original = load_file(src/name)["first_commands_understand"][-1]
            standard = understand(parts[0],head,exam.commands.text.to(device),
                                  exam.commands.scene.to(device)).cpu()
            if not torch.equal(original, standard):
                raise RuntimeError("Could not reproduce the six-object responses")
            answers = unrestricted(parts[0], head, exam.commands.text)
            put(folder,name,dict(answers=answers),files)
        print(seed, "matched",flush=True)
    save(folder/"sealed.json", dict(files=files))
    scores = {}
    for arm in plan["arms"]:
        rows = []
        for seed in plan["seeds"]:
            name = f"{seed}-{arm}.safetensors"
            if checksum(folder/name) != files[name]:
                raise ValueError("Changed predictions")
            predictions = load_file(folder/name)["answers"]
            correct = (predictions==course(seed,0).commands.event).all(-1)
            rows.append([float(correct.double().mean()),float(correct.view(-1,2).all(-1).double().mean())])
        scores[arm] = dict(by_seed=rows,mean=torch.tensor(rows).mean(0).tolist())
        print(arm,scores[arm]["mean"])
    save(folder/"results.json", dict(arms=scores,metrics=["command","pair"],seeds=plan["seeds"]))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("trial")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--demonstrations",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.root/args.trial, args.device, args.demonstrations)
