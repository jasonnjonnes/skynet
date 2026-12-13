"""Online language study. Run --grade in a new interpreter after all predictions are written."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file, save_file

from .grounded_codes import Codes
from .grounded_grade import ARMS, grade
from .grounded_learning import components, Learner
from .grounded_readout import say, understand
from .grounded_world import course
from .lesson_study import checksum
from .uncapped_study import fingerprint, save


SEEDS = [76213, 76219, 76223, 76243]
BUDGETS = [0, 100, 200, 400, 600, 800]


@torch.no_grad()
def responses(codes, weight, exam):
    out = {}
    for panel in ("words", "commands"):
        batch = getattr(exam, panel)
        device = weight.device
        out[panel+"_understand"] = understand(
            codes, weight, batch.text.to(device), batch.scene.to(device)).cpu()
        out[panel+"_say"] = say(codes, weight, batch.event.to(device)).cpu()
    return out


def teach(model, codes, exam, budgets):
    x = codes.text(exam.study.text.to(codes.words.device))
    y = codes.event(exam.study.event.to(codes.words.device))
    history = []
    start = 0
    for end in budgets:
        for i in range(start, end):
            model.observe(x[i], y[i])
            if model.mode == "sleep" and (i+1) % 100 == 0:
                model.sleep(x[i-23:i+1], y[i-23:i+1])
        history.append(responses(codes, model.fast, exam))
        start = end
    if not model.fast.isfinite().all() or not model.persistent.isfinite().all():
        raise RuntimeError("Invalid learned weights")
    return {k:torch.stack([step[k] for step in history]) for k in history[0]}


def calibrate(parts):
    dev = course(619, 0)
    scores = []
    for lr in (.0003, .003, .03):
        m = Learner(*parts, "adam", lr=lr)
        answers = teach(m, parts[0], dev, [800])
        metrics = {p:float((answers[p+"_understand"][0] == getattr(dev,p).event)
                           .all(-1).double().mean()) for p in ("words","commands")}
        scores.append(dict(lr=lr, **metrics))
    return max(scores, key=lambda r:r["words"]+r["commands"])["lr"], scores


def put(folder, name, values, files):
    path = folder/name
    if path.exists():
        raise FileExistsError(path)
    save_file({key:v.contiguous() for key,v in values.items()}, path)
    files[name] = checksum(path)


def run(root, folder, device):
    folder.mkdir(exist_ok=False)
    parts = components(root, device)
    codes, writer, verifier = parts
    before = fingerprint(writer), fingerprint(verifier)
    lr, dev = calibrate(parts)
    print("Development scores", dev, "Adam lr", lr, flush=True)
    plan = dict(seeds=SEEDS, budgets=BUDGETS, arms=ARMS, lr=lr, dev_seed=619, dev=dev,
                origin=checksum(root/"origin.json"), frozen=before, device=device)
    save(folder/"plan.json", plan)
    files = {"plan.json":checksum(folder/"plan.json")}
    stats = {}
    for seed in SEEDS:
        a,b = course(seed,0),course(seed,1)
        for arm in ARMS:
            t = monotonic()
            label = f"{seed}-{arm}"
            live = Learner(*parts, arm, lr=lr)
            first = teach(live, codes, a, BUDGETS)
            state = {"first":live.fast.detach().cpu().clone(),
                     "persistent":live.persistent.detach().cpu().clone()}
            second = teach(live, codes, b, BUDGETS)
            state["second"] = live.fast.detach().cpu().clone()
            retained = {k:v[None] for k,v in responses(codes, live.fast, a).items()}
            fresh = Learner(*parts, arm, lr=lr)
            cold = teach(fresh, codes, b, BUDGETS)
            if (live.updates, fresh.updates) != (1600,800):
                raise RuntimeError("Incomplete course")
            data = {stage+"_"+k:v for stage,values in (
                ("first",first), ("second",second), ("cold",cold), ("retained",retained))
                for k,v in values.items()}
            put(folder, label+"-awake.safetensors", data, files)
            put(folder, label+"-state.safetensors", state, files)
            stats[label] = dict(live=live.sleeps, fresh=fresh.sleeps, seconds=monotonic()-t)
            print(label, round(monotonic()-t,1), "s,", len(live.sleeps)+len(fresh.sleeps),
                  "sleep updates", flush=True)
            del live, fresh
    if before != (fingerprint(writer),fingerprint(verifier)):
        raise RuntimeError("Shared weights changed")
    save(folder/"awake.json", dict(files=files, stats=stats))


def restart(root, folder):
    awake = json.loads((folder/"awake.json").read_text())
    for name, digest in awake["files"].items():
        if checksum(folder/name) != digest:
            raise ValueError("Changed trial input "+name)
    plan = json.loads((folder/"plan.json").read_text())
    origin = json.loads((root/"origin.json").read_text())
    if (plan["origin"] != checksum(root/"origin.json")
            or origin["files"]["codes"] != checksum(root/"codes.safetensors")):
        raise ValueError("Changed codebook")
    codes = Codes(**load_file(root/"codes.safetensors"))
    files, check = {}, {}
    for seed in plan["seeds"]:
        a = course(seed, 0)
        for arm in plan["arms"]:
            label = f"{seed}-{arm}"
            weights = load_file(folder/(label+"-state.safetensors"))
            slow = responses(codes, weights["persistent"], a)
            fast = responses(codes, weights["first"], a)
            data = load_file(folder/(label+"-awake.safetensors"))
            check[label] = {k:int((v != data["first_"+k][-1]).any(-1).sum()) for k,v in fast.items()}
            data.update({"restart_"+k:v[None] for k,v in slow.items()})
            put(folder, label+".safetensors", data, files)
    save(folder/"sealed.json", dict(files=files, full_snapshot_differences=check))
    results = grade(folder)
    save(folder/"results.json", results)
    for arm, scores in results["arms"].items():
        print(arm, {m:[round(v*100,2) for v in scores["first"][m]["mean"]]
                    for m in ("vocab","command","pair","say_command")})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("trial")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--grade",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.grade:
        restart(args.root, args.root/args.trial)
    else:
        run(args.root, args.root/args.trial, args.device)
