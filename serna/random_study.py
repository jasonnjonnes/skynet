"""Repeat the sealed rule comparison after removing balanced study blocks."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file

from .base import load_base
from .gradient_control import GradientControl
from .learner_generations import _versions, _verify
from .lesson_audit import accuracy
from .lesson_baseline import correlation
from .lesson_grade import summarize
from .lesson_study import TEST, checksum, learn, recall, set_writer, stack
from .pathway_exam import _arm
from .recall_inquiry import RecallPolicy
from .recall_lessons import lessons
from .uncapped_study import fingerprint, pristine, save


ARMS = ("natural", "backprop", "sgd")


def report(folder):
    sealed = json.loads((folder / "sealed.json").read_text())
    def read(i, name):
        path = folder / f"{i}-{name}.safetensors"
        if checksum(path) != sealed["files"][path.name]:
            raise ValueError("Changed forecasts")
        return load_file(path)
    records = {name: stack([read(i, name) for i in range(len(TEST))]) for name in ARMS}
    # Check that the matched design kept every private answer and every
    # masked reminder identical. The grader uses the original private keys.
    controls = {False: [], True: []}
    for i, seed in enumerate(TEST):
        original, random = lessons(seed), lessons(seed, unstructured=True)
        for a, b in zip(original, random, strict=True):
            same = all(torch.equal(getattr(a,k),getattr(b,k)) for k in
                       ("q", "truth", "active", "diagnostic", "hidden"))
            if not same or not torch.equal(a.x[:, 0], b.x[:, 0]):
                raise ValueError("Unmatched probes or experiences")
        for key, worlds in ((False, original), (True, random)):
            controls[key].append(accuracy(torch.stack([correlation(w) for w in worlds]), worlds))
    scores = summarize(records, TEST)
    scores["correlation"] = {
        name: torch.stack(controls[key]).mean(0).tolist()
        for key,name in ((False,"balanced"),(True,"random"))}
    scores["paired"]["sgd"] = summarize(
        dict(natural=records["natural"], backprop=records["sgd"]), TEST)["paired"]["plain"]
    save(folder / "results.json", scores)
    for name, row in scores["arms"].items():
        print(name, {k: round(100*row[k]["mean"], 2) for k in
             ("curve_8", "final", "recall_shared", "older_recall_shared",
              "recall_chosen", "recall_random", "seek", "diagnostic")})
    print("Correlation", scores["correlation"])


def run(base, archive, output):
    info = json.loads((output / "training.json").read_text())
    sgd = json.loads((output / "audit/development.json").read_text())
    policy_file = output / "inquiry.safetensors"
    if checksum(policy_file) != info["policy"]:
        raise ValueError("Policy mismatch")
    folder = output / "random"
    folder.mkdir(exist_ok=False)
    rates = dict(natural=None, backprop=info["calibration"]["false"]["lr"], sgd=sgd["lr"])
    save(folder / "plan.json", dict(parent=base.identity, seeds=TEST, rates=rates,
         policy=info["policy"], primary="random study, same anchors and private probes, no fit"))
    locked = _versions(base)
    sealed = {}
    start = perf_counter()
    with pristine(base):
        if set_writer(base, archive / "0-2048-loop") != info["writer"]:
            raise ValueError("Unmatched writer")
        net, table = base.net, base.table
        policy = RecallPolicy.load(policy_file, table.device)
        initial = fingerprint(policy)
        with _arm(base, False, False):
            net.skills.compose = False
            for i, seed in enumerate(TEST):
                worlds = lessons(seed, unstructured=True)
                shared = None
                for arm in ARMS:
                    rate = rates[arm]
                    update = None if rate is None else GradientControl(
                        rate, optimizer="sgd" if arm == "sgd" else "adam")
                    links, curve = learn(net, table, worlds, None, control=update)
                    rows = recall(net, table, links, worlds, policy, seed, shared)
                    if arm == "natural":
                        shared = rows["actions"]
                    path = folder / f"{i}-{arm}.safetensors"
                    save_file(dict(curve=curve, **rows), path)
                    sealed[path.name] = checksum(path)
                    del links
                print("Sealed random curriculum", i+1, round(perf_counter()-start, 1), flush=True)
            if initial != fingerprint(policy) or fingerprint(net.writer) != info["state"]:
                raise ValueError("Changed learning policy")
    _verify(base, locked)
    save(folder / "sealed.json", dict(parent=base.identity, files=sealed))
    report(folder)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(90567)
    torch.use_deterministic_algorithms(True, warn_only=True)
    run(load_base(), args.archive, args.output)
