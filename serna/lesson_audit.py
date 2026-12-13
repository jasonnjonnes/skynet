"""Follow-up controls for learning through the shared circuits and online SGD."""
from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .lesson_study import (DEV, TEST, learn, lessons, grade, checksum, set_writer,
                           _arm, _versions, _verify, load_base, pristine, save)
from .gradient_control import GradientControl


RATES = (.03, .3, 3., 10.)


def evidence_only(memory, cues, effects):
    """Update the shared observation statistics while keeping both local heads fixed."""
    evidence = memory.evidence
    for cue, signed in zip(cues.unbind(1), effects.unbind(1), strict=True):
        evidence = evidence + cue[:, None] * signed[:, :, None]
    return replace(memory, evidence=evidence, count=memory.count+cues.size(1)), cues.new_zeros(len(cues))


def accuracy(curve, worlds):
    rows = [grade(c, w.truth, w.active) for w,c in zip(worlds,curve,strict=True)]
    return torch.tensor([row["curve"] for row in rows], dtype=torch.float64).mean(0)


def report(folder):
    original = json.loads((folder / "sealed.json").read_text())
    root = folder / "audit"
    sealed = json.loads((root / "sealed.json").read_text())
    curves = {}
    for arm in ("natural", "backprop", "sgd", "evidence"):
        prior = arm in ("natural","backprop")
        scores = []
        for i, seed in enumerate(TEST):
            path = (folder if prior else root) / f"{i}-{arm}.safetensors"
            if checksum(path) != (original if prior else sealed)["files"][path.name]:
                raise ValueError("Changed forecast")
            curve = load_file(path)["curve"]
            scores.append(accuracy(curve, lessons(seed)))
        curves[arm] = torch.stack(scores)
    result = {k: dict(curve=v.mean(0).tolist(), final=v[:, -1].tolist(),
              writer_wins=int((curves["natural"][:, -1] > v[:, -1]).sum())) for k,v in curves.items()}
    save(root / "results.json", result)
    print(result, flush=True)


def run(base, archive, output):
    plan = json.loads((output / "plan.json").read_text())
    origin = json.loads((output / "training.json").read_text())
    if plan["parent"] != base.identity or plan["exam"] != list(TEST) or plan["dev"] != DEV:
        raise ValueError("Mismatched original trial")
    locked = _versions(base)
    root = output / "audit"
    root.mkdir(exist_ok=False)
    save(root / "plan.json", dict(parent=base.identity, dev=DEV, exam=TEST, sgd=RATES,
         primary="focal accuracy after 16, original lessons, no circuit fitting"))
    sealed = {}
    with pristine(base), _arm(base, False, False):
        if set_writer(base, archive / "0-2048-loop") != origin["writer"]:
            raise ValueError("Unexpected writer")
        net, table = base.net, base.table
        net.skills.compose = False
        dev = lessons(DEV)
        performance = []
        for rate in RATES:
            _, curve = learn(net, table, dev, None, control=GradientControl(rate, optimizer="sgd"))
            performance.append(float(accuracy(curve, dev)[-1]))
        lr = RATES[performance.index(max(performance))]
        save(root / "development.json", dict(lr=lr, final=performance))
        print("SGD development", performance, lr, flush=True)
        for i, seed in enumerate(TEST):
            worlds = lessons(seed)
            initial = load_file(output / f"{i}-natural.safetensors")["curve"][0, :, 0]
            for name, control in (("sgd", GradientControl(lr, optimizer="sgd")),
                                  ("evidence", evidence_only)):
                _, curve = learn(net, table, worlds, None, control=control)
                if not torch.equal(initial, curve[0, :, 0]):
                    raise ValueError("Changed starting state")
                path = root / f"{i}-{name}.safetensors"
                save_file(dict(curve=curve), path)
                sealed[path.name] = checksum(path)
            print("Completed controls", i+1, flush=True)
    _verify(base, locked)
    save(root / "sealed.json", dict(parent=base.identity, files=sealed))
    report(output)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(90567)
    torch.use_deterministic_algorithms(True, warn_only=True)
    run(load_base(), args.archive, args.output)
