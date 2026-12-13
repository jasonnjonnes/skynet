"""Export held-out decisions from the original sealed studies. No training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load

from serna.grounded_codes import Codes
from serna.grounded_readout import understand
from serna.grounded_world import course
from serna.lesson_baseline import correlation
from serna.lesson_grade import BUDGETS
from serna.recall_lessons import lessons


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified(path, digest):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return load(blob)


def snapshot(folder, name, manifest="sealed.json"):
    return verified(folder / name, read(folder / manifest)["files"][name])


def bits(row):
    return "".join("1" if n > 0 else "0" for n in row.tolist())


def rules(folder):
    yield ["seed", "stream", "lesson", "examples", "target", "writer", "adam", "sgd", "correlation"]
    for i, seed in enumerate(read(folder / "plan.json")["seeds"]):
        worlds = lessons(seed, unstructured=True)
        curves = [snapshot(folder, f"{i}-{arm}.safetensors")["curve"]
                  for arm in ("natural", "backprop", "sgd")]
        curves.append(torch.stack([correlation(w) for w in worlds]))
        for j, w in enumerate(worlds):
            for s, col in enumerate(w.active[:, 0].tolist()):
                for k, n in enumerate(BUDGETS):
                    yield [seed, s, j, n, bits(w.truth[s, :, col]),
                           *(bits(c[j, s, k, :, col]) for c in curves)]


def triple(event):
    return " ".join(map(str, event.tolist()))


def commands(folder):
    yield ["seed", "item", "study", "target", "writer", "adam", "sleep", "association"]
    plan = read(folder / "plan.json")
    origin = folder.parent / "origin.json"
    if hashlib.sha256(origin.read_bytes()).hexdigest() != plan["origin"]:
        raise ValueError("Grounded study origin mismatch")
    codes = Codes(**verified(folder.parent / "codes.safetensors", read(origin)["files"]["codes"]))
    for seed in plan["seeds"]:
        exam = course(seed, 0).commands
        panels = {key: [] for key in ("live", "restart", "after_l2", "all80")}
        for arm in ("natural", "adam", "sleep", "association"):
            label = f"{seed}-{arm}"
            stage = snapshot(folder, label + ".safetensors")
            state = snapshot(folder, label + "-state.safetensors", "awake.json")
            for key, phase in (("live", "first"), ("restart", "restart"), ("after_l2", "retained")):
                panels[key].append(stage[phase + "_commands_understand"][-1])
            # Read the saved long-term matrix again in this independent CPU process.
            restored = understand(codes, state["persistent"], exam.text, exam.scene)
            if not torch.equal(restored, panels["restart"][-1]):
                raise ValueError(f"Failed to reproduce restart for {label}")
            wide = folder / "demonstrations" / "unrestricted"
            panels["all80"].append(snapshot(wide, label + ".safetensors")["answers"])
        for key, rows in panels.items():
            for i, row in enumerate(zip(exam.event, *rows, strict=True)):
                yield [seed, i, key, *map(triple, row)]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("random", type=Path)
    cli.add_argument("trial", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("rules.csv", rules(args.random)), ("commands.csv", commands(args.trial))):
        with (args.output / filename).open("x", newline="", encoding="ascii") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
