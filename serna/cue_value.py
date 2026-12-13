"""Retrospective value of seeing two more features in a sealed cue pilot."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from .continuous_worlds import curriculum, SEEDS
from .cue_pilot import LANES, REPEATS, MODES
from .cue_report import _load


def groups(strength):
    """Reserve five looks per lane. No questions, answers or full cues here."""
    if strength.ndim != 3 or strength.shape[1] != 15 or not strength.isfinite().all():
        raise ValueError("Expected finite [runs, 15 earlier worlds, lanes] strengths")
    rank = strength.argsort(dim=1, stable=True).argsort(dim=1)
    return {name: (rank // 5 == i) for i, name in enumerate(("low", "middle", "high"))}


def analyze(folder):
    plan = json.loads((folder / "plan.json").read_text())
    sealed = json.loads((folder / "sealed.json").read_text())
    if (plan["parent"] != sealed["parent"] or plan["modes"] != list(MODES)
            or plan["seeds"] != list(SEEDS[:REPEATS]) or plan["lanes"] != LANES):
        raise ValueError("Incompatible reminder study")
    data = [_load(folder, i) for i in range(REPEATS)]
    partial, full = MODES.index("partial"), MODES.index("full")
    strength = torch.stack([r["strength"][:, partial] for r in data])
    choices = groups(strength)

    # Only the grader learns the original task's focal output and answer.
    correct = []
    for i, record in enumerate(data):
        trials = []
        for j, world in enumerate(curriculum(i, lanes=LANES)[:15]):
            col = world.active[:, None, :1].expand(-1, world.q.size(1), -1)
            target = world.truth.gather(-1, col) > 0
            scores = record["scores"][j, [partial, full]]
            answers = scores.gather(-1, col.expand_as(scores[..., :1])) > 0
            trials.append((answers == target).squeeze(-1))
        correct.append(torch.stack(trials))
    before, after = torch.stack(correct).unbind(2)
    delta = after.double().mean(-1) - before.double().mean(-1)
    baseline = before.double().mean()
    # Expected gain of selecting exactly five uniformly, without replacement.
    random_gain = delta.mean((1, 2)) / 3
    result = dict(partial=float(baseline), full=float(after.double().mean()),
                  uniform=float(baseline + random_gain.mean()),
                  corrected=int((after & ~before).sum()), lost=int((before & ~after).sum()),
                  improved=int((delta > 0).sum()), unchanged=int((delta == 0).sum()),
                  worsened=int((delta < 0).sum()), groups={})
    for name, selected in choices.items():
        gain = (delta * selected).mean((1, 2))
        result["groups"][name] = dict(
            n=int(selected.sum()), familiarity=float(strength[selected].double().mean()),
            partial=float(before[selected].double().mean()), full=float(after[selected].double().mean()),
            on_selected=float(delta[selected].mean()), accuracy=float(baseline + gain.mean()),
            vs_uniform_by_seed=(gain - random_gain).tolist())
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    torch.set_num_threads(2)
    print(json.dumps(analyze(cli.parse_args().folder), indent=2, allow_nan=False))
