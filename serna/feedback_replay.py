"""Counterbalanced A-B-A-B replay of practice data only. No repeat within one trajectory."""
import argparse
import itertools
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from .feedback_trial import TRAIN, dump, get, inputs, play

SPAN = 6


def order(switch, a, b):
    """Use twelve distinct tasks per regime in each independent replay."""
    if min(switch, TRAIN-switch) < 2*SPAN:
        raise ValueError("Need two disjoint task sets per regime")
    def chunk(base, side):
        start = base + SPAN*side
        return list(range(start, start+SPAN))
    return chunk(0,a) + chunk(switch,b) + chunk(0,1-a) + chunk(switch,1-b)


def comparison(first, again):
    """Average the fits and order permutations inside each independent stream."""
    a, b = (x.mean(axis=(0, 1, 3)) for x in (first, again))
    gain = b-a
    rng = np.random.default_rng(719292)
    samples = rng.choice(gain, size=(5000, len(gain)))
    lo, hi = np.quantile(samples.mean(1), [.025, .975])
    return dict(first=float(a.mean()), return_visit=float(b.mean()), difference=float(gain.mean()),
                interval=[float(lo),float(hi)], streams=len(gain))


@torch.inference_mode()
def run(root):
    # Only the evaluator knows which earlier trials had each condition.
    schedule = get(root,"schedule")
    scores = load_file(root/"reward-table.safetensors")
    names = ("joint", "native", "activity", "average", "sham")
    traces = {name:[] for name in names}
    for seed, h, x in inputs(root, slice(0, TRAIN)):
        actual = scores[seed]
        results = {k:[] for k in names}
        for a,b in itertools.product([0,1], repeat=2):
            idx = torch.tensor([order(sc["switch"],a,b) for sc in schedule])
            streams = torch.arange(len(schedule))
            native = h[streams[:,None],idx]
            activities = x[streams[:,None],idx]
            packets = actual[streams[:,None],idx]

            def reward(t,action):
                return packets[streams,t,action]

            for name in names:
                # Each call starts with a new, empty critic. No phase flags.
                choices, _ = play(name,native,activities,feedback=reward)
                selected = packets.gather(2,choices[...,None]).squeeze(-1)
                results[name].append(selected.numpy())
        for name in names:
            traces[name].append(results[name])

    report = {}
    for name, rows in traces.items():
        series = np.asarray(rows, dtype=np.float64)
        initial, later = series[..., SPAN:2*SPAN], series[..., 3*SPAN:4*SPAN]
        report[name] = {label:comparison(initial[...,s],later[...,s]) for label,s in
                        (("first_two",slice(2)), ("last_four",slice(2,None)), ("all",slice(None)))}
        report[name]["by_position"] = [comparison(initial[...,i:i+1],later[...,i:i+1]) for i in range(SPAN)]
        # Compare improvements *after* the first decision on each visit.
        report[name]["gain_after_entry"] = comparison(initial[...,1:]-initial[...,:1],
                                                        later[...,1:]-later[...,:1])
        print(name,report[name]["first_two"],report[name]["all"])
    dump(root/"recovery-detail.json",report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    torch.set_num_threads(3)
    run(parser.parse_args().store)
