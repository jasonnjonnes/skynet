"""Cross-fit suppression gates on the previous frozen network's paired interventions."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .feedback_gate import SEEDS, DOMAINS, GROUP, fit
from .feedback_summary import paired_range


def run(cache_path, regional, output):
    torch.set_num_threads(2)
    meta = json.loads(cache_path.with_suffix(".json").read_text())
    report = json.loads(regional.read_text())
    if any(report["cache"][k] != meta[k] for k in ("source_digest", "hashes")):
        raise ValueError("Mismatched frozen states and paired feedback outcomes")
    cache = load_file(cache_path)
    x = torch.cat((cache["test.sub"], cache["test.predicted"]), 1)
    # Use the initial checkpoint only. None of the earlier short adaptations
    # supply labels, trainable parameters or inputs to the gate.
    def outcome(field):
        return torch.tensor([val for name in DOMAINS for val in report["initial"][name][field]["losses"]])
    on, muted, shuffled = map(outcome, ("correct", "zero_both", "shuffle_both"))
    if x.size(0) != len(on) or len(on) % (8*GROUP):
        raise ValueError("Need four whole folds per domain")
    fold = torch.arange(len(on)) // GROUP % 4
    predicted = torch.empty(len(SEEDS), len(on))
    for i in range(4):
        train = fold.ne(i)
        for row, seed in enumerate(SEEDS):
            gate = fit(x[train], (muted-on)[train], seed)
            predicted[row, ~train] = gate(x[~train])
    enabled = predicted > 0
    permuted = enabled.view(len(SEEDS), -1, GROUP).roll(1, 2).reshape_as(enabled)
    selected = torch.where(enabled, on, muted)
    controls = dict(always_on=on, muted=muted, shuffled=shuffled,
                    shuffled_decisions=torch.where(permuted, on, muted))
    result = dict(seeds=SEEDS, fold=fold.tolist(), predictions=predicted.tolist(), domains={})
    for i, domain in enumerate(DOMAINS):
        sl = slice(i * (len(on)//2), (i+1) * (len(on)//2))
        deltas = {k: paired_range((selected-v)[:, sl].tolist()) for k, v in controls.items()}
        result["domains"][domain] = dict(nll=float(selected[:, sl].double().mean()),
            rates=enabled[:, sl].float().mean(1).tolist(), gated_minus_control=deltas)
        print(domain, result["domains"][domain])
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--regional", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    run(args.cache, args.regional, args.output)
