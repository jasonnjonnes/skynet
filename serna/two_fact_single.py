"""Matched one-read control trained directly on final destinations."""
import argparse
import json
from pathlib import Path
import time

from safetensors.torch import save_file
import torch

from .span_memory import decode, load_source
from .two_fact import FactNetwork, build_training, correct, encode, fit, score, texts
from .two_fact_audit import FIELDS, WORLDS, _counts, banks, cases


class SingleRead(FactNetwork):
    def read(self, bank, queries):
        # Keep the final-only trainer's return signature and skip the second lookup.
        return None, self.logits(self.lookup(bank, self.query(queries)))


@torch.inference_mode()
def audit(net, tok, panels, device):
    def write(field):
        return {key: net.write(encode(tok, texts(rows, field), device).reshape(len(rows), 3, -1))
                for key, rows in panels.items()}

    memories = banks(*(write(field) for field in FIELDS))
    predictions = {}
    for key, bank in memories.items():
        rows = panels.get(key, panels["standard"])
        queries = encode(tok, texts(rows, "questions"), device)
        _, logits = net.read(bank, queries)
        predictions[key] = decode(tok, logits)

    # The evaluator first sees gold labels after all predictions have been made.
    labels = {key: texts(rows, "answers") for key, rows in panels.items()}
    results = {k: dict(answers=score(v, labels.get(k, labels["standard"]))) for k, v in predictions.items()}
    worlds = [correct(predictions[k], labels[k]) for k in WORLDS]
    paired = [all(hits) for hits in zip(*worlds, strict=True)]
    results["counterfactual"] = dict(answers=_counts(paired, labels["standard"]))
    return results


def run(args):
    torch.set_num_threads(3)
    cache, tok = load_source(args.cache, args.device)
    x, q, _, answers = build_training(tok, args.device)
    data = (x, q, None, answers)
    panels = cases()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {}
    for seed in args.seeds:
        torch.manual_seed(seed)
        net = SingleRead(cache, tok).to(args.device)
        start = time.perf_counter()
        history = fit(net, data, seed, args.steps, auxiliary=False)
        elapsed = time.perf_counter() - start
        name = f"single-{seed}"
        save_file(net.state_dict(), args.output / f"{name}.safetensors")
        stats = audit(net.eval().requires_grad_(False), tok, panels, args.device)
        stats["training"] = dict(seed=seed, steps=args.steps, seconds=elapsed, loss=history,
                                 parameters=sum(p.numel() for p in net.parameters()))
        report[name] = stats
        print(name, round(elapsed, 2), history, {k: stats[k]["answers"] for k in
              ("standard", "nonce", "counterfactual", "reworded")}, flush=True)
        (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=360)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 41])
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    if args.steps < 1:
        p.error("Need at least one update")
    run(args)
