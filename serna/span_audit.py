"""Restart test for the open-vocabulary fast-weight reader."""
import argparse
from pathlib import Path
import json

import torch
from safetensors.torch import load_file, save_file

from .memory_challenge import challenges
from .span_memory import (decode, load_source, make_model, metrics, passages, questions,
                          unique_passages)


def panels(n, seed):
    real = challenges(n, seed)
    real["stale"] = challenges(n, seed, stale=True)["standard"]
    real["rotated"] = challenges(n, seed, rotate=True)["standard"]
    return real


def load_writer(cache, tok, device, directory, name):
    model = make_model(cache, tok, device, additive=name.startswith("add-"))
    model.load_state_dict(load_file(directory / f"{name}.safetensors", device=str(device)))
    return model.eval().requires_grad_(False)


def write_events(model, tok, texts, device):
    events = passages(tok, texts, device)
    mid = events.size(1)//2
    # Incremental write after the first two sentences. No question at either write.
    first = model.write(events[:, :mid])
    return model.write(events[:, mid:], first)


@torch.no_grad()
def run(args):
    torch.set_num_threads(3)
    cache, tok = load_source(args.cache, args.device)
    data = panels(args.count, args.seed)
    if args.stage == "write":
        args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    for name in args.models:
        model = load_writer(cache, tok, args.device, args.models_dir, name)
        path = args.output / f"{name}.safetensors"
        if args.stage == "write":
            weights = {k: write_events(model, tok, unique_passages(rows), args.device) for k, rows in data.items()}
            save_file(weights, path, metadata={"seed": str(args.seed), "count": str(args.count)})
            print(name, "wrote", path.name, flush=True)
            continue
        # Only neural matrices pass between the writer and the reader. The
        # evaluator rebuilds questions and labels, neither is stored in the file.
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            if f.metadata() != {"seed": str(args.seed), "count": str(args.count)}:
                raise ValueError("Audit conditions changed")
        stored = load_file(path, device=args.device)
        std = stored["standard"]
        stored.update(shuffled=std.roll(1, 0), empty=torch.zeros_like(std))
        record = {}
        for k, memory in stored.items():
            rows = data.get(k, data["standard"])
            query = questions(tok, [q.question for q in rows], args.device)
            scores, confidence = model.read(memory, query)
            guesses = decode(tok, scores)
            record[k] = metrics(rows, guesses)
            record[k]["confidence"] = float(confidence.mean())
            if k in ("rotated", "stale"):
                record[k+"_against_current"] = metrics(data["standard"], guesses)
        print(name, {k: (r["complete"], r["exact"]) for k, r in record.items()}, flush=True)
        results[name] = record
    if results:
        with (args.output/"report.json").open("x") as f:
            json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["write", "recall"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=80)
    p.add_argument("--seed", type=int, default=881)
    p.add_argument("--models", nargs="+", default=[f"{m}-{s}" for s in (7, 19, 41) for m in ("add", "delta")])
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    run(p.parse_args())
