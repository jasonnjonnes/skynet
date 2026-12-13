"""Single-load regional evaluation. No updates to the original checkpoint."""
import argparse
import json
from pathlib import Path

import torch

from .custom_io import load_checkpoint
from .language import _apply_language_weights, _overlay_report
from .span_memory import load_source
from .feedback_gate import run_loaded


def run(args):
    torch.set_num_threads(3)
    cache, tok = load_source(args.cache, "cpu")
    info = json.loads(args.cache.with_suffix(".json").read_text())
    language = Path(info["source"])
    _overlay_report(args.base, language)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(.76)
    print("Loading frozen regional model", flush=True)
    model, _ = load_checkpoint(args.base, torch.device("cuda"))
    _apply_language_weights(model, language)
    model.eval().requires_grad_(False)
    model.enable_batched()
    torch.cuda.empty_cache()
    if not args.bridge_only:
        run_loaded(model, cache, tok, args.output / "feedback.json")
    if args.writers is not None:
        from .memory_bridge import experiment
        print("Evaluating memory with the regional speech head", flush=True)
        experiment(model, cache, tok, args.writers, args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--writers", type=Path)
    p.add_argument("--bridge-only", action="store_true")
    run(p.parse_args())
