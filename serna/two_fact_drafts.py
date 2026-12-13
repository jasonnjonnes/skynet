"""Capture actual regional drafts before revision. Only questions enter this forward pass."""
import argparse
import hashlib
import json
from pathlib import Path

from safetensors.torch import save_file
from tokenizers import Tokenizer
import torch

from .custom import Event
from .custom_io import load_checkpoint
from .language import _apply_language_weights, _overlay_report, _precision
from .memory_bridge import prompts
from .two_fact_data import episodes


def query_set():
    # The question vocabulary is small. Cache a single causal draft for each
    # string independently of the episodic weights, link labels and answers.
    return sorted({q for split in ("train", "standard", "new_colors", "reworded")
                   for row in episodes(256, 3212, split=split) for q in row.questions})


@torch.inference_mode()
def capture(model, tok, titles):
    device = model.tokens.weight.device
    seqs = prompts(tok, titles)
    pad = tok.token_to_id("<pad>")
    width = max(map(len, seqs))
    x = torch.tensor([r + [pad]*(width-len(r)) for r in seqs], device=device)
    drafts = []
    for ids in x.split(8):
        speech = torch.full((len(ids),), Event.SPEECH, device=device)
        with _precision(device):
            item = model.observe(ids, speech, model.initial_state(len(ids)), valid=ids.ne(pad),
                                 handoff="direct", update_memory=False, max_revisions=0)
        drafts.append(item.reasoning.drafts[0].float().cpu())
    return {"initial": torch.cat(drafts), "valid": x.ne(pad).cpu(),
            "table": model.tokens.weight[:tok.get_vocab_size()].detach().float().cpu().clone(),
            **{"reasoner."+k:v.detach().float().cpu().clone() for k, v in model.reasoner.state_dict().items()}}


def run(args):
    torch.set_num_threads(3)
    info = json.loads(args.cache.with_suffix(".json").read_text())
    folder = Path(info["source"])
    if hashlib.sha256((folder/"report.json").read_bytes()).hexdigest() != info["source_digest"]:
        raise ValueError("Mismatched source")
    _overlay_report(args.base, folder)
    tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
    titles = query_set()
    torch.cuda.set_per_process_memory_fraction(.75)
    print("Loading frozen regional model for", len(titles), "distinct questions", flush=True)
    model, _ = load_checkpoint(args.base, torch.device("cuda"))
    _apply_language_weights(model, folder)
    model.eval().requires_grad_(False)
    model.enable_batched()
    torch.cuda.empty_cache()
    print("Collecting final normalized states before reasoning", flush=True)
    data = capture(model, tok, titles)
    save_file(data, args.output, metadata={"questions":json.dumps(titles), "digest":info["source_digest"]})
    print(data["initial"].shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new draft file")
    run(args)
