"""Cache frozen Serena prefix states for matched, cheap prediction experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from safetensors.torch import save_file
from tokenizers import Tokenizer
import torch

from .custom import Event
from .custom_io import load_checkpoint
from .language import _apply_language_weights, _device, _overlay_report, _precision, _stories


def _held_out_rows(training, validation, tok):
    """Reject a validation chunk found at any offset of any training document."""
    candidates = {}
    chunks = set()
    for docs in validation:
        for doc in docs:
            if doc in training or doc in candidates:
                continue
            ids = tok.encode(doc, add_special_tokens=False).ids[:191]
            if len(ids) == 191:
                # The prefix has only 63 content tokens. BOS is not evidence of novelty.
                parts = (tuple(ids[:63]), tuple(ids[63:127]), tuple(ids[127:]))
                candidates[doc] = parts
                chunks.update(parts)

    # Index only possible validation chunks. Avoid materializing millions of
    # overlapping training windows. Short anchors only prefilter exact matches.
    anchors = {part[:8] for part in chunks}
    overlap = set()
    for doc in training:
        ids = tok.encode(doc, add_special_tokens=False).ids
        for i in range(len(ids) - 62):
            if tuple(ids[i:i+8]) not in anchors:
                continue
            for width in (63, 64):
                part = tuple(ids[i:i+width])
                if part in chunks:
                    overlap.add(part)
    return {doc: [tok.token_to_id("<bos>"), *parts[0], *parts[1], *parts[2]]
            for doc, parts in candidates.items() if overlap.isdisjoint(parts)}


def collect(data, tok, n=768, test=64, seed=31337):
    """One example per document. Three full chunks let us test temporal order."""
    rng = random.Random(seed)
    names = ("-dialogue.txt", ".txt")
    training = [_stories(data / ("train" + suffix)) for suffix in names]
    validation = [_stories(data / ("validation" + suffix)) for suffix in names]
    held = _held_out_rows(set(sum(training, [])), validation, tok)
    seen = set()
    rows = {"train": [], "test": []}
    bos = tok.token_to_id("<bos>")
    for split in rows:
        for source, suffix in enumerate(names):
            docs = training[source] if split == "train" else validation[source]
            rng.shuffle(docs)
            total = n if split == "train" else test
            selected = []
            for doc in docs:
                ids = ([bos] + tok.encode(doc, add_special_tokens=False).ids[:191]
                       if split == "train" else held.get(doc))
                if ids is None or len(ids) != 192:
                    continue
                parts = {tuple(ids[i:i+64]) for i in (0, 64, 128)}
                if len(parts) < 3 or parts & seen:
                    continue
                seen.update(parts)
                selected.append(ids)
                if len(selected) == total:
                    break
            if len(selected) < total:
                raise ValueError(f"{split} {suffix}: only {len(selected)} eligible rows")
            rows[split].extend(selected)
    return {k: torch.tensor(v) for k, v in rows.items()}


@torch.inference_mode()
def extract(model, tokens):
    parts = []
    device = model.tokens.weight.device
    for batch in tokens.split(8):
        prefix = batch[:, :64].to(device)
        event = torch.full((len(prefix),), Event.SPEECH, device=device)
        with _precision(device):
            step = model.observe(prefix, event, model.initial_state(len(batch)), update_memory=True)
        parts.append(dict(hidden=step.hidden[:, -1], mean=step.hidden.mean(1),
                          sub=step.state.subconscious, action=model.action_embedding(step.action),
                          predicted=step.state.expected))
    return {key: torch.cat([item[key].float().cpu() for item in parts]) for key in parts[0]}


def run(args):
    device = _device(args.device)
    meta = _overlay_report(args.base, args.language)
    tok = Tokenizer.from_file(str(args.language / "tokenizer.json"))
    ids = collect(args.data, tok, args.count, args.test, args.seed)
    print("Eligible windows", {k: v.shape for k, v in ids.items()}, flush=True)
    model, _ = load_checkpoint(args.base, device)
    _apply_language_weights(model, args.language)
    model.eval().requires_grad_(False)
    if device.type == "cpu":
        model.float()
    model.enable_batched()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(0.82, torch.cuda.current_device())
    cache = dict(embedding=model.tokens.weight[:tok.get_vocab_size()].float().cpu(),
                 event=model.event_type.weight[Event.SPEECH].float().cpu())
    for name, p in model.named_parameters():
        if name.startswith(("predictor.", "observation_latent.", "observe_projection.")):
            cache[name] = p.float().cpu()
    for key, rows in ids.items():
        print("Encoding", key, flush=True)
        cache[key + ".ids"] = rows
        for k, v in extract(model, rows).items():
            cache[key+"."+k] = v
    save_file({k: v.contiguous() for k, v in cache.items()}, args.output)
    info = dict(source=str(args.language.resolve()), seed=args.seed, step=meta["steps"],
                count=args.count, test=args.test, base_id=meta["base_id"],
                tokenizer_digest=hashlib.sha256((args.language/"tokenizer.json").read_bytes()).hexdigest(),
                source_digest=hashlib.sha256((args.language/"report.json").read_bytes()).hexdigest(),
                hashes={k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k, v in ids.items()})
    args.output.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    parser.add_argument("--language", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=768)
    parser.add_argument("--test", type=int, default=64)
    parser.add_argument("--seed", type=int, default=31337)
    options = parser.parse_args()
    if options.output.exists() or options.count < 1 or options.test < 1:
        parser.error("Choose a new path and positive counts")
    run(options)
