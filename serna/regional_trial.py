"""Short matched trials on Serena's real feedback pathways. No checkpoint is saved."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from .contrastive import encode, schedule, score
from .custom import Event
from .custom_io import load_checkpoint
from .event_bank import EventBank
from .event_cache import extract
from .event_eval import metrics
from .events import event_objective
from .language import _apply_language_weights, _device, _overlay_report, _precision

PATHS = ("reconsider.", "core_to_subconscious.", "consolidate.", "context_input.",
         "predictor.", "prediction_input.", "error_input.")


@torch.inference_mode()
def evaluate(model, ids, vocab, vectors):
    """Swap only feedback within domain, preserving history, tokens and fast weights."""
    model.eval()
    rows, future = {}, []
    for window in ids.split(8):
        event = torch.full((len(window),), Event.SPEECH, device=window.device)
        empty = model.initial_state(len(window))
        with _precision(window.device):
            first = model.observe(window[:, :64], event, empty, handoff="direct").state
            future.append(first.expected)
            for label, state in (
                ("correct", first),
                ("shuffle_pred", replace(first, expected=first.expected.roll(1, 0))),
                ("shuffle_sub", replace(first, subconscious=first.subconscious.roll(1, 0))),
                ("shuffle_both", replace(first, subconscious=first.subconscious.roll(1, 0),
                                         expected=first.expected.roll(1, 0))),
                ("zero_both", replace(first, subconscious=empty.subconscious, expected=empty.expected))):
                step = model.observe(window[:, 64:128], event, state, update_memory=False)
                rows.setdefault(label, []).append(metrics(model, step.hidden, window[:, 65:129], vocab))
    result = score(torch.cat(future), vectors)
    for key, values in rows.items():
        for name, batch in zip(("dialogue", "stories"), torch.cat(values).chunk(2)):
            nll, acc = batch.double().unbind(1)
            result[name][key] = dict(nll=float(nll.mean()), accuracy=float(acc.mean()), losses=nll.tolist())
    return result


def adapt(model, params, batches, ids, tok, lr, bank):
    model.train()
    opt = torch.optim.AdamW(params, lr=lr)
    costs, norms = [], []
    for idx in batches:
        domain = "dialogue" if idx[0].item() < len(ids)//2 else "stories"
        data = ids[idx.to(ids.device)]
        opt.zero_grad(set_to_none=True)
        x, y = data[:, :128], data[:, 1:129]
        with _precision(ids.device):
            logits, review, stream = event_objective(model, x, y, tok.get_vocab_size(),
                                                     tok.token_to_id("<pad>"), 64, bank, domain)
            ce = F.cross_entropy(logits.transpose(1, 2), y)
            aux = stream.prediction_error / stream.transitions.clamp_min(1)
            loss = ce + review + .02 * stream.regulation + .05 * aux
        loss.backward()
        norms.append(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
        opt.step()
        costs.append(torch.stack((ce.detach(), aux.detach())))
        del logits, review, stream, ce, aux, loss
    return dict(costs=torch.stack(costs).tolist(), grad_norms=torch.stack(norms).tolist())


def refresh(cache, meta, path, clean, model):
    """Recompute validation features only after tightening the split filter."""
    ids = load_file(clean)
    if not torch.equal(ids["train.ids"], cache["train.ids"]):
        raise ValueError("Training set changed. Rebuild the entire cache.")
    val = ids["test.ids"]
    if val.shape != cache["test.ids"].shape:
        raise ValueError("Inconsistent number of tests")
    cache["test.ids"] = val
    for k, v in extract(model, val).items():
        cache["test."+k] = v
    meta["hashes"]["test"] = hashlib.sha256(val.numpy().tobytes()).hexdigest()
    save_file({k: v.contiguous() for k, v in cache.items()}, path)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def run(args):
    torch.set_num_threads(3)
    device = _device(args.device)
    meta = json.loads(args.cache.with_suffix(".json").read_text())
    overlay = Path(meta["source"])
    _overlay_report(args.base, overlay)
    tok = Tokenizer.from_file(str(overlay / "tokenizer.json"))
    cache = load_file(args.cache)
    bank = EventBank.from_cache(args.cache, overlay, device)
    print("Loading original Serena", flush=True)
    model, _ = load_checkpoint(args.base, device)
    _apply_language_weights(model, overlay)
    model.eval().requires_grad_(False)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.86)
    else:
        model.float()
    model.enable_batched()
    if args.clean_ids:
        refresh(cache, meta, args.refreshed, args.clean_ids, model)
    train, test = cache["train.ids"].to(device), cache["test.ids"].to(device)
    if len(test) % 16 or args.batch > len(train)//2:
        raise ValueError("Need 8-way test groups and a full training batch")
    vectors = encode(bank.target, test)
    params = {name: p for name, p in model.named_parameters() if name.startswith(PATHS)}
    for p in params.values():
        p.data = p.data.float()
        p.requires_grad_(True)
    start = {k: p.detach().clone() for k, p in params.items()}
    report = dict(cache=meta, updated=list(params), parameters=sum(p.numel() for p in params.values()),
                  steps=args.steps, lr=args.lr, batch=args.batch, trials=[])
    print("Evaluating", report["parameters"], flush=True)
    report["initial"] = evaluate(model, test, tok.get_vocab_size(), vectors)
    for seed in args.seeds:
        batches = schedule(len(train)//2, args.batch, args.steps, seed)
        for arm, objective in (("cosine", None), ("bank", bank)):
            with torch.no_grad():
                for k, p in params.items():
                    p.copy_(start[k])
            torch.manual_seed(seed)
            before = time.perf_counter()
            trial = adapt(model, list(params.values()), batches, train, tok, args.lr, objective)
            trial.update(seed=seed, arm=arm, training_seconds=time.perf_counter()-before)
            trial["scores"] = evaluate(model, test, tok.get_vocab_size(), vectors)
            report["trials"].append(trial)
            print(seed, arm, round(trial["training_seconds"], 2),
                  [(v["top1"], v["correct"]["nll"], v["shuffle_both"]["nll"] - v["correct"]["nll"])
                   for v in trial["scores"].values()], flush=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--clean-ids", type=Path)
    p.add_argument("--refreshed", type=Path)
    p.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 41])
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    if args.output.exists() or min(args.steps, args.batch, args.lr) <= 0:
        p.error("Choose a fresh path and positive training parameters")
    if args.clean_ids and (not args.refreshed or args.refreshed.exists()):
        p.error("Need an unused --refreshed path with --clean-ids")
    run(args)
