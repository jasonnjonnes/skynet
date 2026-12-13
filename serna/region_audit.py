"""Read-only ablations of regional information flow and revision behavior."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
import random
import re
from unittest.mock import patch

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from . import custom, grouped
from .custom import Event, REGIONS
from .custom_io import load_checkpoint
from .language import (_stories, _windows, _apply_language_weights, _overlay_report,
                       _precision, _device)
from .reading import paired_curriculum


def question_swaps(held):
    """Hold the passage fixed and ask about each of its two travelers."""
    for i, q in enumerate(held):
        if q.family != "location":
            continue
        travelers = re.findall(r"(\w+) (?:walked|went|headed) to the ", q.passage)
        person, other = sorted(travelers, key=lambda name: name not in q.question)
        if person not in q.question or other in q.question or held[i ^ 1].pair != q.pair:
            raise ValueError("Expected one target and a matched alternative")
        yield q
        yield replace(q, question=q.question.replace(person, other), answers=held[i ^ 1].answers)


def pair_inputs(tokenizer, seed, *, change_question=False):
    """Score the first token that differs. Never supply the distinguishing token."""
    _, held = paired_curriculum(seed, training_pairs=0)
    if change_question:
        held = list(question_swaps(held))

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    rows = []
    for i, q in enumerate(held):
        gold, foil = (encode(" " + v.answers[0]) + [tokenizer.token_to_id("<eos>")]
                      for v in (q, held[i ^ 1]))
        start = next(j for j, (u, v) in enumerate(zip(gold, foil)) if u != v)
        ids = [tokenizer.token_to_id("<bos>")] + encode(q.prompt) + gold[:start]
        rows.append((ids, gold[start], foil[start]))
    return rows


def summarize(logits, targets, foil):
    scores = logits.float()
    correct = scores.argmax(-1).eq(targets)
    result = dict(n=len(targets), correct=int(correct.sum()), loss=float(F.cross_entropy(scores, targets)))
    if foil is not None:
        i = torch.arange(len(targets))
        margins = scores[i, targets] - scores[i, foil]
        result.update(prefers_gold=int((margins > 0).sum()), ties=int((margins == 0).sum()),
                      both=int((margins.reshape(-1, 2) > 0).all(1).sum()),
                      mean_margin=float(margins.mean()),
                      changes=int((scores.argmax(-1).reshape(-1, 2).diff(dim=1) != 0).sum()))
    return result


@torch.inference_mode()
def evaluate(model, tokenizer, data, mode):
    device = model.tokens.weight.device
    pad = tokenizer.token_to_id("<pad>")
    vocab = tokenizer.get_vocab_size()
    outputs = {}
    targets, foils, depths, rates = [], [], [], []
    seen = 0
    paired = isinstance(data, list)
    for start in range(0, len(data), 4 if paired else 2):
        if paired:
            items = data[start:start+4]
            width = max(len(r[0]) for r in items)
            x = torch.tensor([r[0] + [pad]*(width-len(r[0])) for r in items], device=device)
            pick = torch.arange(width, device=device)[None] == (x.ne(pad).sum(1)-1)[:, None]
            targets.extend(r[1] for r in items)
            foils.extend(r[2] for r in items)
        else:
            batch = data[start:start+2].to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            pick = y != pad
            targets.extend(y[pick].tolist())
        valid = x.ne(pad)
        event = torch.full((len(x),), Event.SPEECH, device=device)
        with _precision(device):
            step = model.observe(x, event, model.initial_state(len(x)), update_memory=False,
                                 valid=valid, communicate=mode != "no_links")
            variants = {"learned": step.hidden}
            if mode == "normal":
                for i, h in enumerate(step.reasoning.drafts):
                    variants[f"depth_{i}"] = h
            for name, hidden in variants.items():
                scores = model.speech_logits(hidden[pick], vocab)
                outputs.setdefault(name, []).append(scores.float().cpu())
        depths.extend(step.reasoning.depth[pick].tolist())
        rates.append(((step.activity > 0) & valid[..., None, None, None, None]).sum((0,1,3)).cpu())
        seen += int(valid.sum()) * 2
    if not seen:
        raise ValueError("Provide at least one nonempty validation window")
    rates = sum(rates) / seen
    y = torch.tensor(targets)
    y2 = torch.tensor(foils) if foils else None
    return dict(scores={k:summarize(torch.cat(parts), y, y2) for k, parts in outputs.items()},
                depth_histogram=torch.bincount(torch.tensor(depths), minlength=4).tolist(),
                inactive_groups=int((rates == 0).sum()), always_active=int((rates == 1).sum()),
                firing=dict(zip(REGIONS, rates.mean((0,2)).tolist())))


@torch.inference_mode()
def handoff(model, tok, windows):
    """Score the identical suffix after one uninterrupted or two consecutive events."""
    device = model.tokens.weight.device
    pad, vocab = tok.token_to_id("<pad>"), tok.get_vocab_size()
    start = (windows.shape[1] - 1) // 2
    results = {}
    chunk = max(1, 512 // (windows.shape[1] - 1))
    for offset in range(0, len(windows), chunk):
        batch = windows[offset:offset + chunk].to(device)
        x, y = batch[:, :-1], batch[:, 1 + start:]
        mask = y.ne(pad)
        if not mask.any():
            continue
        event = torch.full((len(x),), Event.SPEECH, device=device)
        initial = model.initial_state(len(x))

        def read(tokens, state, write=False, mode="direct"):
            with _precision(device):
                return model.observe(tokens, event, state, valid=tokens.ne(pad), update_memory=write,
                                     handoff=mode)

        prefix = read(x[:, :start], initial, write=True).state
        for name, state in (
            ("unbroken", None), ("reset", initial),
            ("recurrence_and_broadcast", replace(initial, recurrence=prefix.recurrence)),
            ("recurrence", replace(initial, recurrence=prefix.recurrence)),
            ("broadcast_only", replace(initial, recurrence=prefix.recurrence)),
            ("legacy_carry", prefix),
            ("local_and_memory", replace(prefix, expected=initial.expected, subconscious=initial.subconscious)),
            ("local_and_prediction", replace(initial, recurrence=prefix.recurrence, expected=prefix.expected)),
            ("local_and_subconscious", replace(initial, recurrence=prefix.recurrence, subconscious=prefix.subconscious)),
            ("soft_context", replace(prefix, subconscious=prefix.subconscious * custom.SPEECH_FEEDBACK_GAIN)),
            ("speech_default", prefix),
            ("carry_no_memory", replace(prefix, fast_weights=initial.fast_weights)),
            ("carry", prefix),
        ):
            if state is None:
                hidden = read(x, initial).hidden[:, start:]
            elif name == "broadcast_only":
                scan = custom.recurrent_scan

                def reset(source, decay, previous, **kwargs):
                    return scan(source, decay, torch.zeros_like(previous), **kwargs)

                with patch.object(custom, "recurrent_scan", reset):
                    hidden = read(x[:, start:], state, mode="legacy").hidden
            else:
                mode = "legacy" if name in ("legacy_carry", "recurrence_and_broadcast") else "direct"
                hidden = read(x[:, start:], state, mode="auto" if name == "speech_default" else mode).hidden
            with _precision(device):
                scores = model.speech_logits(hidden[mask], vocab).float()
            record = results.setdefault(name, dict(n=0, correct=0, loss=0.))
            record["n"] += len(scores)
            record["correct"] += int(scores.argmax(1).eq(y[mask]).sum())
            record["loss"] += float(F.cross_entropy(scores, y[mask], reduction="sum"))
    for record in results.values():
        record["loss"] /= record["n"]
    return results


def run(args):
    device = _device(args.device)
    meta = _overlay_report(args.base, args.language)
    if "seed" in meta and meta["seed"] != args.seed:
        raise ValueError("Use the training seed to preserve the held-out split")
    print("Loading", meta["steps"], flush=True)
    model, _ = load_checkpoint(args.base, device)
    _apply_language_weights(model, args.language)
    # Training mode produces every counterfactual draft. No updates or dropout.
    model.train().requires_grad_(False)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        model.enable_batched()
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(0.86, torch.cuda.current_device())
    else:
        model.float()
        model.enable_batched()
    tok = Tokenizer.from_file(str(args.language / "tokenizer.json"))
    windows = _windows(_stories(args.validation), tok, 128)
    data = {"dialogue": windows[random.Random(args.seed).sample(range(len(windows)), min(32, len(windows)))],
            "pairs": pair_inputs(tok, args.seed),
            "questions": pair_inputs(tok, args.seed, change_question=True)}
    results = dict(step=meta["steps"], seed=args.seed)
    print("Ready", flush=True)
    scan = custom.recurrent_scan
    wide = grouped.grouped_signal

    def local(source, decay, previous, **kwargs):
        return source.float() * (1 - decay)

    def zero(block, x, activity):
        return torch.zeros_like(x)

    for mode in ("normal", "no_links", "no_history", "no_wide"):
        with patch.object(custom, "recurrent_scan", local if mode == "no_history" else scan), \
                patch.object(grouped, "grouped_signal", zero if mode == "no_wide" else wide):
            results[mode] = {k:evaluate(model, tok, v, mode) for k, v in data.items()}
        print(mode, {k:v["scores"] for k, v in results[mode].items()}, flush=True)
        args.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    parser.add_argument("--language", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.output.exists():
        parser.error("Use a fresh output file")
    run(options)
