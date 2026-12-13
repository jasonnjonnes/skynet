"""Evaluate speech state on matched held-out continuations and memory-only questions."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from . import checkpoint_eval
from .custom import Event
from .custom_io import load_checkpoint
from .language import _apply_language_weights, _device, _overlay_report, _precision, _stories
from .question_probe import generate
from .reading import paired_curriculum
from .region_audit import question_swaps


def held_out(tokenizer, training, validation, seed, count):
    """Use at most one complete 128-token window per distinct held-out document."""
    seen = {doc for path in training for doc in _stories(path)}
    # Eliminate token-identical prefixes, including copies inside longer training documents.
    first = set()
    for encoded in tokenizer.encode_batch(sorted(seen), add_special_tokens=False):
        ids = encoded.ids
        for offset in range(0, len(ids) - 127, 128):
            first.add(tuple(ids[offset:offset+128]))
    docs = [s for s in _stories(validation) if s not in seen]
    random.Random(seed).shuffle(docs)
    picked, used = [], set()
    for doc in docs:
        ids = tokenizer.encode(doc, add_special_tokens=False).ids
        tokens = tuple(ids[:128])
        if len(ids) < 128 or tokens in first or tokens in used:
            continue
        used.add(tokens)
        picked.append([tokenizer.token_to_id("<bos>")] + ids[:128])
        if len(picked) == count:
            break
    if len(picked) != count or len({tuple(x) for x in picked}) != count:
        raise ValueError("Need more distinct held-out windows")
    return torch.tensor(picked)


def metrics(model, h, targets, vocab):
    scores = model.speech_logits(h, vocab).float()
    nll = F.cross_entropy(scores.transpose(1, 2), targets, reduction="none")
    hit = scores.argmax(-1).eq(targets)
    return torch.stack((nll.mean(1), hit.float().mean(1)), dim=1)


@torch.inference_mode()
def continuations(model, windows, vocab):
    """Pairs of consecutive chunks with matched, missing, and mismatched feedback."""
    device = model.tokens.weight.device
    if len(windows) % 4 or windows.size(1) != 129:
        raise ValueError("Use complete windows and a multiple of four samples")
    rows = {}
    future = []
    with _precision(device):
        for batch in windows.split(4):
            x = batch[:, :-1].to(device)
            y = batch[:, 65:].to(device)
            event = torch.full((len(x),), Event.SPEECH, device=device)
            empty = model.initial_state(len(x))

            def read(tokens, state, write=False):
                return model.observe(tokens, event, state, update_memory=write)

            def score(name, hidden):
                rows.setdefault(name, []).append(metrics(model, hidden, y, vocab).cpu())

            score("unbroken", read(x, empty).hidden[:, 64:])
            first = read(x[:, :64], empty, True).state
            second = read(x[:, 64:], first)
            score("carried", second.hidden)
            # Only the evaluator sees the second observation as a target.
            expected = first.expected
            actual = second.observed_latent
            future.append(torch.stack(((expected * actual).sum(-1),
                                       (expected.roll(1, 0) * actual).sum(-1)), 1).cpu())
            for name, state in (
                ("reset", empty),
                ("no_feedback", replace(first, subconscious=empty.subconscious, expected=empty.expected)),
                ("shuffled_feedback", replace(first, subconscious=first.subconscious.roll(1, 0),
                                               expected=first.expected.roll(1, 0))),
                ("no_prediction", replace(first, expected=empty.expected)),
                ("no_subconscious", replace(first, subconscious=empty.subconscious)),
                ("no_memory", replace(first, fast_weights=empty.fast_weights)),
            ):
                score(name, read(x[:, 64:], state).hidden)
            state = empty
            chunks = []
            for part in x.split(32, 1):
                step = read(part, state, True)
                state = step.state
                chunks.append(step.hidden)
            score("four_events", torch.cat(chunks[2:], 1))
    summary = {}
    for name, batches in rows.items():
        values = torch.cat(batches).double()
        summary[name] = dict(loss=float(values[:, 0].mean()), accuracy=float(values[:, 1].mean()),
                             document_losses=values[:, 0].tolist())
    own, other = torch.cat(future).double().unbind(1)
    return dict(documents=len(windows), targets=len(windows)*64,
                sha256=hashlib.sha256(windows.numpy().tobytes()).hexdigest(), scores=summary,
                latent=dict(matched=float(own.mean()), shuffled=float(other.mean()),
                            gap=float((own-other).mean()), wins=int((own > other).sum())))


def across_events(model, tok, questions):
    """Deliver the question, then the passage. Never repeat the question in the second event."""
    from collections import defaultdict
    from .language import _greedy_answers
    from .question_probe import inputs
    from .reading import score_answers

    device = model.tokens.weight.device
    buckets = defaultdict(list)
    for i, q in enumerate(questions):
        full = inputs(tok, q)
        first = [tok.token_to_id("<bos>")] + tok.encode("Question: " + q.question,
                                                        add_special_tokens=False).ids
        if full[:len(first)] != first:
            raise ValueError("Ambiguous tokenizer boundary after the question")
        buckets[len(first)].append((i, first, full[len(first):]))
    guesses = [""] * len(questions)
    for same_length in buckets.values():
        for start in range(0, len(same_length), 4):
            indices, queries, passages = zip(*same_length[start:start+4])
            x = torch.tensor(queries, device=device)
            events = torch.full((len(x),), Event.SPEECH, device=device)
            with _precision(device):
                step = model.observe(x, events, model.initial_state(len(x)), update_memory=True)
            answers = _greedy_answers(model, tok, passages, state=step.state, length=256)
            for i, text in zip(indices, answers):
                guesses[i] = text
    result = score_answers([(replace(q, pair=i//2), None, None) for i, q in enumerate(questions)], guesses)
    result["scores"]["changed_answers"] = sum(a != b for a, b in zip(guesses[::2], guesses[1::2]))
    return result


def load_model(base, language, device, existing=None):
    model = existing
    if model is None:
        model, _ = load_checkpoint(base, device)
    _apply_language_weights(model, language)
    model.eval().requires_grad_(False)
    if device.type == "cpu":
        model.float()
    model.enable_batched()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model


def compare_inputs(before, after, seed):
    if (before / "tokenizer.json").read_bytes() != (after / "tokenizer.json").read_bytes():
        raise ValueError("Use the same tokenizer")
    for path in (before, after):
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        if report.get("seed", seed) != seed:
            raise ValueError("The probe needs the same reserved split as training")
    # Reuse the loaded base only if the later overlay replaces every previous
    # wide group, transition, and writer parameter.
    def groups(path):
        file = path / "groups/index.json"
        return set(json.loads(file.read_text())) if file.exists() else set()

    return groups(before) <= groups(after) and all((after / f).exists() for f in (
        "writer.safetensors", "language.safetensors"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def run(args):
    import os
    device = _device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.82, torch.cuda.current_device())
    reuse = compare_inputs(args.before, args.after, args.seed)
    tok = Tokenizer.from_file(str(args.before / "tokenizer.json"))
    _, pairs = paired_curriculum(args.seed, training_pairs=0)
    probes = list(question_swaps(pairs))
    train = [args.data / "train.txt", args.data / "train-dialogue.txt"]
    windows = {}
    if args.stage == "record":
        for name, filename in (("dialogue", "validation-dialogue.txt"), ("stories", "validation.txt")):
            windows[name] = held_out(tok, train, args.data / filename, args.sampling_seed, args.count)
    model = None
    for label, path in (("before", args.before), ("after", args.after)):
        report = _overlay_report(args.base, path)
        output = args.output / label
        output.mkdir(parents=True, exist_ok=True)
        destination = output / (args.stage + ".json")
        if destination.exists():
            raise ValueError(f"Already exists: {destination}")
        print(args.stage, label, path, flush=True)
        identity = dict(base_id=report["base_id"], steps=report["steps"], seed=args.seed,
                        path=str(path.resolve()), report_digest=hashlib.sha256(
                            (path / "report.json").read_bytes()).hexdigest())
        if not reuse:
            model = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
        model = load_model(args.base, path, device, model)
        if args.stage == "record":
            matrix = checkpoint_eval.facts(model, tok, pairs)
            save_file({"memory": matrix.contiguous()}, output / "facts.safetensors")
            results = dict(identity=identity, record_pid=os.getpid(), sample_seed=args.sampling_seed)
            for name, data in windows.items():
                scores = continuations(model, data, tok.get_vocab_size())
                results[name] = scores
                print(label, name, {k: (round(v["loss"], 4), round(v["accuracy"], 4))
                                    for k, v in scores["scores"].items()}, scores["latent"], flush=True)
                save(output / "language.json", results)
            reading = generate(model, tok, probes, "first")
            results["reading"] = reading["scores"]
            save(output / "questions.json", reading)
            print(label, "reading", results["reading"], flush=True)
            split = across_events(model, tok, probes)
            results["split"] = split["scores"]
            save(output / "split.json", split)
            print(label, "split", results["split"], flush=True)
            original = checkpoint_eval.novel_questions(model, tok)
            results["novel"] = original["scores"]
            save(output / "novel.json", original)
            print(label, "novel", results["novel"], flush=True)
        else:
            record = json.loads((output / "record.json").read_text())
            if identity != record["identity"] or record["record_pid"] == os.getpid():
                raise ValueError("Restart the evaluator with the same checkpoints for a fresh memory test")
            matrix = load_file(output / "facts.safetensors")["memory"].to(device)
            memory = checkpoint_eval.writer_test(model, tok, pairs, matrix)
            results = dict(identity=identity, record_pid=record["record_pid"], recall_pid=os.getpid(),
                           **memory)
            print(label, "memory", memory["summary"], flush=True)
        save(destination, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("record", "recall"))
    parser.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sampling-seed", type=int, default=1701)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    options = parser.parse_args()
    if options.count < 4 or options.count % 4:
        parser.error("Choose a positive multiple of four documents")
    run(options)
