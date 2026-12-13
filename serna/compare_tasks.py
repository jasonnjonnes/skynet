"""Compare the two full story runs on held-out tasks and supervised memory updates.

Run each phase in a separate process. Only writer parameters can be optimized.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import experience
from .custom import Event, is_writer_parameter
from .language import _apply_overlay, _logits, _precision, _read, _reading_data
from .reading import question_batch
from .skill_training import _data, evaluate
from .writer_training import WriterTrainer, _answer_losses


def save(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Saved", path, flush=True)


def inputs(root, name):
    legacy = root / "legacy-matched.json"
    regional = root / "regional-stories-4.json"
    old, new = [json.loads(p.read_bytes()) for p in (legacy, regional)]
    previous = json.loads((root / "legacy-stories-4-restart.json").read_bytes())
    for field in ("seed", "batch", "microbatch", "length", "learning_rate", "vocabulary", "data_sha256"):
        if old[field] != new[field] or old[field] != previous[field]:
            raise ValueError(f"Story trial mismatch in {field}")
    for report in (old, new):
        if report["curve"][-1]["step"] != 600 or report["curve"][-1]["targets"] != 273797:
            raise ValueError("Expected both completed 600-step language runs")
    for metric in ("accuracy", "loss"):
        if old["curve"][-1][metric] != previous["curve"][-1][metric]:
            raise ValueError("Recreated legacy weights failed the score check")
    overlays = [p.with_suffix("") for p in (legacy, regional)]
    if (overlays[0] / "tokenizer.json").read_bytes() != (overlays[1] / "tokenizer.json").read_bytes():
        raise ValueError("Story runs use different tokenizers")
    if name == "legacy":
        return root / "custom-serena-2.7b", overlays[0]
    return root / "serena-regional", overlays[1]


def writer_id(identity, file):
    return dict(identity, writer_sha256=hashlib.sha256(file.read_bytes()).hexdigest())


def cue_states(model, tokenizer, questions):
    # No right padding at the cue boundary. Observe only the passage and question.
    buckets = defaultdict(list)
    for i, item in enumerate(questions):
        cue = experience._ids(tokenizer, item.prompt.removesuffix("\nAnswer:"))
        buckets[len(cue)].append((i, cue))
    device = model.tokens.weight.device
    states = [None] * len(questions)
    for entries in buckets.values():
        for start in range(0, len(entries), 8):
            batch = entries[start:start + 8]
            tokens = torch.tensor([cue for _, cue in batch], device=device)
            events = torch.full((len(batch),), Event.SPEECH, device=device)
            step = model.observe(tokens, events, model.initial_state(len(batch)), update_memory=False)
            key = F.normalize(model.memory_key(step.memory_address).float(), dim=-1)
            args = (step.state.fast_weights, step.skill, key, step.state.subconscious, events)
            raw, _, gate = model.propose_memory(*args)
            proposed, _, _ = model.propose_memory(*args, explore=True)
            for row, (idx, _) in enumerate(batch):
                fields = {k: v.narrow(int(k == "recurrence"), row, 1)
                          for k, v in vars(step.state).items() if v is not None}
                states[idx] = (type(step.state)(**fields), raw[row], proposed[row], gate[row])
    return states


@torch.inference_mode()
def assess(trainer):
    """Score both candidates after the write. Never use a reference to approve a test write."""
    model, tokenizer, questions = trainer.model, trainer.tokenizer, trainer.held_out
    device = model.tokens.weight.device
    eos = tokenizer.token_to_id("<eos>")
    suffix = tokenizer.encode("\nAnswer:", add_special_tokens=False).ids
    losses = defaultdict(list)
    gates = []
    with _precision(device):
        states = cue_states(model, tokenizer, questions)
        for start in range(0, len(states), 8):
            batch = states[start:start + 8]
            base, raw, proposed, gate = zip(*batch)
            base = experience._stack(base)
            raw, proposed, gate = torch.stack(raw), torch.stack(proposed), torch.stack(gate)
            gates.extend(gate.tolist())
            live = replace(base, fast_weights=raw)
            restored = model.restore(replace(live, fast_weights=base.fast_weights).snapshot())
            blank = model.initial_state(len(batch))
            variants = {
                "off": base, "live": live, "rollback": restored,
                "proposal": replace(base, fast_weights=proposed),
                "blank": blank, "memory_only": replace(blank, fast_weights=raw),
                "swapped": replace(blank, fast_weights=raw.view(-1, 2, *raw.shape[1:]).flip(1).reshape_as(raw)),
            }
            labels = [(None, suffix, tokenizer.encode(" " + questions[j].answers[0],
                       add_special_tokens=False).ids + [eos])
                      for i in range(start, start + len(batch)) for j in (i, i ^ 1)]
            x, y = question_batch(labels, trainer.pad, device)
            events = torch.full((len(labels),), Event.SPEECH, device=device)
            for name, state in variants.items():
                losses[name].extend(_answer_losses(model, state, x, y, events,
                                                   trainer.vocabulary, trainer.pad).tolist())
    losses["learned_gate"] = [yes if gate > 0 else no for gate, yes, no in
                              zip(gates, losses["proposal"], losses["off"])]
    scores = {}
    for name, values in losses.items():
        hits = [a < b for a, b in values]
        scores[name] = dict(correct=sum(hits), pairs=sum(a and b for a, b in zip(hits[::2], hits[1::2])),
                            gold_loss=sum(v[0] for v in values) / len(values))
    gain = [a[0] - b[0] for a, b in zip(losses["off"], losses["live"])]
    return dict(questions=len(questions), scores=scores, gate_accepts=sum(g > 0 for g in gates),
                helpful=sum(g > 0.001 for g in gain), harmful=sum(g < -0.001 for g in gain),
                exact_score_rollbacks=sum(a == b for a, b in zip(losses["off"], losses["rollback"])),
                losses=losses, gate_logits=gates)


@torch.inference_mode()
def evidence_test(model, tokenizer, questions):
    """After free generation, check whether changing just the facts shifts the preference."""
    pairs = [(item, prefix, answer) for item, prefix, answer in questions if item.pair is not None]
    device = model.tokens.weight.device
    pad = tokenizer.token_to_id("<pad>")
    rows = []
    for i, (item, prefix, answer) in enumerate(pairs):
        other, _, foil = pairs[i ^ 1]
        if item.pair != other.pair or item.question != other.question or answer == foil:
            raise ValueError("Contrast requires a matched question and distinct answers")
        rows.extend([(item, prefix, answer), (item, prefix, foil)])
    losses = []
    with _precision(device):
        for i in range(0, len(rows), 8):
            x, y = question_batch(rows[i:i + 8], pad, device)
            logits = _logits(model, x, tokenizer.get_vocab_size())
            nll = F.cross_entropy(logits.transpose(1, 2), y, ignore_index=pad, reduction="none")
            losses.extend((nll.sum(1) / (y != pad).sum(1)).tolist())
    margins = [foil - gold for gold, foil in zip(losses[::2], losses[1::2])]
    # Adding opposite margins cancels a fixed preference for one of the two answers.
    shifts = [a + b for a, b in zip(margins[::2], margins[1::2])]
    return dict(pairs=len(shifts), correct=sum(x > 0 for x in margins),
                both_correct=sum(a > 0 and b > 0 for a, b in zip(margins[::2], margins[1::2])),
                positive_shifts=sum(x > 0 for x in shifts), ties=shifts.count(0), margins=margins)


def measure(root, folder, model, tokenizer, identity):
    model.requires_grad_(False)
    print("Evaluating independent tasks", flush=True)
    _, validation, tasks = _data(root / "skill-data", tokenizer, seed=19)
    save(folder / "skills.json", evaluate(model, tokenizer, validation, tasks, batch_size=8))
    paths = [root / "language-data" / f for f in ("train-v1.1.json", "dev-v1.1.json")]
    _, questions = _reading_data(paths, tokenizer, 128, seed=7)
    save(folder / "reading.json", _read(model, tokenizer, questions, 8, 128))
    save(folder / "contrast.json", evidence_test(model, tokenizer, questions))
    experience.record_loaded(model, tokenizer, identity, folder / "initial")
    trainer = WriterTrainer(model, tokenizer, learning_rate=0.003, seed=7, batch_size=8)
    if any(p.requires_grad != is_writer_parameter(k) for k, p in model.named_parameters()):
        raise RuntimeError("Expected only writer parameters to be trainable")
    history = []
    for end in (0, 32, 64):
        while len(history) < end:
            gain, gate_loss = trainer.step()
            history.append(dict(proposal_gain=gain, gate_loss=gate_loss))
            if len(history) % 8 == 0:
                print("Writer updates", len(history), flush=True)
        report = assess(trainer)
        report["training"] = history
        save(folder / f"writer-{end}.json", report)
    writer = folder / "writer.safetensors"
    trainer.save(writer)
    experience.record_loaded(model, tokenizer, writer_id(identity, writer), folder / "adapted")


def recall(folder, model, tokenizer, identity):
    for label in ("initial", "adapted"):
        if label == "adapted":
            writer = folder / "writer.safetensors"
            _apply_overlay(dict(model.named_parameters()), writer, is_writer_parameter)
            identity = writer_id(identity, writer)
        result = experience.test_loaded(model, tokenizer, identity, folder / label)
        if not result["different_process"]:
            raise RuntimeError("Recall must run in a fresh process")
        save(folder / f"recall-{label}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("legacy", "regional"))
    parser.add_argument("phase", choices=("measure", "recall"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(".serna")
    folder = args.output / args.name
    checkpoint, language = inputs(root, args.name)
    if args.phase == "measure":
        folder.mkdir(parents=True)
    print("Loading", args.name, args.phase, flush=True)
    model, tokenizer, identity = experience._load(checkpoint, language, "cuda")
    if args.phase == "measure":
        measure(root, folder, model, tokenizer, identity)
    else:
        recall(folder, model, tokenizer, identity)
