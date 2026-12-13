"""Locate question information before and after a passage, without updating Serena."""
import argparse
from dataclasses import replace
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from .custom import Event
from .custom_io import load_checkpoint
from .language import _apply_language_weights, _device, _greedy_answers, _overlay_report, _precision
from .reading import NAMES, paired_curriculum, score_answers
from .region_audit import handoff, question_swaps


def _prompt(item, order):
    if order == "first":
        return item.prompt
    question = f"Question: {item.question}\n"
    prefix = question if order == "repeat" else ""
    return f"{prefix}Passage: {item.passage}\n{question}Answer:"


def inputs(tok, item, order="first"):
    return [tok.token_to_id("<bos>")] + tok.encode(_prompt(item, order), add_special_tokens=False).ids


@torch.no_grad()
def features(model, tok, examples):
    """Collect causal features. The answer never enters the model input."""
    device = model.tokens.weight.device
    values, labels = [], []
    pad = tok.token_to_id("<pad>")
    for start in range(0, len(examples), 4):
        batch = examples[start:start + 4]
        ids = [inputs(tok, q) for q in batch]
        positions = []
        for q, row in zip(batch, ids):
            name, = (n for n in NAMES if n in q.question)
            labels.append(NAMES.index(name))
            question = tok.encode("Question: " + q.question, add_special_tokens=False).ids
            if row[1:1 + len(question)] != question:
                raise ValueError("Tokenizer merged the question and the passage")
            positions.append([len(question), len(row) - 1])
        width = max(map(len, ids))
        x = torch.tensor([row + [pad] * (width - len(row)) for row in ids], device=device)
        event = torch.full((len(batch),), Event.SPEECH, device=device)
        with _precision(device):
            step = model.observe(x, event, model.initial_state(len(batch)), update_memory=False,
                                 valid=x.ne(pad))
        values.append(step.hidden[torch.arange(len(x), device=device)[:, None],
                                  torch.tensor(positions, device=device)].float().cpu())
    return torch.cat(values), torch.tensor(labels)


def probe(train, test):
    """Ridge probe with a fixed regularizer, fit only to the training questions."""
    x, y = train
    x_test, y_test = test
    targets = F.one_hot(y, len(NAMES)).float()
    results = {}
    for i, point in enumerate(("end_of_question", "answer_cue")):
        features = x[:, i]
        mean = features.mean(0)
        features = F.normalize(features - mean)
        held = F.normalize(x_test[:, i] - mean)
        weights = torch.linalg.solve(features @ features.T + 0.1 * torch.eye(len(x)), targets)
        scores = (held @ features.T) @ weights
        differences = 1 - F.cosine_similarity(x_test[::2, i], x_test[1::2, i])
        results[point] = dict(top1=int((scores.argmax(1) == y_test).sum()), total=len(held),
                              median_one_minus_cosine=float(differences.median()))
    return results


def generate(model, tok, test, order):
    guesses = []
    for start in range(0, len(test), 4):
        rows = [inputs(tok, q, order) for q in test[start:start + 4]]
        guesses.extend(_greedy_answers(model, tok, rows, length=256))
    # Every two rows share exactly one passage. No alternatives are shown to Serena.
    records = [(replace(q, pair=i // 2), None, None) for i, q in enumerate(test)]
    result = score_answers(records, guesses)
    result["scores"]["changed_answers"] = sum(a != b for a, b in zip(guesses[::2], guesses[1::2]))
    return result


def run(args):
    device = _device(args.device)
    report = _overlay_report(args.base, args.language)
    seed = args.seed
    if "seed" in report and seed != report["seed"]:
        raise ValueError("Use the training seed to preserve the held-out split")
    tok = Tokenizer.from_file(str(args.language / "tokenizer.json"))
    train, held = paired_curriculum(seed)
    training = list(question_swaps(train))[:768]
    test = list(question_swaps(held))
    print("Loading", report["steps"], "seed", seed, flush=True)
    model, _ = load_checkpoint(args.base, device)
    _apply_language_weights(model, args.language)
    model.eval().requires_grad_(False)
    if device.type == "cpu":
        model.float()
    model.enable_batched()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(0.87, torch.cuda.current_device())
    result = dict(step=report["steps"], seed=seed, training_questions=len(training))
    if args.dialogue:
        from .language import _stories, _windows
        windows = _windows(_stories(args.dialogue), tok, 128)
        indices = random.Random(seed).sample(range(len(windows)), min(32, len(windows)))
        result["handoff"] = handoff(model, tok, windows[indices])
        print("handoff", result["handoff"], flush=True)
        args.output.write_text(json.dumps(result, indent=2))
    for order in ("first", "last", "repeat"):
        result[order] = generate(model, tok, test, order)
        print(order, result[order]["scores"], flush=True)
        args.output.write_text(json.dumps(result, indent=2))
    result["name_probe"] = probe(features(model, tok, training), features(model, tok, test))
    print(result["name_probe"], flush=True)
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dialogue", type=Path, help="held-out dialogues for the event boundary test")
    parser.add_argument("--language", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.output.exists():
        parser.error("Use a new output file")
    run(options)
