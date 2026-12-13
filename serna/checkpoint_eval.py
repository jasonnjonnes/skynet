"""Read-only two-process tests for a regional language checkpoint."""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import time

from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from . import experience as exp
from .custom import Event, is_writer_parameter
from .custom_io import load_checkpoint
from .language import (_apply_language_weights, _device, _greedy_answers, _logits,
                       _overlay_report, _precision, _reading_data, _read)
from .reading import paired_curriculum, question_batch

def save(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")

def log(*values):
    print(time.strftime("%H:%M:%S"), *values, flush=True)

def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["record", "recall"])
    parser.add_argument("language", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    parser.add_argument("--data", type=Path, default=Path(".serna/foundation-data-001"))
    parser.add_argument("--seed", type=int, default=73, help="same split as training")
    return parser.parse_args()

def swap(model, params):
    for name, param in model.named_parameters():
        if name in params:
            param.copy_(params[name])

def writer_state(model):
    return {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()
            if is_writer_parameter(n)}

def facts(model, tokenizer, examples):
    # No question, future answer or role label enters observation.
    device = model.tokens.weight.device
    buckets = defaultdict(list)
    for i, item in enumerate(examples):
        ids = exp._ids(tokenizer, item.passage)
        buckets[len(ids)].append((i, ids))
    result = model.initial_state(len(examples)).fast_weights
    with _precision(device):
        for bucket in buckets.values():
            for j in range(0, len(bucket), 8):
                indices, rows = zip(*bucket[j:j+8])
                event = torch.full((len(rows),), Event.SPEECH, device=device)
                state = model.observe(torch.tensor(rows, device=device), event,
                                      model.initial_state(len(rows)), update_memory=True).state
                result[list(indices)] = state.fast_weights
    assert torch.isfinite(result).all()
    return result.cpu()

@torch.no_grad()
def main():
    args = arguments()
    out = args.output
    device = _device("cuda")
    report = _overlay_report(args.base, args.language)
    tok = Tokenizer.from_file(str(args.language / "tokenizer.json"))
    log(args.stage, "loading step", report["steps"], "pid", os.getpid())
    model, _ = load_checkpoint(args.base, device)
    original = writer_state(model)
    log("loading trained weights")
    _apply_language_weights(model, args.language)
    model.eval().requires_grad_(False)
    torch.cuda.empty_cache()
    model.enable_batched()
    torch.cuda.empty_cache()
    # Variable generation lengths can otherwise grow the caching allocator
    # past physical GPU memory on WSL, even with no live gradient graph.
    torch.cuda.set_per_process_memory_fraction(0.72, torch.cuda.current_device())
    trained = writer_state(model)
    _, pairs = paired_curriculum(args.seed, training_pairs=0)
    # Both stages read the same files. Check identities without passing session state.
    identity = dict(base_id=report["base_id"], overlay_id=exp._artifact_id(args.language),
                    fixture_id=exp._fixture_id(), seed=args.seed)
    log("loaded", identity)
    if args.stage == "record":
        log("observing 16 experiences with two distractors each")
        recorded = exp.record_loaded(model, tok, identity, out / "experience")
        log("recorded", recorded["writes_with_nonzero_weights"], "nonempty memories")
        results = {}
        for name, params in [("trained", trained), ("initial", original)]:
            swap(model, params)
            results[name] = facts(model, tok, pairs)
            log(name, "writer recorded", len(pairs), "facts", float(results[name].norm()))
        save_file(results, out / "paired-memory.safetensors")
        save(out / "record.json", dict(**identity, pid=os.getpid(), count=len(pairs)))
        log("record complete")
    else:
        recall(args, model, tok, identity, original, trained, pairs)


def chat(model, tok):
    tests = [
        ("Hi, how are you?", "What did I just ask you?"),
        ("My name is Jason. What is your name?", "What is my name?"),
        ("What should I do on a rainy day?", "Why do you suggest that?"),
        ("Why does ice melt when it gets warm?", "What happens if the water gets cold again?"),
        ("I have three apples and give one away. How many do I have left?", "And if I eat one more?"),
        ("I had a bad day at work. Can we talk?", "What can I do to feel better?"),
    ]
    device = model.tokens.weight.device
    vocab = tok.get_vocab_size()
    pad, bos, eos, unk = [tok.token_to_id(t) for t in ("<pad>", "<bos>", "<eos>", "<unk>")]
    generator = torch.Generator(device=device).manual_seed(1234)
    results = {}
    with _precision(device):
        for mode in ("greedy", "sampled"):
            transcripts = [[] for _ in tests]
            history = ["" for _ in tests]
            for turn in range(2):
                prompts = [history[i] + "User: " + pair[turn] + " Assistant:" for i, pair in enumerate(tests)]
                prefixes = [exp._ids(tok, p) for p in prompts]
                completed = [False] * len(tests)
                answers = [[] for _ in prompts]
                for step in range(48):
                    if step % 12 == 0:
                        torch.cuda.empty_cache()
                    ids = [[bos] + (p[1:] + a)[-191:] for p, a in zip(prefixes, answers)]
                    width = max(map(len, ids))
                    x = torch.tensor([p + [pad] * (width-len(p)) for p in ids], device=device)
                    scores = _logits(model, x, vocab)[range(len(ids)), [len(p)-1 for p in ids]]
                    scores[:, [pad, bos, unk]] = -torch.inf
                    if mode == "greedy":
                        next_ids = scores.argmax(-1)
                    else:
                        values, indices = scores.topk(20)
                        choice = torch.multinomial((values / 0.8).softmax(-1), 1, generator=generator)
                        next_ids = indices.gather(1, choice).flatten()
                    for i, token in enumerate(next_ids.tolist()):
                        if not completed[i]:
                            if token == eos:
                                completed[i] = True
                            else:
                                answers[i].append(token)
                                completed[i] = "User:" in tok.decode(answers[i])
                    if all(completed):
                        break
                for i, ids in enumerate(answers):
                    text = tok.decode(ids).split("User:", 1)[0].strip()
                    transcripts[i].append(dict(user=tests[i][turn], reply=text, hit_limit=not completed[i]))
                    history[i] = prompts[i] + " " + text + " "
                log(mode, "turn", turn+1, [t[-1]["reply"] for t in transcripts])
            results[mode] = transcripts
    return results


def writer_test(model, tok, cases, matrices):
    # First collect free answers under all conditions. Only afterwards
    # score reference vs foil as a separate diagnostic.
    device = model.tokens.weight.device
    assert len(cases) == len(matrices)
    empty = torch.zeros_like(matrices)
    prompts = [exp._prompt(case.question) for case in cases]
    conditions = {"empty": empty, "own": matrices, "swapped": matrices.view(-1, 2, *matrices.shape[1:])
                  .flip(1).reshape_as(matrices)}
    rows = [dict(fact=q.passage, question=q.question, answer=q.answers[0], family=q.family)
            for q in cases]
    summary = {}
    for name, matrix in conditions.items():
        states = [replace(model.initial_state(1), fast_weights=m[None]) for m in matrix]
        answers = exp._decode(model, tok, prompts, states=states)
        hits = [exp._correct(a, q.answers[0]) for a, q in zip(answers, cases)]
        summary[name] = dict(correct=sum(hits),
                             pairs=sum(a and b for a, b in zip(hits[::2], hits[1::2])),
                             blank=sum(not a for a in answers))
        for r, answer, hit in zip(rows, answers, hits):
            r[name] = answer
            r[name+"_hit"] = hit
    summary["changes_vs_empty"] = sum(r["own"] != r["empty"] for r in rows)
    summary["correct_after_swap"] = sum(r["own_hit"] and exp._correct(r["swapped"], cases[i ^ 1].answers[0])
                                        for i, r in enumerate(rows))
    pad = tok.token_to_id("<pad>")
    with _precision(device):
        for name, matrix in conditions.items():
            margins = []
            for start in range(0, len(rows), 8):
                stop = min(len(rows), start+8)
                records = [(None, exp._ids(tok, prompts[i]),
                            tok.encode(" " + cases[i ^ j].answers[0], add_special_tokens=False).ids)
                           for i in range(start, stop) for j in (0, 1)]
                x, y = question_batch(records, pad, device)
                state = replace(model.initial_state(stop-start), fast_weights=matrix[start:stop])
                logits = _logits(model, x, tok.get_vocab_size(), state.repeat_pairs())
                loss = F.cross_entropy(logits.transpose(1, 2), y, ignore_index=pad, reduction="none")
                gold, foil = (loss.sum(1) / y.ne(pad).sum(1)).reshape(-1, 2).unbind(1)
                margins.extend((foil - gold).tolist())
            for r, margin in zip(rows, margins):
                r[name+"_margin"] = margin
            summary[name]["two_choice_correct"] = sum(m > 0 for m in margins)
            summary[name]["two_choice_pairs"] = sum(a > 0 and b > 0 for a, b in zip(margins[::2], margins[1::2]))
            summary[name]["mean_margin"] = sum(margins)/len(margins)
    return dict(count=len(rows), summary=summary, examples=rows)

def novel_questions(model, tok):
    # Original counterfactual questions in a different style from the templates.
    items = [
        ("What color is the van?", "The van is red and the bus is blue.", "red",
         "The bus is red and the van is blue.", "blue"),
        ("Who won the race?", "Zoe was second. Nora won the race.", "Nora",
         "Nora was second. Zoe won the race.", "Zoe"),
        ("Which animal is asleep?", "The cat is asleep. The dog is awake.", "cat",
         "The dog is asleep. The cat is awake.", "dog"),
        ("What is in the basket?", "The basket holds bread and the bowl holds rice.", "bread",
         "The basket holds rice and the bowl holds bread.", "rice"),
        ("Which planet has rings?", "The planets are fictional. Only Luma has rings. Koro has no rings.", "Luma",
         "The planets are fictional. Only Koro has rings. Luma has no rings.", "Koro"),
        ("What did the water turn into?", "In the freezer, the water turned into ice.", "ice",
         "In the kettle, the water turned into steam.", "steam"),
        ("Which seed grew faster?", "The bean grew faster than the pea.", "bean",
         "The pea grew faster than the bean.", "pea"),
        ("Where did the train stop?", "It passed the farm and stopped at the lake.", "lake",
         "It passed the lake and stopped at the farm.", "farm"),
    ]
    from .reading import Question, encoded_questions
    cases = [Question(p, q, (a,), "original", i) for i, (q, p1, a1, p2, a2) in enumerate(items)
             for p, a in ((p1, a1), (p2, a2))]
    records = encoded_questions(cases, tok, length=256, limit=None)
    assert len(records) == len(cases)
    return _read(model, tok, records, 8, 256)


def recall(args, model, tok, identity, original, trained, pairs):
    out = args.output
    meta = json.loads((out / "record.json").read_text())
    assert meta["pid"] != os.getpid() and all(meta[k] == v for k, v in identity.items())
    log("testing fresh-session recall")
    prior = out / "recall.json"
    if prior.exists():
        result = json.loads(prior.read_text())
        assert all(result[k] == v for k, v in identity.items()) and result["different_process"]
        log("retained completed recall test", result["test_process_id"])
    else:
        result = exp.test_loaded(model, tok, identity, out / "experience")
    save(out / "recall.json", result)
    log("memory", result["scores"])
    save(out / "chat.json", chat(model, tok))
    original_reading = novel_questions(model, tok)
    save(out / "original.json", original_reading)
    log("original", original_reading["scores"])
    files = [args.data / (split + "-reading.jsonl") for split in ("train", "validation")]
    _, held = _reading_data(files, tok, 256, args.seed)
    assert [record[0] for record in held[:len(pairs)]] == pairs
    reading = _read(model, tok, held, 8, 256)
    save(out / "reading.json", reading)
    log("reading", reading["scores"])
    memories = load_file(out / "paired-memory.safetensors", device="cuda")
    for name, params in (("trained", trained), ("initial", original)):
        swap(model, params)
        result = writer_test(model, tok, pairs, memories[name])
        save(out / (name + ".json"), result)
        log(name, result["summary"])
    swap(model, trained)
    log("done", "peak CUDA GiB", torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    main()
