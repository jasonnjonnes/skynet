"""Blind cross-process retention probe for Serena's two existing memory mechanisms."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import random

from safetensors.torch import load_file, save_file
import torch

from .custom import Event
from .custom_io import load_checkpoint
from .language import _apply_language_weights, _greedy_answers, _logits, _overlay_report, _precision
from .memory_bridge import prompts, RecallBridge
from .span_memory import LIMIT, load_source
from .two_fact import encode, from_file, ROW
from .two_fact_data import BLIND_NAMES, COLORS, TRAIN_PLACES, NONCE_PLACES


def panels(seed, pairs):
    rng = random.Random(seed)
    used = set(TRAIN_PLACES + NONCE_PLACES)

    def place():
        while True:
            name = "".join(rng.choice(alphabet) for alphabet in
                           ["bcdfghklmnprstvz", "aeiou", "klmnrs", "bdgptvz", "aeiou"])
            if name not in used:
                used.add(name)
                return name

    observations, questions, key = [], [], []
    for pair in range(pairs):
        people = rng.sample(BLIND_NAMES, 3)
        colors = rng.sample(COLORS, 3)
        sites = [place() for _ in people]
        distractors = [place() for _ in people]
        order = rng.sample(range(6), 6)
        query = rng.sample(range(3), 3)
        shift = rng.choice([1, 2])
        for domain, noun, verb1, verb2 in (
            ("direct", "car", "owns", "parked"),
            ("familiar", "car", "owns", "parked"),
            ("transfer", "boat", "captains", "moored"),
        ):
            for offset in (0, shift):
                ends = sites[offset:] + sites[:offset]
                if domain == "direct":
                    facts = [f"The {c} car is parked at the {s}." for c, s in zip(colors, ends)]
                    locations = distractors
                else:
                    owners = people[offset:] + people[:offset] if pair % 2 else people
                    locations = sites if pair % 2 else ends
                    facts = [f"{n} {verb1} the {c} {noun}." for n, c in zip(owners, colors)]
                facts += [f"{n} {verb2} their {noun} at the {s}." for n, s in zip(people, locations)]
                observations.append([facts[i] for i in order])
                questions.append([f"Where is the {colors[i]} {noun}?" for i in query])
                key.append(dict(domain=domain, pair=pair, answers=[ends[i] for i in query]))
    return observations, questions, key


def dump(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def load_models(args):
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.8)
    cache, tok = load_source(args.cache, "cpu")
    net = from_file(cache, tok, args.adaptive / "mixed-7.safetensors", device)
    source = Path(json.loads(args.cache.with_suffix(".json").read_text())["source"])
    _overlay_report(args.base, source)
    print("Loading regional checkpoint", source, "pid", os.getpid(), flush=True)
    model, _ = load_checkpoint(args.base, device)
    _apply_language_weights(model, source)
    model.eval().requires_grad_(False)
    model.enable_batched()
    torch.cuda.empty_cache()
    print("Loaded", sum(p.numel() for p in model.parameters()), "parameters", flush=True)
    return model, net, tok


def versions(*modules):
    return [(p.data_ptr(), p._version) for m in modules for p in m.parameters()]


@torch.inference_mode()
def write(model, net, tok, episodes):
    device = model.tokens.weight.device
    event = torch.full((1,), Event.SPEECH, device=device)
    native, external, strength = [], [], []
    for i, facts in enumerate(episodes):
        state = model.initial_state(1)
        external.append(net.write(encode(tok, facts, device).unsqueeze(0)))
        for sentence in facts:
            ids = [tok.token_to_id("<bos>")] + tok.encode(sentence, add_special_tokens=False).ids
            with _precision(device):
                step = model.observe(torch.tensor([ids], device=device), event, state, update_memory=True)
            state = step.state
            strength.append(step.write_strength)
        native.append(state.fast_weights)
        if i % 4 == 3:
            print("Wrote", i+1, "of", len(episodes), flush=True)
    banks = {"native": torch.cat(native), "experimental": torch.cat(external)}
    for name, bank in banks.items():
        if not torch.isfinite(bank).all():
            raise ValueError(name)
        print(name, list(bank.shape), "nonzero", int(bank.count_nonzero()),
              "different across paired experiences", int((bank[::2] != bank[1::2]).flatten(1).any(1).sum()))
    print("Mean native write gate", torch.cat(strength).mean().item())
    return banks


@torch.inference_mode()
def read(args, model, net, tok, banks, questions):
    from .adaptive_facts import HaltAdapter
    from .two_fact_live import native_answer
    device = model.tokens.weight.device
    n = len(questions)
    shapes = {"native": model.initial_state(n).fast_weights.shape, "experimental": (n, 6, ROW)}
    if n % 2 or questions[::2] != questions[1::2]:
        raise ValueError("Unmatched pairs")
    if banks.keys() != shapes.keys() or any(
        bank.shape != shapes[name] or not torch.isfinite(bank).all() for name, bank in banks.items()
    ):
        raise ValueError("Invalid memory")
    head = HaltAdapter()
    head.load_state_dict(load_file(args.adaptive / "gate-7.safetensors"))
    bridge = RecallBridge()
    bridge.load_state_dict(load_file(args.bridge))
    for module in (head, bridge):
        module.to(device).eval().requires_grad_(False)

    distributions = {}
    for name, bank in banks.items():
        results = {}
        for mode in ("empty", "matched", "swapped"):
            selected = bank
            if mode == "empty":
                selected = torch.zeros_like(bank)
            if mode == "swapped":
                selected = bank[torch.arange(n, device=device) ^ 1]
            guesses = []
            if name == "native":
                first = []
                per = len(questions[0])
                for start in range(0, n, 2):
                    inputs = [q for row in questions[start:start+2] for q in row]
                    state = replace(model.initial_state(len(inputs)),
                                    fast_weights=selected[start:start+2].repeat_interleave(per, 0))
                    prefixes = prompts(tok, inputs)
                    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in prefixes],
                                                          batch_first=True, padding_value=tok.token_to_id("<pad>"))
                    with _precision(device):
                        logits = _logits(model, ids.to(device), tok.get_vocab_size(), state)
                    first.append(logits[range(len(inputs)), [len(x)-1 for x in prefixes]].float().log_softmax(-1))
                    answers = _greedy_answers(model, tok, prefixes, state=state,
                                              length=128, max_new_tokens=LIMIT)
                    guesses.extend([answers[:per], answers[per:]])
                distributions[mode] = torch.cat(first).reshape(n, per, -1)
            else:
                for i, prompts_i in enumerate(questions):
                    guesses.append([native_answer(model, net, head, bridge, tok, selected[i:i+1], q)[0]
                                    for q in prompts_i])
            results[mode] = guesses
            print(name, mode, len(guesses), "episodes", flush=True)
        dump(args.store / (name + ".json"), results)
    save_file(distributions, args.store / "native-first-token.safetensors")
    tok.save(str(args.store / "vocabulary.json"))


def summarize(result, key, domain):
    def same(a, b):
        return a.strip().casefold() == b.strip().casefold()

    idx = [i for i, v in enumerate(key) if v["domain"] == domain]
    pairs = [i for i in idx if i % 2 == 0]
    def hits(mode, i):
        return [same(a, b) for a, b in zip(result[mode][i], key[i]["answers"], strict=True)]

    if any(key[i]["pair"] != key[i+1]["pair"] or
           any(a == b for a, b in zip(key[i]["answers"], key[i+1]["answers"])) for i in pairs):
        raise ValueError("Invalid counterfactual key")
    counts = {mode: sum(sum(hits(mode, i)) for i in idx) for mode in ("empty", "matched", "swapped")}
    return dict(questions=sum(len(key[i]["answers"]) for i in idx), **counts,
                pairs=len(pairs),
                perfect_pairs=sum(all(hits("matched", i) + hits("matched", i+1)) for i in pairs),
                changed_with_assignment=sum(a != b for i in pairs for a, b in
                                            zip(result["matched"][i], result["matched"][i+1])),
                swap_reproduced_other_world=all(result["swapped"][i] == result["matched"][i ^ 1] for i in idx))


def first_token_diagnostic(root, key):
    # Exploratory only. The reader has already exited. No correct prefixes
    # were supplied to the model, even for this partial signal.
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(root / "vocabulary.json"))
    outputs = load_file(root / "native-first-token.safetensors")
    result = {}
    for domain in ("direct", "familiar", "transfer"):
        gains, changed = [], 0
        for i, row in enumerate(key):
            if i % 2 or row["domain"] != domain:
                continue
            for j, (a, b) in enumerate(zip(row["answers"], key[i+1]["answers"], strict=True)):
                a_ids, b_ids = [tok.encode(" " + word, add_special_tokens=False).ids for word in (a, b)]
                if max(len(a_ids), len(b_ids)) >= LIMIT:
                    raise ValueError("Insufficient output slots")
                left, right = outputs["matched"][i:i+2, j]
                changed += int(not torch.equal(left, right))
                x, y = a_ids[0], b_ids[0]
                if x != y:
                    gains.append(float((left[x]-right[x] + (right[y]-left[y])) / 2))
        result[domain] = dict(distribution_changed=changed, distinct_first_tokens=len(gains),
                              positive=sum(g > 0 for g in gains), negative=sum(g < 0 for g in gains),
                              tied=gains.count(0), mean_log_gain=sum(gains)/len(gains) if gains else None)
    return result


def score(root):
    key = json.loads((root / "key.json").read_text())
    report = {}
    for name in ("native", "experimental"):
        result = json.loads((root / (name + ".json")).read_text())
        report[name] = {domain: summarize(result, key, domain) for domain in ("direct", "familiar", "transfer")}
    report["native_exploratory"] = first_token_diagnostic(root, key)
    dump(root / "results.json", report)
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["make", "write", "read", "score"])
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--seed", type=int, default=720391)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    for name in ("cache", "adaptive", "bridge"):
        p.add_argument("--" + name, type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    root = args.store
    if args.stage == "make":
        root.mkdir(exist_ok=True, parents=True)
        for name, rows in zip(("observations", "questions", "key"), panels(args.seed, args.pairs)):
            dump(root / (name + ".json"), rows)
        return
    if args.stage == "score":
        return score(root)
    model, net, tok = load_models(args)
    before = versions(model, net)
    weights = root / "memory.safetensors"
    if args.stage == "write":
        if weights.exists():
            raise FileExistsError(weights)
        banks = write(model, net, tok, json.loads((root / "observations.json").read_text()))
        save_file(banks, weights)
    else:
        read(args, model, net, tok, load_file(weights, device="cuda"),
             json.loads((root / "questions.json").read_text()))
    if versions(model, net) != before:
        raise RuntimeError("A parameter changed")
    print("Parameter pointers and version counters unchanged", flush=True)


if __name__ == "__main__":
    main()
