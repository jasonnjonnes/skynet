"""Paired sample-efficiency test for the experimental relation writer."""
import argparse
import json
import os
from pathlib import Path
import random

import torch
from safetensors.torch import load_file, save_file

from .retention_probe import dump, load_models
from .transfer_challenge import _pair
from .transfer_memory import HALF, WIDTH, Lexicon
from .transfer_trial import models

BUDGETS = (0, 1, 2, 4, 8)
ACTIVITIES = ("gathers", "orders", "paints", "collects")
SCENARIOS = ("clean", "noisy")
HISTORY = 16
TARGETS = 8


def design(seed=309281, blocks=8):
    """No labels in writer inputs. The label of each new rule is independent of its spelling."""
    rng = random.Random(seed)
    used = set()
    def fresh():
        while True:
            name = "".join(rng.choices("bdfgklmnprstvwxz", k=6))
            if name not in used:
                used.add(name)
                return name

    def stream(phrase, transfers, unreliable):
        pairs = {key: [] for key in SCENARIOS}
        for verb in rng.sample(ACTIVITIES * 2, 8):
            a, b, y, other = [fresh() for _ in range(4)]
            order = rng.sample(range(3), 3)
            for condition in SCENARIOS:
                same = transfers != (condition == "noisy" and verb == unreliable)
                sentences = (f"A {a} {phrase} {b}.", f"{b.capitalize()} {verb} {y}.",
                             f"A {a} {verb} {y if same else other}.")
                pairs[condition].append([sentences[i] for i in order])
        return pairs

    practice, study, repeat, facts, queries, answers = [], [], [], [], [], []
    for block in range(blocks):
        unreliable = ACTIVITIES[block % len(ACTIVITIES)]
        history = []
        for count in (HISTORY, TARGETS):
            for shared in rng.sample([True, False] * (count//2), count):
                phrase = "is " + fresh() + " by"
                observations = stream(phrase, shared, unreliable)
                if count == HISTORY:
                    history.append(observations)
                    continue
                study.append(observations)
                repeat.append(stream(phrase, shared, unreliable)["clean"])
                task = len(study)-1
                key = []
                for rows, q, value, _ in _pair("nonce", seed, task+1):
                    facts.append([s.replace("is made of", phrase) for s in rows])
                    queries.append(q)
                    key.append(value if shared else ["unknown"] * len(value))
                answers.append(dict(block=block, positive=shared, answers=key))
        practice.append(history)
    return dict(practice=practice, study=study, repeat=repeat, facts=facts, questions=queries, key=answers)


def prepare(args):
    for name, values in design().items():
        dump(args.store / (name+".json"), values)


def capture(args):
    from .two_fact_drafts import capture as question_drafts
    rows = json.loads((args.store/"questions.json").read_text())
    titles = sorted({q for row in rows for q in row})
    model, _, tok = load_models(args)
    raw = question_drafts(model, tok, titles)
    info = json.loads(args.cache.with_suffix(".json").read_text())
    target = args.store / "drafts.safetensors"
    if target.exists():
        raise FileExistsError(target)
    save_file(raw, target, metadata={"questions":json.dumps(titles), "digest":info["source_digest"]})
    print("Question-only regional drafts", len(titles), "no observations or answers")


def observations(net, tok, examples):
    from .transfer_evidence import learn
    rows = [s for triple in examples for s in triple]
    # Each triple is an independent observation with fresh words. Check
    # that a batched write found exactly one common action per observation.
    evidence = learn(net, tok, rows)
    if len(evidence) != len(examples):
        raise ValueError("Incomplete evidence stream")
    # An optional reference algorithm can remember which activity was
    # observed twice. Infer it from the writer, never from the generator.
    lex = Lexicon(tok, net.codes, rows)
    memory = net.write(lex, lex.encode(rows).reshape(-1, 3, WIDTH))
    verbs = torch.nn.functional.normalize(memory[..., HALF:2*HALF], dim=-1)
    similarity = verbs @ verbs.transpose(1, 2) - torch.eye(3)
    position = similarity.amax(-1).argmax(-1)
    return evidence, verbs[torch.arange(len(verbs)), position]


def save_new(root, name, tensors):
    path = root / (name + ".safetensors")
    if path.exists():
        raise FileExistsError(path)
    save_file(tensors, path)


def practice(args):
    previous = json.loads((args.store/"practice.json").read_text())
    saved = {}
    for seed, net, tok in models(args):
        if seed == "old":
            continue
        for condition in SCENARIOS:
            tasks = [observations(net, tok, task[condition]) for block in previous for task in block]
            for channel, values in zip(("relation", "action"), zip(*tasks)):
                saved[f"{seed}-{condition}-{channel}"] = torch.stack(values).unflatten(0, (-1, HISTORY))
        print(seed, "prior tasks per block", HISTORY, flush=True)
    save_new(args.store, "practice", saved)


ARMS = ("reset", "past4", "past16", "scrambled", "reference4", "reference16", "sham", "shifted")


def recalibrated(history, activities, evidence, current):
    """Diagnostic only. Learn activity reliability from past within-task consensus.

    This rule is additional code, never part of Serena's normal transfer path.
    No property name, task answer, verification label or unreliable verb is given.
    """
    if not len(evidence):
        return evidence
    votes = history[..., -1] > .5
    agreement = votes == (votes.float().mean(-1, keepdim=True) > .5)
    match = (current @ activities.flatten(0, 1).T > .9).float()
    reliability = (1. + match @ agreement.flatten().float()) / (2. + match.sum(1))
    estimate = (evidence[:, -1] * reliability).sum() / reliability.sum()
    weighted = evidence.clone()
    weighted[:, -1] = estimate
    return weighted


def apply(args):
    from .transfer_evidence import apply as transfer
    def load(name):
        return json.loads((args.store/(name+".json")).read_text())
    facts, study, repeat = map(load, ("facts", "study", "repeat"))
    history = load_file(args.store / "practice.safetensors")
    texts = [s for row in facts for s in row]
    saved = {}
    for seed, net, tok in models(args):
        if seed == "old":
            continue
        lex = Lexicon(tok, net.codes, texts)
        tokens = lex.encode(texts).view(len(facts), 9, WIDTH)
        base = net.write(lex, tokens)
        saved[seed+"-base"] = base
        controls = []
        for i, observations_i in enumerate(repeat):
            e, _ = observations(net, tok, observations_i)
            slot = slice(2*i, 2*i+2)
            controls.append(transfer(net, lex, tokens[slot], base[slot], e)[..., 3*HALF])
        saved[seed+"-repeat"] = torch.stack(controls)
        for condition in SCENARIOS:
            past = history[f"{seed}-{condition}-relation"]
            activities = history[f"{seed}-{condition}-action"]
            banks, overlaps = [], []
            for i, example in enumerate(study):
                block = i // TARGETS
                old, verbs = past[block], activities[block]
                hist = old.flatten(0, 1)
                # Preserve the whole bank and rate histogram, break their pairing.
                rng = torch.Generator().manual_seed(2718+block)
                mixed = hist.clone()
                mixed[:, -1] = hist[torch.randperm(len(hist), generator=rng), -1]
                indices = torch.randperm(len(hist), generator=rng)
                shuffled = verbs.flatten(0, 1)[indices].reshape_as(verbs)
                slot = slice(2*i, 2*i+2)
                steps = []
                for n in BUDGETS:
                    # Rerun the actual writer on the prefix alone, so bigger
                    # budgets can never contribute to a smaller one.
                    if n:
                        e, v = observations(net, tok, example[condition][:n])
                    else:
                        e, v = hist[:0], verbs[0, :0]
                    if n == BUDGETS[-1]:
                        overlaps.append(int(((e[:, :-1] @ hist[:, :-1].T) > .95).any()))
                    variants = (e, torch.cat((old[:4].flatten(0, 1), e)), torch.cat((hist, e)),
                                torch.cat((mixed, e)), recalibrated(old[:4], verbs[:4], e, v),
                                recalibrated(old, verbs, e, v), recalibrated(old, shuffled, e, v),
                                recalibrated(past[block-1], activities[block-1], e, v))
                    results = [transfer(net, lex, tokens[slot], base[slot], bank)[..., 3*HALF]
                               for bank in variants]
                    steps.append(torch.stack(results))
                banks.append(torch.stack(steps))
            coeff = torch.stack(banks)
            print(seed, condition, "prior key overlaps", sum(overlaps), "of", len(study),
                  "changed prior vs reset", int((coeff[:, :, 2] != coeff[:, :, 0]).sum()), flush=True)
            saved[seed+"-"+condition] = coeff
            saved[seed+"-"+condition+"-overlap"] = torch.tensor(overlaps)
    save_new(args.store, "episodes", saved)


def read(args):
    from .adaptive_facts import AdaptiveRecall, HaltAdapter
    from .span_memory import LIMIT, decode
    from .two_fact import KEY
    from .two_fact_loop import final_logits, frozen_parts
    device = args.device
    _, tok, index, raw, table, loop, bridge = frozen_parts(args)
    questions = json.loads((args.store/"questions.json").read_text())
    titles = list(index)
    title_ids = torch.tensor([[index[q] for q in row] for row in questions], device=device)
    episodes = load_file(args.store/"episodes.safetensors")
    predictions = {}
    for seed, net, _ in models(args):
        if seed == "old":
            continue
        net.to(device)
        lex = Lexicon(tok, net.codes, titles)
        lex.entity, lex.rel = lex.entity.to(device), lex.rel.to(device)
        q = lex.encode(titles).to(device)
        gate = HaltAdapter().to(device)
        gate.load_state_dict(load_file(args.adaptive / f"gate-{seed}.safetensors"))
        gate.eval().requires_grad_(False)
        base = episodes[seed+"-base"].to(device)
        # Only the transfer coefficient can differ across arms. Reuse a
        # forward pass only for bit-identical inputs within the same task.
        all_coeff = torch.cat([episodes[seed+"-"+s].flatten(1, 2) for s in SCENARIOS] +
                              [episodes[seed+"-repeat"][:, None]], dim=1)
        n, cols = all_coeff.shape[:2]
        group = torch.arange(n).repeat_interleave(cols).float()
        unique, inverse = torch.unique(torch.cat((group[:, None], all_coeff.flatten(0, 1).flatten(1)), 1),
                                       dim=0, return_inverse=True)
        inverse = inverse.view(n, cols)
        outputs = []
        for chunk in unique.to(device).split(4):
            idx = (chunk[:, :1].long()*2 + torch.arange(2, device=device)).flatten()
            ids = title_ids[idx].flatten()
            bank = base[idx]
            bank[..., 3*HALF] = chunk[:, 1:].reshape(len(idx), -1)
            bank[..., :KEY] = torch.nn.functional.normalize(bank[..., :KEY], dim=-1)
            hooks = AdaptiveRecall(net, bank, (lex, q[ids]), bridge, table, adapter=gate)
            lanes = ids.repeat_interleave(LIMIT)
            mask = raw["valid"][lanes]
            draft = hooks.before(raw["initial"][lanes], mask)
            chosen, _ = loop(draft, mask, max_revisions=1, force=False,
                             amend_decision=hooks.amend, after_revision=hooks.revise)
            outputs.extend(decode(tok, final_logits(chosen, mask, table)))
        pairs = [[outputs[i:i+3], outputs[i+3:i+6]] for i in range(0, len(outputs), 6)]
        assert len(pairs) == len(unique)
        pred = {"repeat":[pairs[int(row[-1])] for row in inverse]}
        for c, condition in enumerate(SCENARIOS):
            pred[condition] = {}
            for a, arm in enumerate(ARMS):
                pred[condition][arm] = [[pairs[int(row[(c*len(BUDGETS)+j)*len(ARMS)+a])]
                                         for row in inverse] for j in range(len(BUDGETS))]
        predictions[seed] = pred
        print(seed, n, "rules", len(pairs), "distinct paired memory states", flush=True)
    dump(args.store/"predictions.json", predictions)


def hits(guesses, key):
    counts = [sum(g.strip().casefold() == a for pair, labels in
                  zip(y, k["answers"], strict=True) for g, a in zip(pair, labels, strict=True))
              for y, k in zip(guesses, key, strict=True)]
    return dict(correct=sum(counts), perfect=counts.count(6),
                positive=sum(c for c, k in zip(counts, key) if k["positive"]),
                abstained=sum(c for c, k in zip(counts, key) if not k["positive"]))


def curve(groups, key):
    if len(groups) != len(BUDGETS):
        raise ValueError("Expected one result per observation budget")
    steps = [hits(group, key) for group in groups]
    acc = [v["correct"]/(len(key)*6) for v in steps]
    auc = sum((b-a)*(lo+hi)/2 for a, b, lo, hi in zip(BUDGETS, BUDGETS[1:], acc, acc[1:]))/BUDGETS[-1]
    return dict(steps=steps, accuracy=acc, area=auc, gain_area=auc-acc[0],
                sustained_90=next((b for j, b in enumerate(BUDGETS) if min(acc[j:]) >= .9), None))


def score(args):
    predictions = json.loads((args.store/"predictions.json").read_text())
    key = json.loads((args.store/"key.json").read_text())
    weights = load_file(args.store/"episodes.safetensors")
    results = dict(budgets=BUDGETS, tasks=len(key), questions=6*len(key),
                   positive_questions=6*sum(row["positive"] for row in key), seeds={})
    for seed, runs in predictions.items():
        stats = {"repeat":hits(runs["repeat"], key)}
        for condition in SCENARIOS:
            pred = runs[condition]
            coeff = weights[seed+"-"+condition]
            baseline = pred["reset"]
            entries = {}
            for i, arm in enumerate(ARMS):
                metric = curve(pred[arm], key)
                metric["changed_task_budgets"] = sum(a != b for group, reference in
                    zip(pred[arm], baseline, strict=True) for a, b in zip(group, reference, strict=True))
                metric["changed_weights"] = int((coeff[:, :, i] != coeff[:, :, 0]).sum())
                metric["delta_area"] = metric["gain_area"] - entries.get("reset", metric)["gain_area"]
                entries[arm] = metric
            stats[condition] = entries
            stats[condition+"_overlaps"] = int(weights[seed+"-"+condition+"-overlap"].sum())
            print(seed, condition, {k:[r["correct"] for r in v["steps"]] for k,v in entries.items()})
        results["seeds"][seed] = stats
    dump(args.store/"scores.json", results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "capture", "practice", "apply", "read", "score"])
    p.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    p.add_argument("--device", default="cuda")
    for name in ("store", "cache", "adaptive", "fits", "bridge"):
        p.add_argument("--"+name, type=Path, required=name=="store")
    args = p.parse_args()
    args.blind = True
    args.drafts = args.store / "drafts.safetensors"
    args.store.mkdir(parents=True, exist_ok=True)
    print(args.stage, "pid", os.getpid(), flush=True)
    torch.set_num_threads(3)
    if args.stage == "capture":
        return capture(args)
    with torch.inference_mode():
        stages = {"prepare":prepare, "practice":practice, "apply":apply, "read":read, "score":score}
        stages[args.stage](args)


if __name__ == "__main__":
    main()
