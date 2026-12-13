"""Evaluate relation transfer after two independent observation processes and a restart."""
import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .retention_probe import dump
from .span_memory import decode, load_source
from .transfer_memory import Lexicon, fresh
from .two_fact import encode, from_file

SEEDS = (7, 19, 41)
SETS = ("baseline", "challenge")


def prepare(args):
    from .transfer_challenge import challenge
    root = args.store
    obs, questions, key = challenge()
    if args.blind:
        # An independent, larger sample after inspecting the initial experiment.
        extra, prompts, metadata = challenge(seed=690204, groups=24)
        for panel, replacement in (("fresh", "is made of"), ("independent", "is independent of")):
            for statements, qs, row in zip(extra, prompts, metadata, strict=True):
                if row["domain"] != "materials":
                    continue
                obs.append([s.replace("is made of", replacement) for s in statements])
                questions.append(qs)
                k = dict(row, domain=panel, pair=len(key)//2)
                if panel == "independent":
                    k.update(answers=["unknown"]*3, links=["unknown"]*3)
                key.append(k)
    small = [json.loads((args.baseline / (k + ".json")).read_text()) for k in ("observations", "questions")]
    answers = [["electricity", "light", "sound"], ["light", "sound", "electricity"]] * 2
    answers += [["park", "bank", "school"], ["bank", "school", "park"]]
    labels = [dict(domain=("wire", "invented", "cars")[i//2], pair=i//2, answers=y)
              for i, y in enumerate(answers)]
    if args.experience:
        from .transfer_evidence import demonstrations
        dump(root / "examples.json", [demonstrations(), demonstrations(reverse=True)])
        extra, prompts, metadata = challenge(seed=1290512, groups=16)
        for panel, replacement in (("novel_yes", "is tavled by"), ("novel_no", "is wexled by")):
            for statements, qs, row in zip(extra, prompts, metadata, strict=True):
                if row["domain"] != "nonce":
                    continue
                obs.append([s.replace("is made of", replacement) for s in statements])
                questions.append(qs)
                k = dict(row, domain=panel, pair=len(key)//2)
                if panel == "novel_no":
                    k.update(answers=["unknown"]*3, links=["unknown"]*3)
                key.append(k)
    worlds = {"baseline": small[0], "challenge": obs}
    for idx in (0, 1):
        rows = {name: [r[:len(r)//2] if idx == 0 else r[len(r)//2:] for r in episodes]
                for name, episodes in worlds.items()}
        dump(root / f"observations-{idx}.json", rows)
    dump(root / "questions.json", {"baseline": small[1], "challenge": questions})
    dump(root / "key.json", {"baseline": labels, "challenge": key})


def models(args):
    cache, tok = load_source(args.cache, "cpu")
    yield "old", from_file(cache, tok, args.adaptive / "mixed-7.safetensors", "cpu"), tok
    for seed in SEEDS:
        net, tok = fresh(args, seed)
        net.load_state_dict(load_file((args.fits or args.store) / f"relations-{seed}.safetensors"))
        yield str(seed), net.eval().requires_grad_(False), tok


def learn(args):
    from .transfer_evidence import learn as estimate
    path = args.store / "evidence.safetensors"
    if path.exists():
        raise FileExistsError(path)
    worlds = json.loads((args.store / "examples.json").read_text())
    tensors = {}
    for kind, net, tok in models(args):
        if kind != "old":
            for i, examples in enumerate(worlds):
                tensors[f"{kind}-{i}"] = estimate(net, tok, examples)
    save_file(tensors, path)
    print("Learned rows", {k:len(v) for k, v in tensors.items()})


def write(args, idx):
    root = args.store
    path = root / f"bank-{idx}.safetensors"
    if path.exists():
        raise FileExistsError(path)
    observations = json.loads((root / f"observations-{idx}.json").read_text())
    evidence = load_file(root / "evidence.safetensors") if args.experience else None
    saved = {}
    for kind, net, tok in models(args):
        for panel, rows in observations.items():
            events = [s for row in rows for s in row]
            n, m = len(rows), len(rows[0])
            if kind == "old":
                result = net.write(encode(tok, events, "cpu").view(n, m, -1))
            else:
                lex = Lexicon(tok, net.codes, events)
                ids = lex.encode(events).view(n, m, -1)
                result = net.write(lex, ids)
                if evidence is not None:
                    from .transfer_evidence import apply
                    saved[f"reversed-{kind}-{panel}"] = apply(net, lex, ids, result, evidence[kind+"-1"])
                    result = apply(net, lex, ids, result, evidence[kind+"-0"])
            if not torch.isfinite(result).all():
                raise ValueError("Nonfinite write")
            saved[f"{kind}-{panel}"] = result
    save_file(saved, path)
    print("Saved", path, sorted(saved))


def load_banks(root):
    a, b = [load_file(root / f"bank-{i}.safetensors") for i in (0, 1)]
    if a.keys() != b.keys():
        raise ValueError("Incomplete write")
    return {k: torch.cat((a[k], b[k]), dim=1) for k in a}


def recall(args):
    banks = load_banks(args.store)
    questions = json.loads((args.store / "questions.json").read_text())
    output = {}
    for kind, net, tok in models(args):
        output[kind] = {}
        for panel, rows in questions.items():
            if rows[::2] != rows[1::2]:
                raise ValueError("Mismatched pair")
            texts = [q for row in rows for q in row]
            memory = banks[f"{kind}-{panel}"]
            if kind == "old":
                cue = net.query(encode(tok, texts, "cpu"))
            else:
                lex = Lexicon(tok, net.codes, texts)
                cue = net.query((lex, lex.encode(texts)))
            def answers(state):
                values = decode(tok, net.logits(state))
                return [values[i:i+3] for i in range(0, len(values), 3)]
            guesses = {}
            for mode, selected in (("matched", memory), ("empty", torch.zeros_like(memory)),
                                   ("swapped", memory[torch.arange(len(memory)) ^ 1])):
                first = net.lookup(selected, cue)
                second = net.lookup(selected, first[0], first[2])
                if mode == "matched":
                    guesses["first"] = answers(first)
                guesses[mode] = answers(second)
            if args.experience and kind != "old":
                reversed_bank = banks[f"reversed-{kind}-{panel}"]
                first = net.lookup(reversed_bank, cue)
                guesses["opposite"] = answers(net.lookup(reversed_bank, first[0], first[2]))
            output[kind][panel] = guesses
    dump(args.store / "reader.json", output)


def regional(args):
    from .retention_probe import load_models, versions
    from .memory_bridge import RecallBridge
    model, _, tok = load_models(args)
    bridge = RecallBridge()
    bridge.load_state_dict(load_file(args.bridge))
    bridge.to("cuda").eval().requires_grad_(False)
    before = versions(model)
    with torch.inference_mode():
        evaluate_regional(args, model, tok, bridge)
    if versions(model) != before:
        raise RuntimeError("Unexpected model change")
    print("Core version and pointer checks passed")


def evaluate_regional(args, model, tok, bridge):
    from .custom import Event
    from .adaptive_facts import AdaptiveRecall, HaltAdapter
    from .two_fact import KEY
    from .language import _precision
    from .memory_bridge import prompts
    from .span_memory import LIMIT
    from .two_fact_drafts import capture
    from .two_fact_loop import LinkedRecall, final_logits

    questions = json.loads((args.store / "questions.json").read_text())
    adaptive = args.stage == "adaptive"
    if adaptive:
        # Same facts, ask for the directly stated outcome instead. No correct
        # response, positive flag or depth label is passed to either hook.
        questions["direct"] = [["What does copper conduct?", "What does glass transmit?",
                                "What does foam absorb?"]] * 2
    titles = sorted({q for rows in questions.values() for row in rows for q in row})
    index = {q:i for i, q in enumerate(titles)}
    device = model.tokens.weight.device
    banks = load_banks(args.store)
    raw = capture(model, tok, titles)
    initial, valid, table = [raw[k].to(device) for k in ("initial", "valid", "table")]
    results, live, depths = {}, {}, {}
    print("Captured fresh drafts for", len(titles), "unique questions", flush=True)
    for kind, net, _ in models(args):
        if kind == "old":
            continue
        results[kind] = {}
        net.to(device)
        lex = Lexicon(tok, net.codes, titles)
        lex.entity, lex.rel = lex.entity.to(device), lex.rel.to(device)
        token_ids = lex.encode(titles).to(device)

        if adaptive:
            depths[kind] = {}
            gate = HaltAdapter().to(device)
            gate.load_state_dict(load_file(args.adaptive / f"gate-{kind}.safetensors"))
            gate.eval().requires_grad_(False)
        def hooks(memory, ids):
            if adaptive:
                return AdaptiveRecall(net, memory, (lex, token_ids[ids]), bridge, table, adapter=gate)
            return LinkedRecall(net, memory, (lex, token_ids[ids]), bridge, table)

        for panel, rows in questions.items():
            source = "baseline" if panel == "direct" else panel
            bank = banks[f"{kind}-{source}"][:len(rows)].to(device)
            if adaptive:
                # Gate calibration used unit length keys. The relation reader
                # normalizes both halves independently, so its lookup is invariant.
                bank[..., :KEY] = torch.nn.functional.normalize(bank[..., :KEY], dim=-1)
                depths[kind][panel] = []
            results[kind][panel] = {}
            modes = ("matched", "empty", "swapped") if adaptive else ("matched", "empty", "swapped", "auto", "bypass")
            for mode in modes:
                selected = bank
                if mode == "swapped":
                    selected = bank[torch.arange(len(bank), device=device) ^ 1]
                elif mode == "empty":
                    selected = torch.zeros_like(bank)
                guesses = []
                for start in range(0, len(rows), 4):
                    group = rows[start:start+4]
                    ids = torch.tensor([index[q] for row in group for q in row], device=device)
                    h = hooks(selected[start:start+4], ids)
                    lanes = ids.repeat_interleave(LIMIT)
                    mask = valid[lanes]
                    draft = h.before(initial[lanes], mask)
                    if mode == "bypass":
                        chosen = h.revise(draft, mask, 0)
                    else:
                        chosen, trace = model.reasoner(draft, mask, force=not adaptive and mode != "auto",
                                                        amend_decision=h.amend if adaptive else None,
                                                        max_revisions=1, after_revision=h.revise)
                        if adaptive and mode == "matched":
                            depth = trace.depth[h.indices(chosen, mask)].view(-1, 3, LIMIT).float().mean(-1)
                            depths[kind][panel].extend(depth.tolist())
                    guesses.extend(decode(tok, final_logits(chosen, mask, table)))
                results[kind][panel][mode] = [guesses[i:i+3] for i in range(0, len(guesses), 3)]
            if panel == "baseline":
                direct = []
                for i, row in enumerate(rows[:2]):
                    for q in row:
                        h = hooks(bank[i:i+1], torch.tensor([index[q]], device=device))
                        prefix = torch.tensor(prompts(tok, [q]), device=device).repeat(LIMIT, 1)
                        mask = torch.ones_like(prefix, dtype=torch.bool)
                        with _precision(device):
                            step = model.observe(prefix, torch.full((LIMIT,), Event.SPEECH, device=device),
                                                 model.initial_state(LIMIT), update_memory=False,
                                                 valid=mask, handoff="direct", before_reasoning=h.before,
                                                 amend_decision=h.amend if adaptive else None,
                                                 after_revision=h.revise, max_revisions=1,
                                                 force_revisions=not adaptive)
                        direct.extend(decode(tok, final_logits(step.hidden, mask, table)))
                live[kind] = [direct[:3], direct[3:]]
                print("Live", kind, live[kind], flush=True)
    if adaptive:
        dump(args.store / "adaptive.json", results)
        dump(args.store / "adaptive-live.json", live)
        dump(args.store / "adaptive-depth.json", depths)
    else:
        dump(args.store / "regional.json", results)
        dump(args.store / "live.json", live)


def summarize(rows, guesses, domain):
    idx = [i for i, r in enumerate(rows) if r["domain"] == domain]
    def compare(a, b):
        return a.strip().casefold() == b.strip().casefold()
    def hits(mode, i):
        return [compare(a,b) for a,b in zip(guesses[mode][i], rows[i]["answers"], strict=True)]
    if any(len(v) != len(rows) for v in guesses.values()):
        raise ValueError("Wrong episode count")
    if not all(rows[i]["pair"] == rows[i ^ 1]["pair"] for i in idx):
        raise ValueError("Unpaired key")
    stats = {}
    for mode in guesses:
        positives, absent = [], []
        for i in idx:
            for hit, label in zip(hits(mode, i), rows[i]["answers"], strict=True):
                (absent if label == "unknown" else positives).append(hit)
        stats[mode] = dict(positive=sum(positives), n=len(positives), abstained=sum(absent),
                           missing=len(absent), correct=sum(positives)+sum(absent))
    stats["pairs"] = len(idx)//2
    stats["perfect_pairs"] = sum(all(hits("matched", i) + hits("matched", i+1)) for i in idx[::2])
    stats["swapped_follows_other"] = all(guesses["swapped"][i] == guesses["matched"][i ^ 1] for i in idx)
    return stats


def score(args):
    root = args.store
    def read(name):
        return json.loads((root / (name+".json")).read_text())
    key = read("key")
    report = {}
    for path in ("reader", "regional"):
        runs = read(path)
        report[path] = {}
        for k, panels in runs.items():
            scores = {}
            for panel, guesses in panels.items():
                rows = key[panel]
                for domain in dict.fromkeys(row["domain"] for row in rows):
                    scores[domain] = summarize(rows, guesses, domain)
            report[path][k] = scores
            print(path, k, {d:s["matched"]["correct"] for d,s in scores.items()})
        if path == "regional":
            report["live_agrees"] = {k: runs[k]["baseline"]["matched"][:2] == values
                                     for k, values in read("live").items()}
    dump(root / "scores.json", report)


def score_adaptive(args):
    def read(name):
        return json.loads((args.store / (name + ".json")).read_text())
    key, live, depth = read("key"), read("adaptive-live"), read("adaptive-depth")
    key["direct"] = [dict(r, domain="direct") for r in key["baseline"][:2]]
    stats = {}
    for seed, data in read("adaptive").items():
        results = {"live_agrees": live[seed] == data["baseline"]["matched"][:2]}
        for panel, guesses in data.items():
            rows = key[panel]
            for name in dict.fromkeys(r["domain"] for r in rows):
                s = summarize(rows, guesses, name)
                revisions = [v for i,r in enumerate(rows) if r["domain"] == name for v in depth[seed][panel][i]]
                s["revision_rate"] = sum(revisions)/len(revisions)
                results[name] = s
        stats[seed] = results
        print(seed, "live", results["live_agrees"],
              {d:(v["matched"]["correct"], round(v["revision_rate"], 2))
               for d,v in results.items() if isinstance(v,dict)})
    dump(args.store / "adaptive-scores.json", stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "learn", "write0", "write1", "recall", "regional", "adaptive", "score", "score-adaptive"])
    p.add_argument("--experience", action="store_true")
    p.add_argument("--fits", type=Path)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    for name in ("store", "baseline", "adaptive", "cache", "bridge"):
        p.add_argument("--" + name, type=Path, required=name == "store")
    args = p.parse_args()
    if args.experience and not args.blind:
        p.error("--experience runs with --blind")
    if args.stage == "prepare" and not args.baseline:
        p.error("Pass the existing six-world fixture directory via --baseline")
    if args.stage not in ("prepare", "score", "score-adaptive") and not (args.cache and args.adaptive):
        p.error("Pass --cache and --adaptive for these model weights")
    if args.stage in ("regional", "adaptive") and not args.bridge:
        p.error("Pass --bridge for regional decoding")
    torch.set_num_threads(3)
    print(args.stage, "PID", os.getpid(), flush=True)
    if args.stage == "prepare":
        prepare(args)
    elif args.stage in ("regional", "adaptive"):
        regional(args)
    elif args.stage == "score-adaptive":
        score_adaptive(args)
    elif args.stage == "score":
        score(args)
    else:
        with torch.inference_mode():
            if args.stage == "learn":
                learn(args)
            elif args.stage == "recall":
                recall(args)
            else:
                write(args, int(args.stage[-1]))


if __name__ == "__main__":
    main()
