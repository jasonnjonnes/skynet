"""Matched additive and delta-rule training with corrections and missing facts."""
import argparse
from collections import defaultdict
from dataclasses import replace
import re
import json
from pathlib import Path
import random

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from .association_trial import Association, datasets, encoded, fit
from .reading import NAMES, PLACES, Question, _normalize


BLIND_NAMES = ("Helen", "Bruce", "Diane", "Derek", "Amir", "Margo", "Paula", "James", "Robin", "Aisha",
               "Kai", "Heidi", "Leah", "Peter", "Sara", "Eric", "Maria", "Victor", "Nina", "Oliver")


def augment(rows, seed, *, blind=False):
    """Preserve the grouping, queries and answers, relabel people consistently per event."""
    rng = random.Random(seed)
    if blind:
        pool = BLIND_NAMES
    else:
        held = {"Nora", "Owen", "Jules", "Ella", "Zoe", "Ivan", "Lucas", "Clara", "Rita", "Theo"}
        pool = [a+b+c for a in "BCDFGHJKLMNPRSTVWZ" for b in "aeiou"
                for c in ("ra", "lo", "m", "n", "vi", "ten", "dy", "ko", "tha", "ren")
                if a+b+c not in held.union(BLIND_NAMES, NAMES)]
    result = []
    pattern = re.compile(r"\b(?:" + "|".join(NAMES) + r")\b")
    for offset in range(0, len(rows), 4):
        group = rows[offset:offset+4]
        if not blind and rng.random() < .5:
            result.extend(group)
            continue
        replacements = dict(zip(NAMES, rng.sample(pool, len(NAMES))))
        def rewrite(text):
            return pattern.sub(lambda m: replacements[m.group(0)], text)
        result.extend(replace(row, passage=rewrite(row.passage), question=rewrite(row.question))
                      for row in group)
    return result


def revisions(seed, groups, *, novel=False, excluded=()):
    rng = random.Random(seed)
    rows, seen = [], set(excluded)
    while len(rows) < 4 * groups:
        a, b, c, missing = rng.sample(NAMES, 4)
        x, y, z, w = rng.sample(PLACES, 4)
        facts = [(a, x), (b, y), (c, z)]
        rng.shuffle(facts)
        if novel:
            statement = "{} entered the {}."
            again = "Later, {} went to the {}."
            q = "Which place is {} in now?"
        else:
            statement = rng.choice(("{} went to the {}.", "{} walked to the {}.", "{} headed to the {}."))
            again = rng.choice(("{} went to the {}.", "Then {} walked to the {}."))
            q = rng.choice(("Where is {}?", "Where is {} now?", "Where can you find {}?"))
        # The person who moved is not always last. Only the new fact about
        # them must be later. All questions share a single passage.
        old_index = facts.index((a, x))
        statements = [statement.format(who, where) for who, where in facts]
        statements.insert(rng.randrange(old_index+1, 4), again.format(a, w))
        text = " ".join(statements)
        # Deduplicate the ordered facts irrespective of their wording.
        signature = (tuple(facts), a, w)
        if signature in seen:
            continue
        seen.add(signature)
        for who, where, category in ((a, w, "revised"), (b, y, "stable"), (c, z, "stable"), (missing, "unknown", "unknown")):
            rows.append(Question(text, q.format(who), (where,), category))
    return rows, seen


@torch.no_grad()
def assess(model, tok, bundle):
    memory = model.write(bundle.passage)
    responses = model.generate(tok, memory, bundle.question)
    stats = defaultdict(list)
    examples = []
    for item, answer in zip(bundle.items, responses, strict=True):
        ok = _normalize(answer) == _normalize(item.answers[0])
        stats[item.family].append(ok)
        if not ok and len(examples) < 6:
            examples.append(dict(text=item.passage, question=item.question, answer=item.answers[0], actual=answer))
    hits = [all(_normalize(a) == _normalize(q.answers[0]) for a, q in zip(responses[i:i+4], bundle.items[i:i+4]))
            for i in range(0, len(responses), 4)]
    return dict(scores={k: [sum(v), len(v)] for k, v in stats.items()}, complete=sum(hits), errors=examples)


def run(args):
    torch.set_num_threads(3)
    base = json.loads(args.cache.with_suffix(".json").read_text())
    overlay = Path(base["source"])
    old = json.loads((args.start / "report.json").read_text())
    if old["cache"]["source_digest"] != base["source_digest"]:
        raise ValueError("Writer was trained on a different overlay")
    tok = Tokenizer.from_file(str(overlay / "tokenizer.json"))
    cache = load_file(args.cache, device=args.device)
    previous = datasets(json.loads((overlay / "report.json").read_text())["seed"])
    train, seen = revisions(8111, 1600)
    fresh, seen = revisions(521, 192, excluded=seen)
    transfer, _ = revisions(1117, 192, excluded=seen, novel=True)
    # Preserve easy cases through interleaving. No evaluation labels are used to select examples.
    training = train + previous["train"]
    if args.wide:
        training = augment(training, 77)
    blind, _ = revisions(98931, 192, excluded=seen)
    data = {k: encoded(tok, rows, args.device) for k, rows in
            dict(train=training, fresh=fresh, transfer=transfer, blind=augment(blind, 5454, blind=True),
                 retention=previous["fresh"], names=previous["new_names"]).items()}
    report = []
    if args.restore:
        run_info = json.loads((args.restore / "report.json").read_text())
        if any(t.get("wide", False) != args.wide or
               (t["mode"] != "before" and (args.steps, args.lr, args.batch) !=
                (t["steps"], t["lr"], t["batch"])) for t in run_info):
            raise ValueError("Restored training conditions differ from the requested protocol")
    args.output.mkdir(parents=True, exist_ok=False)
    for seed in args.seeds:
        state = load_file(args.start / f"ordered-{seed}.safetensors", device=args.device)
        for mode in ("before", "add", "delta"):
            if mode == "before" or args.restore:
                model = Association(cache, tok.token_to_id("<pad>"), delta=mode=="delta").to(args.device).eval()
                weights = state if mode == "before" else load_file(
                    args.restore / f"{mode}-{seed}.safetensors", device=args.device)
                model.load_state_dict(weights)
            else:
                model, _ = fit(cache, tok, data["train"], args, seed, "ordered", start=state, delta=mode=="delta")
                save_file(model.state_dict(), args.output / f"{mode}-{seed}.safetensors")
            result = {k: assess(model, tok, bundle) for k, bundle in data.items() if k != "train"}
            report.append(dict(mode=mode, seed=seed, wide=args.wide, tests=result, steps=0 if mode=="before" else args.steps,
                               batch=args.batch, lr=args.lr))
            print(seed, mode, [(k, v["complete"], v["scores"]) for k, v in result.items()], flush=True)
            (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--start", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 41])
    p.add_argument("--restore", type=Path, help="Re-evaluate a previous directory without further training")
    p.add_argument("--wide", action="store_true", help="Vary names on approximately half of the training events")
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    if args.batch % 4 or min(args.lr, args.batch, args.steps) <= 0:
        p.error("Use a positive batch divisible by four, steps and learning rate")
    run(args)
