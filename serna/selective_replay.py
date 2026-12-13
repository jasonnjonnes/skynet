"""Compare replay policies while a saved delta writer learns object changes."""
import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from .association_trial import Association, datasets, encoded
from .reading import OBJECTS, PLACES, _normalize
from .revision_trial import augment, revisions


MODES = ("none", "uniform", "weak")


def possessions(rows):
    """Map novel-style revision stories bijectively to changes in what someone carries."""
    mapping = dict(zip(PLACES, OBJECTS))
    pattern = re.compile(r"\b(?:" + "|".join(PLACES) + r")\b")
    result = []
    for item in rows:
        passage = pattern.sub(lambda m: mapping[m[0]], item.passage)
        passage = passage.replace(" entered the ", " carried the ").replace(" went to the ", " switched to the ")
        person = item.question.removeprefix("Which place is ").removesuffix(" in now?")
        result.append(replace(item, passage=passage, question=f"What is {person} carrying now?",
                              answers=(mapping.get(item.answers[0], item.answers[0]),)))
    return result


def splits(seed):
    previous = datasets(seed)
    old, seen = revisions(8111, 1600)
    # Reconstruct the exact old wide-training set, including its relabeling RNG.
    old = augment(old + previous["train"], 77)
    groups = [old[i:i+4] for i in range(0, len(old), 4)]
    random.Random(331).shuffle(groups)
    sentinel = [q for group in groups[:32] for q in group]
    reserved = {q.passage for q in sentinel}
    pool = [q for g in groups[32:] if reserved.isdisjoint(x.passage for x in g) for q in g]

    retention, seen = revisions(521, 192, excluded=seen)
    current, seen = revisions(3643, 1024, novel=True, excluded=seen)
    fresh, seen = revisions(7011, 96, novel=True, excluded=seen)
    blind, _ = revisions(8123, 96, novel=True, excluded=seen)
    current = augment(possessions(current), 121)
    tests = dict(fresh=possessions(fresh), blind=augment(possessions(blind), 791, blind=True),
                 revisions=retention, bindings=previous["fresh"])
    train_passages = {q.passage for q in current + old}
    if any(q.passage in train_passages for test in tests.values() for q in test):
        raise ValueError("Evaluation passage appeared in training")
    return current, pool, sentinel, tests


def schedule(seed, steps, current, old, batch, replay):
    """Sample intact four-question groups once for all three modes."""
    if not (0 < replay < batch and batch % 4 == replay % 4 == 0 and
            0 < batch-replay <= current and old >= replay*4 and steps > 0):
        raise ValueError("Use positive batches of whole groups fitting the training sets")
    rng = random.Random(seed)
    new_ids = [rng.sample(range(current // 4), (batch-replay) // 4) for _ in range(steps)]
    candidates = [rng.sample(range(current // 4, (current + old) // 4), replay) for _ in range(steps)]
    return torch.tensor(new_ids), torch.tensor(candidates)


def indices(groups):
    return (4 * groups[:, None] + torch.arange(4, device=groups.device)).flatten()


def losses(model, data, take, bos):
    """Mean NLL per answer, so long spellings do not dominate replay."""
    context = model.lookup(model.write(data.passage[take]), data.question[take])
    y = data.answer[take]
    logits = model.decode(context, F.pad(y[:, :-1], (1, 0), value=bos))
    nll = F.cross_entropy(logits.transpose(1, 2), y, ignore_index=model.pad, reduction="none")
    return nll.sum(1) / y.ne(model.pad).sum(1)


def select(candidates, answer_losses, mode):
    # Both arms score the same number of candidates. Uniform ignores those scores.
    count = len(candidates) // 4
    if mode == "uniform":
        return candidates[:count]
    if mode == "weak":
        difficulty = answer_losses.view(-1, 4).mean(1)
        return candidates[difficulty.topk(count).indices]
    raise ValueError(mode)


def fit(model, data, sentinel, plan, bos, mode, lr, max_drift=None, window=16):
    """Train on a fixed schedule. Optional guard discards whole blocks including Adam moments."""
    if mode not in MODES:
        raise ValueError(mode)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)

    @torch.no_grad()
    def measure():
        return losses(model, sentinel, slice(None), bos).mean().item()

    baseline = measure()
    rejected = []
    accepted = 0
    steps = len(plan[0])
    model.train()
    for start in range(0, steps, window):
        if max_drift is not None:
            snapshot = deepcopy(model.state_dict()), deepcopy(opt.state_dict())
        stop = min(steps, start + window)
        for i in range(start, stop):
            groups = plan[0][i]
            if mode != "none":
                choices = plan[1][i]
                with torch.no_grad():
                    ranking = losses(model, data, indices(choices), bos)
                    groups = torch.cat((groups, select(choices, ranking, mode)))
            opt.zero_grad(set_to_none=True)
            loss = losses(model, data, indices(groups), bos).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        if max_drift is not None and not (measure() <= baseline + max_drift):
            model.load_state_dict(snapshot[0])
            opt.load_state_dict(snapshot[1])
            opt.zero_grad(set_to_none=True)
            rejected.append([start, stop])
        else:
            accepted += stop - start
    model.eval()
    return dict(steps=steps, accepted=accepted, rejected_blocks=rejected,
                sentinel_before=baseline, sentinel_after=measure(),
                current_rows=steps * plan[0].size(1) * 4,
                replay_rows=0 if mode == "none" else steps * plan[1].size(1))


@torch.no_grad()
def predict(model, tok, data):
    # Gold answers are not supplied to generation, even as a candidate list.
    output = model.generate(tok, model.write(data.passage), data.question)
    return [bool(_normalize(a)) and _normalize(a) == _normalize(q.answers[0])
            for a, q in zip(output, data.items, strict=True)]


def compare(items, initial, final):
    def changes(before, after):
        lost = sum(a and not b for a, b in zip(before, after, strict=True))
        return dict(correct=sum(after), total=len(after), lost=lost, gained=sum(after)-sum(before)+lost)

    def complete(scores):
        return [all(scores[i:i+4]) for i in range(0, len(scores), 4)]

    by_family = {}
    for family in sorted({x.family for x in items}):
        pick = [i for i, q in enumerate(items) if q.family == family]
        by_family[family] = changes([initial[i] for i in pick], [final[i] for i in pick])
    return dict(questions=changes(initial, final), all_four=changes(complete(initial), complete(final)),
                families=by_family)


def run(args):
    torch.set_num_threads(3)
    base = json.loads(args.cache.with_suffix(".json").read_text())
    overlay = Path(base["source"])
    info = (overlay / "report.json").read_bytes()
    if hashlib.sha256(info).hexdigest() != base["source_digest"]:
        raise ValueError("Cache and overlay differ")
    prior = json.loads((args.start / "report.json").read_text())
    if not set(args.seeds) <= {t["seed"] for t in prior if t["mode"] == "delta" and t.get("wide")}:
        raise ValueError("Expected a prior wide delta trial for every requested seed")
    tok = Tokenizer.from_file(str(overlay / "tokenizer.json"))
    cache = load_file(args.cache, device=args.device)
    current, pool, reserved, held = splits(json.loads(info)["seed"])
    train = encoded(tok, current + pool, args.device)
    sentinel = encoded(tok, reserved, args.device)
    tests = {k: encoded(tok, rows, args.device) for k, rows in held.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  source_digest=base["source_digest"], trials=[])
    for seed in args.seeds:
        state = load_file(args.start / f"delta-{seed}.safetensors", device=args.device)
        model = Association(cache, tok.token_to_id("<pad>"), delta=True).to(args.device).eval()
        model.load_state_dict(state)
        plan = tuple(ids.to(args.device) for ids in schedule(
            seed, args.steps, len(current), len(pool), args.batch, args.replay))
        before = {k: predict(model, tok, bundle) for k, bundle in tests.items()}
        for mode in ("before", *MODES):
            stats = dict(steps=0, accepted=0)
            if mode != "before":
                model.load_state_dict(state)
                start = time.perf_counter()
                stats = fit(model, train, sentinel, plan, tok.token_to_id("<bos>"),
                            mode, args.lr, args.max_drift)
                stats["seconds"] = time.perf_counter() - start
                save_file(model.state_dict(), args.output / f"{mode}-{seed}.safetensors")
            results = {}
            for k, bundle in tests.items():
                after = before[k] if mode == "before" else predict(model, tok, bundle)
                results[k] = compare(bundle.items, before[k], after)
            report["trials"].append(dict(seed=seed, mode=mode, tests=results, **stats))
            print(seed, mode, stats["accepted"], {k: v["all_four"] for k, v in results.items()}, flush=True)
            (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--start", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 41])
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--replay", type=int, default=16, help="Old rows per batch, omitted for no replay")
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--max-drift", type=float, help="Optional old train NLL increase allowed every 16 updates")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    if not (math.isfinite(args.lr) and args.lr > 0) or (
            args.max_drift is not None and not (math.isfinite(args.max_drift) and args.max_drift >= 0)):
        p.error("Use a positive learning rate and nonnegative guard threshold")
    run(args)
