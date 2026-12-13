"""Matched negation and question interventions for the experimental memory writer."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import random

import torch
from safetensors.torch import load_file

from .context_trial import LENGTH, STREAMS, TRAIN, dump, get, grade, save_new
from .transfer_memory import words


CANONICAL = ("The {color} lamp is not {state}. The {other} lamp is {other_state}.",
             "The {color} lamp is {state}. The {other} lamp is not {other_state}.")
COLORS = ("red", "blue")
NOVEL = ("amber", "violet")
CELLS = tuple(product((0, 1), repeat=3))


def grid(form, colors):
    rows = []
    for x, y, q in CELLS:
        a, b = (text.format(color=colors[0], other=colors[1],
                            state=("off", "on")[x], other_state=("off", "on")[y])
                for text in form)
        if Counter(words(a)) != Counter(words(b)) or a == b:
            raise ValueError("Each pair needs different sentences with identical word counts")
        rows.append((colors[q], a, b))
    return rows


def label_grid():
    # A direct follow-up to the quoted-label failure. Only one lamp exists here.
    rows = []
    for x, y, q in CELLS:
        color = NOVEL[q]
        state, extra = ("off", "on")[(x, y)[q]], ("ready", "empty")[(y, x)[q]]
        a = f"The {color} lamp is not {state}. A label reads '{extra}'."
        b = f"The {color} lamp is {state}. A label reads 'not {extra}'."
        rows.append((color, b, a) if q else (color, a, b))
    return rows


def first_is_on():
    # Evaluator only. A negates the first lamp, B negates the second.
    return torch.tensor([not x if q == 0 else bool(y) for x, y, q in CELLS])


def practice_indices(source):
    rng = random.Random(192423)
    indices = []
    for s in range(STREAMS):
        slots = {}
        row = []
        for item in source[s*LENGTH:s*LENGTH+TRAIN]:
            verb = item["verb"]
            if verb not in slots:
                slots[verb] = rng.sample(range(8), 8)
            row.append(slots[verb].pop())
        if len(slots) != 4 or any(slots.values()):
            raise ValueError("Incomplete practice grid")
        indices.append(row)
    return torch.tensor(indices)


def prepare(args):
    # Seat the two existing reports at the two new descriptions. If the queried
    # lamp in A is on, A gets the report that previously had red on. This keeps
    # activity-specific reliability and the six original question keys valid.
    audit = get(args.source, "audit")
    indices = practice_indices(audit)
    original = torch.tensor([r["red_on"] for r in audit if r["phase"] == "practice"])
    swap = first_is_on()[indices] != original.view(STREAMS, TRAIN)
    rewards = load_file(args.source/"reward-table.safetensors")
    mapped = {k:torch.where(swap[..., None], v.flip(-1), v) for k, v in rewards.items()}
    save_new(args.store, "practice", {"indices":indices, **mapped})
    dump(args.store/"practice-text.json", {"canonical":grid(CANONICAL, COLORS)})


def prepare_exam(args):
    if args.repeat_from:
        from .scope_replication import PHRASES
        colors = ("orange","silver")
    else:
        from .scope_phrases import PHRASES
        colors = NOVEL
    if not (args.store/"policy.safetensors").is_file():
        raise RuntimeError("Freeze the practice policy before constructing the exam")
    panels = {"canonical":grid(CANONICAL, COLORS), "reordered":grid(CANONICAL, COLORS[::-1]),
              "novel":grid(CANONICAL, colors), "label":label_grid()}
    for name, a, b in PHRASES:
        if name in panels:
            raise ValueError("Duplicate template")
        panels[name] = grid((a,b), colors)
    dump(args.store/"exam-text.json", panels)


def capture(args, phase):
    from .custom import Event
    from .language import _precision
    from .retention_probe import load_models, versions

    panels = get(args.store, phase+"-text")
    texts = sorted({f"Check {q}. {text}" for rows in panels.values()
                    for q,a,b in rows for text in (a,b)})
    model, _, tok = load_models(args)
    before = versions(model)
    device = model.tokens.weight.device
    bos, pad = tok.token_to_id("<bos>"), tok.token_to_id("<pad>")
    cache = {}
    with torch.inference_mode():
        for i in range(0, len(texts), 8):
            chunk = texts[i:i+8]
            ids = [torch.tensor([bos]+row.ids) for row in tok.encode_batch(chunk, add_special_tokens=False)]
            x = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=pad).to(device)
            with _precision(device):
                event = torch.full((len(x),), Event.SPEECH, device=device)
                step = model.observe(x, event, model.initial_state(len(x)), valid=x.ne(pad),
                                     update_memory=True, handoff="direct")
            for j, text in enumerate(chunk):
                cache[text] = (step.state.subconscious[j].float().cpu(), step.memory_address[j].float().cpu())
    bank = {}
    for name, rows in panels.items():
        for i, source in enumerate(("native", "address")):
            bank[name+"-"+source] = torch.stack([cache[f"Check {q}. {text}"][i]
                                                 for q,a,b in rows for text in (a,b)]).view(8, 2, -1)
    if versions(model) != before or not all(torch.isfinite(x).all() for x in bank.values()):
        raise RuntimeError("Checkpoint changed or invalid state")
    save_new(args.store, phase+"-native", bank)
    print(phase, len(texts), "distinct descriptions, regional parameters unchanged", flush=True)

def summarize(logits, outcomes, red_on, winner):
    # logits: fits x streams x held tasks x 8. Positive means A. A corresponds
    # to the old second report iff the queried lamp and old red status differ.
    swap = (first_is_on() != red_on[...,None]).long()
    answer = (logits < 0).long()
    chosen = answer ^ swap
    hits = chosen == winner[...,None]
    scores = outcomes.gather(-1, chosen)
    # The swapped-order trial requires the same underlying evidence. A tie
    # that always selects the first entry cannot pass both orientations.
    reversed_choice = ((-logits < 0).long() ^ 1) ^ swap
    both = hits & (reversed_choice == winner[...,None])
    query_pairs = hits.unflatten(-1, (4,2)).all(-1)
    # Change only the other lamp's predicate while keeping the query fixed.
    unchanged = torch.stack([hits[...,i] & hits[...,j] for i,j in
                             ((0,2),(4,6),(1,5),(3,7))], dim=-1)
    per_stream = scores.mean((0,2,3))
    stats = dict(answers=scores.mean().item(), selection=hits.float().mean().item(),
                 both_orders=both.float().mean().item(), ties=(logits == 0).float().mean().item(),
                 query_flip=query_pairs[...,[0,3]].float().mean().item(),
                 query_stay=query_pairs[...,[1,2]].float().mean().item(),
                 distractor=unchanged.float().mean().item(),
                 all_eight=hits.all(-1).float().mean().item(),
                 by_reader=scores.mean((1,2,3)).tolist())
    return stats, per_stream


def score(args):
    import numpy as np
    source = args.source
    held = [m for m in get(source,"audit") if m["phase"] == "test"]
    red_on = torch.tensor([m["red_on"] for m in held]).view(STREAMS,-1)
    winner = torch.tensor([m["winner"] for m in held]).view(STREAMS,-1)
    keys, answers = get(source,"test-key"), get(source,"test-answers")
    seeds = sorted(answers)
    outcomes = torch.tensor([[[sum(grade(w, gold))/6 for w in options[:2]]
                               for options,gold in zip(answers[s],keys,strict=True)] for s in seeds])
    outcomes = outcomes.view(len(seeds),STREAMS,LENGTH-TRAIN,2)
    if not torch.equal(winner.expand(len(seeds),-1,-1), outcomes.argmax(-1)):
        raise RuntimeError("Reader and assignment disagree")
    logits = load_file(args.store/"logits.safetensors")
    modes = sorted(k.split("-")[-1] for k in logits if k.startswith("canonical/"+seeds[0]+"-"))
    panels = get(args.store,"exam-text")
    report, streams = {}, {}
    for name in panels:
        panel = report[name] = {}
        streams[name] = {}
        for mode in modes:
            values = torch.stack([logits[name+"/"+s+"-"+mode] for s in seeds])
            stats, per_stream = summarize(values, outcomes, red_on, winner)
            if name == "label":
                # In this panel the other assertion is printed text. Changing
                # the query also changes the body, so exclude query metrics.
                for key in ("query_flip","query_stay"):
                    stats.pop(key)
            panel[mode], streams[name][mode] = stats, per_stream
    novel = [k for k in panels if k not in {"canonical","reordered","novel","label"}]
    rng = np.random.default_rng(21494)
    sample = rng.integers(STREAMS,size=(4000,STREAMS))
    report["held_out_forms"] = {}
    for mode in modes:
        mean = {k:float(np.mean([report[name][mode][k] for name in novel]))
                for k in report[novel[0]][mode] if k != "by_reader"}
        for control in (("pairs","random","window","noise") if args.repeat_from else ("pairs","random")):
            gap = torch.stack([streams[k][mode]-streams[k][control] for k in novel]).mean(0).numpy()
            mean["gap_"+control] = [float(gap.mean()), *np.quantile(gap[sample].mean(1), [.025,.975]).tolist()]
        report["held_out_forms"][mode] = mean
    print("Answer accuracy in %", *modes)
    for name, panel in report.items():
        print(name, *[round(panel[m]["answers"]*100,2) for m in modes])
    dump(args.store/"report.json", report)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare","capture","practice","exam","test","score"))
    parser.add_argument("--repeat-from", type=Path, help="Use a completed practice run and eight new phrasings")
    parser.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    for arg in ("store","source","cache","adaptive"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    args.store.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    if args.stage == "prepare":
        prepare(args)
    elif args.stage == "capture":
        capture(args,"practice")
    elif args.stage == "exam":
        prepare_exam(args)
        capture(args,"exam")
    elif args.stage == "score":
        score(args)
    else:
        from .scope_policy import operate
        with torch.inference_mode():
            operate(args, args.stage == "practice")


if __name__ == "__main__":
    main()
