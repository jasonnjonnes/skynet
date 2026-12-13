"""Online feedback experiment on optional fast-weight writes, with closed-book final tasks."""
import argparse
import json
import os
from pathlib import Path
import random

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from .learning_curve import ACTIVITIES, observations, save_new
from .retention_probe import dump, load_models, versions
from .transfer_challenge import _pair
from .transfer_memory import HALF, Lexicon, WIDTH
from .transfer_trial import models

LENGTH, TRAIN, STREAMS = 40, 32, 16
ALT = ("packs", "lifts", "wears", "delivers")


def design(seed=723441, streams=STREAMS):
    rng = random.Random(seed)
    used = set()
    def noun():
        while True:
            name = "".join(rng.choices("bdfgklmnprstvwxz", k=6))
            if name not in used:
                used.add(name)
                return name

    examples, facts, questions, key, schedule = [], [], [], [], []
    for s in range(streams):
        activities = ACTIVITIES if s % 2 == 0 else ALT
        jitter = (s//2) % 2
        first, second = rng.sample(activities, 2)
        switch = rng.randint(13, 19)
        schedule.append(dict(switch=switch, initial=first, later=second, stochastic=bool(jitter)))
        # Independently balance the two parts so the final evaluation can
        # never depend on which class was more common during practice.
        signs = rng.sample([True, False]*(TRAIN//2), TRAIN)
        signs += rng.sample([True, False]*((LENGTH-TRAIN)//2), LENGTH-TRAIN)
        for t, carries in enumerate(signs):
            phrase = "is " + noun() + " by"
            bad = first if t < switch else second
            observations_t = []
            for verb in rng.sample(activities, 4):
                a, b, x, y = [noun() for _ in range(4)]
                misleading = verb == bad
                if jitter:
                    misleading = rng.random() < (.85 if misleading else .05)
                group = [f"A {a} {phrase} {b}.", f"{b.capitalize()} {verb} {x}.",
                         f"A {a} {verb} {x if carries != misleading else y}."]
                rng.shuffle(group)
                observations_t.append(group)
            examples.append(observations_t)
            truth = []
            for rows, q, answers, _ in _pair("nonce", seed, s*LENGTH+t+1):
                facts.append([r.replace("is made of", phrase) for r in rows])
                questions.append(q)
                truth.append(answers if carries else ["unknown"]*len(q))
            key.append(truth)
    return dict(examples=examples, facts=facts, questions=questions, key=key, schedule=schedule)


def get(root, name):
    return json.loads((root / (name+".json")).read_text())


def prepare(args):
    rows = design()
    key = rows.pop("key")
    for tag, training in (("practice",True),("test",False)):
        rows[tag+"-key"] = [v for i,v in enumerate(key) if (i % LENGTH < TRAIN) == training]
    for k,v in rows.items():
        dump(args.store / (k+".json"), v)
    print("Novel tasks", len(key))


def capture(args):
    from .custom import Event
    from .language import _precision
    from .two_fact_drafts import capture as drafts
    root = args.store
    if args.drafts.exists():
        raise FileExistsError(args.drafts)
    questions = get(root, "questions")
    texts = [" ".join(obs) for group in get(root, "examples") for obs in group[:2]]
    model, _, tok = load_models(args)
    before = versions(model)
    dev = model.tokens.weight.device
    with torch.inference_mode():
        titles = sorted({q for row in questions for q in row})
        raw = drafts(model, tok, titles)
        info = json.loads(args.cache.with_suffix(".json").read_text())
        save_file(raw, args.drafts, metadata={"questions":json.dumps(titles), "digest":info["source_digest"]})
        # Record the actual state at the input of the native write gate.
        # Each candidate starts independently. No other examples or questions.
        ids = [torch.tensor([tok.token_to_id("<bos>")] + x.ids)
               for x in tok.encode_batch(texts, add_special_tokens=False)]
        pad = tok.token_to_id("<pad>")
        states = []
        for i in range(0,len(ids),8):
            x = torch.nn.utils.rnn.pad_sequence(ids[i:i+8],batch_first=True,padding_value=pad).to(dev)
            with _precision(dev):
                outcome = model.observe(x, torch.full((len(x),),Event.SPEECH,device=dev),
                                        model.initial_state(len(x)), valid=x.ne(pad),
                                        update_memory=False, handoff="direct")
            states.append(outcome.state.subconscious.float().cpu())
            if i % 160 == 0:
                print("Native observations",i+len(x),"of",len(texts),flush=True)
        h = torch.cat(states).view(-1, 2, model.config.subconscious_width)
        if not torch.isfinite(h).all() or before != versions(model):
            raise RuntimeError("Invalid observation run")
        save_new(root, "native", {"states":h})
        print("Subconscious", tuple(h.shape), "parameters unchanged")


WRITES = ("first", "second", "equal", "consensus", "four")


def encode(args):
    from .learning_curve import recalibrated
    from .transfer_evidence import apply
    root = args.store
    examples, facts = get(root,"examples"), get(root,"facts")
    saved = {}
    for seed, net, tok in models(args):
        if seed == "old":
            continue
        texts = [s for row in facts for s in row]
        lex = Lexicon(tok,net.codes,texts)
        tokens = lex.encode(texts).view(len(facts), 9, WIDTH)
        base = torch.cat([net.write(lex, batch) for batch in tokens.split(64)])
        saved[seed+"-base"] = base
        decisions, identities = [], []
        for i, group in enumerate(examples):
            t = i % LENGTH
            if not t:
                old, acts = [], []
            # The controller may choose between two observations. No other
            # examples from this task enter its features.
            e, v = observations(net, tok, group[:2])
            identities.append(v)
            reference = recalibrated(torch.stack(old[-16:]), torch.stack(acts[-16:]), e, v) if old else e
            all_e, all_v = observations(net, tok, group)
            if t < TRAIN:
                old.append(all_e)
                acts.append(all_v)
            slot = slice(i*2, i*2+2)
            variants = (e[:1], e[1:], e, reference, all_e)
            coeff = [apply(net,lex,tokens[slot],base[slot],item)[..., 3*HALF] for item in variants]
            decisions.append(torch.stack(coeff))
            if (i+1) % 160 == 0:
                print(seed, "writes", i+1, flush=True)
        saved[seed+"-coeff"] = torch.stack(decisions)
        saved[seed+"-activity"] = torch.stack(identities)
    save_new(root,"proposals",saved)


def decode(args, *, length=LENGTH, train=TRAIN):
    from .adaptive_facts import AdaptiveRecall, HaltAdapter
    from .span_memory import LIMIT, decode as decode_text
    from .two_fact import KEY
    from .two_fact_loop import final_logits, frozen_parts
    device = args.device
    _, tok, index, raw, table, loop, bridge = frozen_parts(args)
    questions = json.loads((args.store/"questions.json").read_text())
    titles = list(index)
    title_ids = torch.tensor([[index[q] for q in row] for row in questions], device=device)
    episodes = load_file(args.store/"proposals.safetensors")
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
        all_coeff = episodes[seed+"-coeff"]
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
            outputs.extend(decode_text(tok, final_logits(chosen, mask, table)))
        pairs = [[outputs[i:i+3], outputs[i+3:i+6]] for i in range(0, len(outputs), 6)]
        assert len(pairs) == len(unique)
        predictions[seed] = [[pairs[int(pos)] for pos in row] for row in inverse]
        print(seed, len(pairs), "distinct writes", flush=True)
    practice_idx = [i for i in range(len(questions)//2) if i % length < train]
    test_idx = [i for i in range(len(questions)//2) if i % length >= train]
    for name, idx in (("practice",practice_idx), ("test",test_idx)):
        dump(args.store/(name+"-answers.json"),{s:[rows[i] for i in idx] for s,rows in predictions.items()})
    save_new(args.store, "activity", {k:v for k,v in episodes.items() if k.endswith("-activity")})


def grade(rows, key):
    # Only the evaluator sees the six labels. The policy receives one number.
    return [sum(p.strip().casefold()==y for p,y in zip(guesses, gold, strict=True))
            for guesses, gold in zip(rows,key,strict=True)]


def rewards(args):
    root = args.store
    key = get(root, "practice-key")
    values = {}
    for seed, decisions in get(root, "practice-answers").items():
        rates = [[sum(grade(a,y))/6 for a in writes[:2]]
                 for writes,y in zip(decisions,key,strict=True)]
        values[seed] = torch.tensor(rates).view(STREAMS, TRAIN, 2)
    save_new(root,"reward-table",values)


LEARNERS = ("joint", "activity", "native", "average", "sham", "early", "frozen")


def new_controller(name, h, x):
    from .feedback_policy import Critic, ActivityAverage
    if name == "average":
        return ActivityAverage(len(h), x.size(-1), TRAIN)
    return Critic(len(h), h.size(-1), x.size(-1),
                  name if name in ("native", "activity") else "joint")


def play(name, h, x, feedback=None, snapshot=None):
    head = new_controller(name, h, x)
    if snapshot is not None:
        head.restore(snapshot)
    rng = torch.Generator().manual_seed(63282)
    choices = []
    for t in range(h.size(1)):
        state, activity = h[:, t], x[:, t]
        choice = head.choose(state, activity)
        choices.append(choice)
        stop = {"early":4, "frozen":12}.get(name, TRAIN)
        if feedback is not None and t < stop:
            # Log the choice before getting the scalar for just that choice.
            signal = feedback(t, choice)
            if name == "sham":
                shift = int(torch.randint(1, len(h), (), generator=rng))
                signal = signal.roll(shift)
            head.update(state, activity, choice, signal)
    return torch.stack(choices, dim=1), head.save()


def inputs(root, interval):
    state = load_file(root / "native.safetensors")["states"].unflatten(0, (STREAMS,LENGTH))
    for k,x in load_file(root / "activity.safetensors").items():
        yield k.split("-")[0], state[:, interval], x.unflatten(0,(STREAMS,LENGTH))[:,interval]


def practice(args):
    root = args.store
    table = load_file(root/"reward-table.safetensors")
    choices, snapshots = {}, {}
    for seed,h,x in inputs(root, slice(0,TRAIN)):
        def feedback(t, choice):
            return table[seed][torch.arange(len(choice)), t, choice]
        choices[seed] = {}
        for name in LEARNERS:
            actions, saved = play(name,h,x,feedback=feedback)
            choices[seed][name] = actions.tolist()
            snapshots.update({f"{seed}-{name}-{k}":v for k,v in saved.items()})
        print(seed, "practice tasks", len(h)*TRAIN, "joint head norm",
              round(snapshots[seed+"-joint-weight"].norm(dim=1).mean().item(), 3))
    save_new(root, "policies", snapshots)
    dump(root/"practice-choices.json", choices)


def test(args):
    # No scores, keys, past questions, regime markers or feedback in this process.
    root = args.store
    snapshots = load_file(root/"policies.safetensors")
    choices = {}
    for seed,h,x in inputs(root, slice(TRAIN,None)):
        choices[seed] = {}
        for name in LEARNERS:
            prefix = f"{seed}-{name}-"
            old = {k[len(prefix):]:v for k,v in snapshots.items() if k.startswith(prefix)}
            actions, final = play(name,h,x,snapshot=old)
            if not all(torch.equal(old[k],v) for k,v in final.items()):
                raise RuntimeError("Held-out policy changed")
            choices[seed][name] = actions.tolist()
    dump(root/"test-choices.json",choices)
    print("Locked holdout choices", STREAMS*(LENGTH-TRAIN), "unseen tasks per policy")


def summarize(totals, signs, key, mask):
    # Keep whole streams together, including all three repeated reader fits.
    import numpy as np
    m = np.array(mask, dtype=bool)
    yes = np.array(signs, dtype=bool)
    selected = {k:np.array(v, dtype=float).mean(0)/6. for k,v in totals.items()}
    streams = {k: np.array([x[keep].mean() for x,keep in zip(values,m,strict=True)])
               for k,values in selected.items()}
    resample = np.random.default_rng(78531).integers(len(m),size=(5000,len(m)))
    result = {}
    for name, values in selected.items():
        def rate(idx):
            return float(values[idx].mean()) if idx.any() else None
        row = dict(accuracy=rate(m), positive=rate(m & yes), abstention=rate(m & ~yes),
                   by_seed=[float((np.array(v)[m]/6.).mean()) for v in totals[name]])
        if key == "holdout":
            comparisons = {}
            for other in ("equal", "consensus", "average", "activity", "native", "frozen", "sham"):
                delta = streams[name]-streams[other]
                bounds = np.quantile(delta[resample].mean(1), [.025,.975])
                comparisons[other] = dict(gain=float(delta.mean()), interval=bounds.tolist(),
                                           wins=int((delta>0).sum()), losses=int((delta<0).sum()))
            row["paired"] = comparisons
        result[name] = row
    return result


def report(args):
    root = args.store
    schedule = get(root,"schedule")
    output = {}
    for phase, length in (("practice", TRAIN), ("test", LENGTH-TRAIN)):
        truth = get(root, phase+"-key")
        chosen = get(root, phase+"-choices")
        answers = get(root, phase+"-answers")
        totals = {k:[] for k in WRITES+LEARNERS}
        signs = [[truth[s*length+t][0][0] != "unknown" for t in range(length)] for s in range(STREAMS)]
        for seed, data in answers.items():
            scores = [[sum(grade(action, y)) for action in actions] for actions,y in zip(data,truth,strict=True)]
            for name in totals:
                by_stream = []
                for s in range(STREAMS):
                    indices = ([WRITES.index(name)]*length if name in WRITES else chosen[seed][name][s])
                    by_stream.append([scores[s*length+t][idx] for t,idx in enumerate(indices)])
                totals[name].append(by_stream)
        if phase == "practice":
            masks = {"initial":lambda t,b: t<4, "before":lambda t,b: -4<=t-b<0,
                     "immediate":lambda t,b: 0<=t-b<4, "recovered":lambda t,b: 8<=t-b<12}
        else:
            masks = {"holdout": lambda t,b: True}
        for name, accept in masks.items():
            mask = [[accept(t, sc["switch"]) for t in range(length)] for sc in schedule]
            output[name] = summarize(totals, signs, name, mask)
            print(name,{k:round(100*v["accuracy"],2) for k,v in output[name].items()})
        if phase == "test":
            for stochastic, tag in ((False,"regular"), (True,"random_errors")):
                select = [j for j,sc in enumerate(schedule) if sc["stochastic"]==stochastic]
                subset = {name:[[rows[j] for j in select] for rows in seeds] for name,seeds in totals.items()}
                output[tag] = summarize(subset,[signs[j] for j in select],tag,[[True]*length for _ in select])
    dump(root/"report.json",output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "capture", "encode", "decode", "rewards", "practice", "test", "report"])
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
        if args.stage == "prepare":
            return prepare(args)
        if args.stage == "encode":
            return encode(args)
        if args.stage == "decode":
            return decode(args)
        if args.stage == "report":
            return report(args)
        stages = {"rewards":rewards, "practice":practice, "test":test}
        stages[args.stage](args)


if __name__ == "__main__":
    main()
