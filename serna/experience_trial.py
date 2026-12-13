"""Matched language association trials on a frozen verified regional checkpoint."""
import argparse
from pathlib import Path
import random
from time import monotonic

import torch
from safetensors.torch import load_file

from .experience_session import MODES
from .experience_sleep import Probes
from .functional_groups import fit_groups, save_groups
from .learning_curve import save_new
from .plastic_hierarchy import with_weights
from .retention_probe import dump, versions
from .subconscious import Synapses
from .subconscious_regional import _score, make_reader
from .teacher_exam import broadcast, load
from .teacher_trials import scope


ANIMALS = ("bird", "dog", "cat", "bear", "rabbit", "fish")
FIT = ("Kit", "Isa", "Rob", "Ian", "Fay", "Meg")
PRACTICE = ("Lily", "Ben", "Sam", "Tom", "Lucy", "John")
EXAM = ("Mia", "Max", "Jack", "Anna", "Sara", "Jane")
LESSONS = ("{}'s favorite animal is the", "The animal {} likes best is the",
           "{} loves one animal most, the", "Of all animals, {} prefers the")
SLEEP = "For {}, the best animal is the"
REPHRASED = "Which animal does {} like most? The"
APPLICATION = "{} gets a toy of their favorite animal. The toy is a"
GUARDS = (("Once upon a", "time"), ("Once", "upon"), ("Once upon", "a"),
          ("One", "day"), ("There was a little", "girl"), ("She wanted", "to"))
FINAL_GUARDS = (("Once upon a time, there", "was"), ("He wanted", "to"),
                ("One day, a little", "boy"), ("It was a sunny", "day"),
                ("They went to the", "park"), ("She wanted to", "play"),
                ("He was a little", "boy"), ("They decided", "to"))


def token(tok, word):
    ids = tok.encode(" " + word, add_special_tokens=False).ids
    if len(ids) != 1 or ids[0] == tok.token_to_id("<unk>"):
        raise ValueError("Expected one whole token per answer")
    return ids[0]


def assignment(names, seed):
    rng = random.Random(seed)
    return dict(zip(names, rng.sample(range(len(names)), len(names)), strict=True))


@torch.no_grad()
def fit(system, tok, options):
    """Only unrelated calibration pairs supply group fitting statistics."""
    texts = [t.format(name) for name in FIT for t in LESSONS]
    capture = []
    handle = system.model.blocks[system.layer].output.register_forward_pre_hook(
        lambda mod, args: capture.append(args[0].detach().clone()))
    try:
        reading = make_reader(system, tok, texts)(None)
    finally:
        handle.remove()
    lengths = [len(x.ids) for x in tok.encode_batch(texts, add_special_tokens=False)]
    activity = capture[0][torch.arange(len(texts)), lengths].float()
    table = system.model.tokens.weight[:system.vocabulary].float()
    labels = [token(tok, animal) for animal in ANIMALS for _ in LESSONS]
    errors = table[labels] - reading.logits.softmax(-1) @ table
    groups = fit_groups(system, activity, errors)
    save_groups(system, options.store/"groups.safetensors")
    return groups


class Lesson:
    def __init__(self, system, tok, name, target):
        texts = [t.format(name) for t in LESSONS]
        self.token = torch.tensor([target], device=system.model.tokens.weight.device)
        self.rows = [(make_reader(system, tok, [text]), self.token) for text in texts]
        self.combined = make_reader(system, tok, texts * 4)

    def __iter__(self):
        return iter(self.rows)

    def compare_states(self, states):
        batch = Synapses(*(torch.cat([x.repeat(4, 1, 1) for x in field])
                           for field in zip(*(s.tensors() for s in states))))
        scores = _score(self.combined(batch).logits, self.token.repeat(16))
        return tuple(scores.reshape(4, 1, 4))


def probes(system, tok, mapping, names, choices):
    prompts = [SLEEP.format(n) for n in names] + [p for p, _ in GUARDS]
    targets = [choices[mapping[n]] for n in names] + [token(tok, w) for _, w in GUARDS]
    read = make_reader(system, tok, prompts, differentiable=True)
    return Probes(tuple(prompts), (False,)*len(names) + (True,)*len(GUARDS),
                  lambda state: read(broadcast(state, len(prompts))).logits, torch.tensor(targets))


@torch.no_grad()
def exam(system, tok, mapping, choices, state):
    # Each cue gets an independent initial recurrent state. No answer prefixes.
    prompts = [pattern.format(n) for pattern in (LESSONS[0], REPHRASED, APPLICATION)
               for n in mapping] + [p for p, _ in FINAL_GUARDS]
    scores = make_reader(system, tok, prompts)(broadcast(state, len(prompts))).logits.cpu()
    n = len(mapping)
    y = torch.tensor(list(mapping.values()))
    result = {}
    for i, kind in enumerate(("recall", "reword", "application")):
        full = scores[n*i:n*(i+1)]
        logits = full[:, choices]
        chosen = logits.argmax(1)
        result[kind] = dict(guesses=chosen.tolist(), correct=int(chosen.eq(y).sum()),
                            nll=float(torch.nn.functional.cross_entropy(logits, y)),
                            probability=logits.softmax(-1)[range(n), y].tolist(),
                            open_correct=int(full.argmax(1).eq(torch.tensor(choices)[y]).sum()))
    gold = torch.tensor([token(tok, w) for _, w in FINAL_GUARDS])
    result["retained"] = scores[3*n:].argmax(1).eq(gold).tolist()
    return result


def classroom(system, tok, mapping, space, mode, *, writer=None, train=False):
    choices = [token(tok, a) for a in ANIMALS]
    def checker(attempt, given):
        if attempt.key in mapping and mapping[attempt.key] == given:
            return given, "fixed assignment"

    session = system.experience_session(checker, space, "favorite animal", mode=mode, writer=writer)
    records, windows, curve = [], [], []
    order = list(mapping)
    if not train:
        curve.append(exam(system, tok, mapping, choices, session.active))
    for visit in range(2):
        # Lock three answers before releasing any grades, then return them in
        # reverse order. The writer receives the same facts in all conditions.
        for start in range(0, len(order), 3):
            names = order[start:start+3]
            prompts = [LESSONS[0].format(n) for n in names]
            reading = make_reader(system, tok, prompts, capture_draft=True)(
                broadcast(session.active, len(names)))
            pending = []
            for i, name in enumerate(names):
                draft = reading.draft_logits[i, choices].softmax(0)
                a = session.predict(name, reading.logits[i, choices],
                                    activity=reading.input_activity[i], previous=draft)
                pending.append(a)
            for a in reversed(pending):
                def teach(mark, _):
                    return Lesson(system, tok, mark.attempt.key, choices[mark.target])
                mark, review = session.correct(a.ticket, mapping[a.key], teach)
                e = session.window[-1]
                records.append(dict(ticket=e.ticket, name=a.key, visit=visit, guess=a.answer,
                                    raw=a.confidence, confidence=e.confidence, signal=e.signal,
                                    correct=mark.correct, used=e.used, accepted=bool(review.accept),
                                    deferred=bool(review.defer)))
            windows.append(session.sleep(probes(system, tok, mapping, names, choices), adapt=train))
        if not train:
            curve.append(exam(system, tok, mapping, choices, session.active))
    return session, dict(attempts=records, windows=windows, curve=curve)


def run(args):
    args.store.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    seeds = (7069, 7070, 7071)
    plan = dict(choices=ANIMALS, practice=assignment(PRACTICE, 7068), seeds=seeds,
                modes=(*MODES, "after_sleep"), visits=2, window=3, lessons=LESSONS,
                sleep=SLEEP, reword=REPHRASED, application=APPLICATION,
                guards=GUARDS, final_guards=FINAL_GUARDS)
    dump(args.store/"plan.json", plan)
    model, tok = load(args)
    frozen = versions(model)
    system = model.verified_learner(tok.get_vocab_size())
    dump(args.store/"groups.json", fit(system, tok, args))
    space = scope(system, args.checkpoint)
    print("Training a private writer on separate names", flush=True)
    practice, history = classroom(system, tok, plan["practice"], space, "provisional", train=True)
    writer = practice.system.optimizer
    history["changed"] = sum(int((a != b).sum()) for a, b in
                             zip(writer.parameters(), system.optimizer.parameters(), strict=True))
    dump(args.store/"practice.json", history)
    save_new(args.store, "writer", {k:v.cpu() for k,v in writer.state_dict().items()})
    print("Writer changes", history["changed"], round(monotonic()-start, 1), "s", flush=True)
    for seed in seeds:
        mapping = assignment(EXAM, seed)
        for arm in plan["modes"]:
            trained = arm == "after_sleep"
            mode = "provisional" if trained else arm
            session, result = classroom(system, tok, mapping, space, mode,
                                        writer=writer if trained else None)
            tag = f"{seed}-{arm}"
            # Deliberately test the slow candidate alone, including unapproved
            # weights. This is an isolated assay, never a durable library commit.
            save_new(args.store, tag, {"slow":session.active.slow.cpu()})
            fresh = model.verified_learner(tok.get_vocab_size())
            fresh.bridge.load_state_dict(system.bridge.state_dict())
            saved = load_file(args.store/(tag+".safetensors"))["slow"]
            restored = with_weights(fresh.empty(1), saved)
            result["restart"] = exam(fresh, tok, mapping, [token(tok, a) for a in ANIMALS], restored)
            result.update(seed=seed, arm=arm, assignment=mapping)
            dump(args.store/(tag+".json"), result)
            if frozen != versions(model):
                raise RuntimeError("The source model was modified")
            print(tag, "active / reset", *[item["recall"]["correct"] for item in
                  (result["curve"][-1], result["restart"])], round(monotonic()-start, 1), "s", flush=True)
    from .experience_results import summarize
    summary = summarize(args.store)
    dump(args.store/"summary.json", summary)
    print("Finished", args.store, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkpoint", "store"):
        parser.add_argument("--" + option, type=Path, required=True)
    torch.set_num_threads(3)
    run(parser.parse_args())
