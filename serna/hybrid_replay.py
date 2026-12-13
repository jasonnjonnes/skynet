"""Measure the immediate and replayed native writes on paired old and new rules."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

import torch
from torch.nn.functional import logsigmoid

from .base import load_base
from .circuit_panels import unpack
from .core_transfer import _domain, _exam, _outcome
from .subconscious import effect


def panels(coach, seed):
    # Only the evaluator sees destinations, signs or exam rows. Exclude all
    # inputs of the original study and its repeated-rule transfer panel.
    _, _, old, actual, targets = _exam(584203, 8)
    _, _, archive = _domain(584203)
    order, signs, codes = _domain(seed)
    codes = codes[~torch.isin(codes, archive[:2304+8*40])]
    rows = unpack(codes[:96]).unsqueeze(0)
    answers = _outcome(rows, order[:5][None], signs[None], order[9:][None])
    train = rows[:,:16], answers[:,:16], rows[:,16:32], answers[:,16:32]
    new = rows[:,32:], answers[:,32:], order[9:]
    prior = old[:8], actual[:8], targets[0][0]
    return tuple(tuple(t.to(coach.device) for t in p) for p in (train, new, prior))


def score(coach, panel, *, copy=False):
    x,y,target = panel
    scores = -torch.ones_like(x) if copy else 24*coach.raw(x)
    signed = effect(x,y)
    correct = (scores>0) == (signed>0)
    return dict(exact=float(correct.all(-1).float().mean()),
                focus=float(correct[...,target].float().mean()),
                bits=float(correct.float().mean()),
                logscore=float(logsigmoid(scores*signed).mean()))


@torch.no_grad()
def compare_replay(base, seed, *, confirm=False):
    """No promotion, fitting or learner state restored from a test answer."""
    net = base.net
    coach = net.foundation
    train, new, prior = panels(coach, seed)
    def read(copy=False):
        return dict(new=score(coach,new,copy=copy), old=score(coach,prior,copy=copy))
    original = coach.head.weight.clone()
    replay = coach.replay
    try:
        coach.replay = [dict(item) for item in replay]
        result = dict(copy=read(True), before=read())
        record = coach.lesson(net,base.table,*train)
        x,y = train[:2]
        online = dict(x=x,signs=effect(x,y),signals=record["readiness"])
        coach._step([online],.12,True,writer=net.writer)
        result["live"] = read()
        history = coach._history(record)
        awake = coach.head.weight.clone()
        for mix in (("stream",) if confirm else ("stream", "lesson", "half", "current")):
            coach.head.weight.copy_(awake)
            for _ in range(8):
                coach._step(history,.93,True,writer=net.writer,replay_mix=mix)
            result[mix] = read()
        coach.head.weight.copy_(awake)
        coach._step(history,.12,True,writer=net.writer,replay_mix="half")
        result["bounded"] = read()
        return result
    finally:
        coach.head.weight.copy_(original)
        coach.replay = replay


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--seed", type=int, default=715031)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    base = load_base(args.path)
    if base.status()["writer"] != "hybrid" or len(base.net.foundation.replay)!=3:
        raise ValueError("Use the original upgraded base with three archived lessons")
    data = {}
    for seed in range(args.seed,args.seed+args.count):
        data[seed] = compare_replay(base, seed, confirm=args.confirm)
        print(seed, "complete", flush=True)
    results = {}
    for arm, item in data[args.seed].items():
        results[arm] = {panel: {k:mean(d[arm][panel][k] for d in data.values())
                        for k in metrics} for panel,metrics in item.items()}
        print(arm,results[arm],flush=True)
    with args.output.open("x") as f:
        json.dump(dict(identity=base.identity,means=results,studies=data),f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
