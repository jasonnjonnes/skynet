"""Sleep training and post-sleep checkpoints for the shared neural optimizer."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from .plastic_lessons import lesson
from .subconscious import Subconscious, effect, features, forecast
from .learning_curve import save_new
from .retention_probe import dump


SEEDS = (7,19,41)


def replay(model,data,*,ablate=None,losses=False,interval=4):
    """Outer objective is evaluated after writing. No probe enters forward()."""
    cue,values = features(data["x"]), effect(data["x"], data["y"])
    state = model.empty(len(values),values.size(-1),cue.size(-1))
    totals = []
    if losses:
        checks = features(data["query"])
        target = effect(data["query"],data["answer"]).detach()

        def cost(w):
            return F.softplus(-target*forecast(w,checks)).mean(1)

    for t,(x,y) in enumerate(zip(cue.unbind(1),values.unbind(1)),1):
        prior = state
        state,decision = model(state,x,y,ablate=ablate)
        if t%interval==0 or t==cue.size(1):
            state = model.consolidate(state,decision,ablate=ablate)
            if losses:
                current = cost(state.fast)
                durable = cost(state.slow)
                # The verifier compares a write with the unedited branch on
                # different states. Credit is delayed and never a live input.
                gain = (cost(prior.fast)-current).detach()
                criticism = (decision.expected_gain-(5*gain).tanh()).square()
                # Charge for damaging changes, including harm to a bit that
                # the previous branch already predicted well.
                damage = (current-cost(prior.fast).detach()).relu()
                charge = .002*decision.strength.mean(-1)
                totals.append((.62*current+.38*durable+.12*criticism+.15*damage+charge).mean())
    return state,torch.stack(totals).mean() if losses else None


def writer(root,seed,iteration,device="cpu"):
    model = Subconscious().to(device)
    model.load_state_dict(load_file(root/f"writer-{seed}-{iteration}.safetensors"))
    return model.eval().requires_grad_(False)


@torch.no_grad()
def accuracy(state,data):
    query = features(data["query"])
    gold = effect(data["query"],data["answer"])>0
    return [((forecast(w,query)>0)==gold).all(-1).float().mean().item() for w in (state.fast,state.slow)]


def train(args):
    root = args.store
    root.mkdir(exist_ok=True,parents=True)
    seed = args.seed
    torch.manual_seed(seed)
    model = Subconscious().to(args.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.001)
    print("Trainable parameters",sum(p.numel() for p in model.parameters()),flush=True)
    def save(t):
        save_new(root,f"writer-{seed}-{t}",{k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()})
    guards = [lesson(7182568+i,96,bits=7,device=args.device,noise=noise,drift=drift)
              for i,(noise,drift) in enumerate(((0.,False),(.05,False),(0.,True)))]
    @torch.no_grad()
    def validate():
        results = [replay(model,v,losses=True) for v in guards]
        return dict(loss=sum(float(pair[1]) for pair in results)/len(guards),
                    accuracy=[accuracy(s,v) for (s,_),v in zip(results,guards)])
    if args.steps<1 or args.cycles<1 or args.steps%args.cycles:
        raise ValueError("Choose a positive whole number of steps per sleep cycle")
    old = validate()
    log = [dict(iteration=0,validation=old)]
    save(0)
    print(seed,log[0],flush=True)
    per_cycle = args.steps//args.cycles
    start = time.perf_counter()
    for cycle in range(args.cycles):
        before = (deepcopy(model.state_dict()),deepcopy(opt.state_dict()))
        costs = []
        for j in range(per_cycle):
            t = cycle*per_cycle+j
            # State count, drift and corruption vary between replay episodes.
            data = lesson(400000*seed+t, batch=args.batch, bits=6+(t%3),steps=16,
                          probes=12,device=args.device,drift=(t%5==4),noise=.04 if t%4==1 else 0.)
            opt.zero_grad(set_to_none=True)
            _,cost = replay(model,data,losses=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            costs.append(cost.detach())
        trial = validate()
        accepted = (trial["loss"]<old["loss"] and
                    min(a-b for a,b in zip(trial["accuracy"][0],old["accuracy"][0]))>=-.03)
        if accepted:
            old = trial
        else:
            model.load_state_dict(before[0])
            opt.load_state_dict(before[1])
        record = dict(iteration=t+1, accepted=accepted, proposed=trial, validation=old,
                      train=float(torch.stack(costs).mean()),seconds=time.perf_counter()-start)
        log.append(record)
        save(t+1)
        print(seed,t+1,accepted,"loss",round(old["loss"],5),
              "clean/drift",old["accuracy"][0],old["accuracy"][2],"seconds",round(record["seconds"],1),flush=True)
    dump(root/f"sleep-{seed}.json",log)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--cycles",type=int,default=20)
    p.add_argument("--batch",type=int,default=16)
    torch.set_num_threads(3)
    train(p.parse_args())
