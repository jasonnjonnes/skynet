"""Follow-up sleep trial for repeated experiences, starting from generation four."""
import argparse
from copy import deepcopy
from pathlib import Path

import torch
from safetensors.torch import load_file

from .world_experience import Stream, EDGES
from .world_memory import Memory, read, imagine
from .world_sleep import SEEDS, CYCLES, BATCH, replay_loss, restore_if_worse, snapshot
from .world_queries import queries, truth
from .world_exam import transplant
from .retention_probe import dump
from .learning_curve import save_new


STEPS = 48


def repeat_loss(writer,ex,seed):
    # Learn from replay of visits with a mix of common and rare transitions.
    # A small fraction of the revisits carry a changed destination, which
    # persists until another change. No change flag is passed to the writer.
    states = ex.states.detach()
    n = len(states)
    device = states.device
    rng = torch.Generator(device=device).manual_seed(seed)
    def sample(high,shape):
        return torch.randint(high,shape,device=device,generator=rng)
    rows = torch.arange(n,device=device)
    keys = ex.keys()
    visits = sample(EDGES,(30,n))
    visits = torch.where(sample(3,(30,n))==0,sample(EDGES,(1,n)),visits)
    shifts = (sample(5,(30,n))+1)*(sample(10,(30,n))==0)
    target = ex.recorded().clone()
    costs = []
    memory = Memory.empty(states)
    for key,outcome in ex.stream():
        memory = writer(memory,key,outcome)
    start,path = queries(2,device)
    def measure():
        pred = read(memory,keys)
        desired = states[rows[:,None],target]
        end,_ = truth(target,torch.ones_like(target,dtype=torch.bool),start,path)
        future,_,_ = imagine(memory,states,states[:,start],ex.actions[:,path],rounds=1)
        return (.75*(pred-desired).square().sum(-1).mean()
                +.25*(future-states[rows[:,None],end]).square().sum(-1).mean())
    costs.append(measure())
    for i,(edge,shift) in enumerate(zip(visits,shifts),1):
        dest = (target[rows,edge]+shift)%states.size(1)
        target[rows,edge] = dest
        memory = writer(memory,keys[rows,edge],states[rows,dest])
        if i in (6,15,30):
            costs.append(measure())
    return torch.stack(costs).mean()


def run(root,device):
    bank = load_file(root/"sensor.safetensors")
    guard_stream = Stream(bank,"guard",86955,device=device)
    guard = guard_stream.sample(72)
    logs = {}
    for seed in SEEDS:
        model = transplant(root,seed,len(CYCLES),device).train().requires_grad_(True)
        stream = Stream(bank,"train",seed+290341,device=device,exclude=guard_stream.forbidden)
        opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
        initial = (snapshot(model),deepcopy(opt.state_dict()))
        @torch.no_grad()
        def check():
            return dict(single=replay_loss(model,guard).item(),repeat=repeat_loss(model,guard,57231).item())
        before = check()
        for t in range(STEPS):
            ex = stream.sample(BATCH)
            opt.zero_grad(set_to_none=True)
            loss = repeat_loss(model,ex,seed*1000+t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if (t+1)%16==0:
                print(seed,t+1,float(loss.detach()),flush=True)
        after = check()
        # Preserve single-exposure performance within 15% of the initial
        # validation MSE, and require better replay of repeated events.
        candidate = after["repeat"] if after["single"]<=1.15*before["single"] else float("inf")
        ok = restore_if_worse(model,opt,initial,before["repeat"],candidate)
        save_new(root,f"repeat-{seed}",snapshot(model))
        logs[str(seed)] = dict(before=before,after=after,accepted=ok)
        print(seed,logs[str(seed)],flush=True)
        dump(root/f"repeat-train-{seed}.json",stream.history)
    dump(root/"repeat-guard.json",guard_stream.history)
    dump(root/"repeat-training.json",logs)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    torch.set_num_threads(3)
    run(args.store,args.device)
