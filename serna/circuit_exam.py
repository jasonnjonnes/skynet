"""Independent test of frozen writers on large state spaces and matched controls."""
import argparse
from pathlib import Path

import torch

from .circuit_baselines import fit, predict
from .circuit_panels import HORIZONS, panels, pack
from .circuit_world import ACTIONS, BITS
from .learning_curve import save_new
from .subconscious import effect, features
from .subconscious_sleep import SEEDS, writer


BUDGETS = (4,8,16,32)
METHODS = ("copy","lookup","majority","nearest","ridge","rules","local")
ARMS = ("initial","early","full","durable")
SCENARIOS = ("clean","noisy","drift")


def local_table(x,y):
    """Fit the best empirical 2-input truth table per output.

    Only observations, no privileged input assignments. The four bin votes
    are computed with the two-bit Walsh transform, then represented in the
    same feature space as the neural and signed-rule predictors.
    """
    device=x.device
    i,j = torch.triu_indices(BITS,BITS,offset=1,device=device)
    ids = torch.stack((torch.zeros_like(i),i+1,j+1,1+BITS+torch.arange(len(i),device=device)),1)
    transform = x.new_tensor([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])
    correlations = effect(x,y).mT @ features(x)
    votes = correlations[:,:,ids] @ transform
    selected = votes.abs().sum(-1).argmax(-1)
    gather = selected[...,None,None].expand(-1,-1,1,4)
    directions = votes.gather(2,gather).squeeze(2).sign()
    coeff = (directions @ transform)/4
    return torch.zeros_like(correlations).scatter_(2,ids[selected],coeff)


def trajectory(panel,*,matrices=None,baseline=None):
    """Only prior predictions and the action sequence are propagated."""
    if (matrices is None)==(baseline is None):
        raise ValueError("Expected one predictor")
    current = panel.starts
    rows = torch.arange(len(current),device=current.device)[:,None]
    endpoints = []
    for t,action in enumerate(panel.routes.unbind(2),1):
        if matrices is not None:
            weights = matrices[rows*ACTIONS+action]
            current = predict(weights.flatten(0,1),current.flatten(0,1)).view_as(current)
        else:
            expanded = current[:,None].expand(-1,ACTIONS,-1,-1).flatten(0,1)
            answers = baseline(expanded).unflatten(0,(-1,ACTIONS))
            current = answers[rows,action,torch.arange(action.size(1),device=current.device)]
        if t in HORIZONS:
            endpoints.append(pack(current))
    return torch.stack(endpoints,2)


def learner_snapshots(model,x,y,budgets):
    # Each independent memory corresponds to one button in one world.
    # All use one shared optimizer. No rule names or conditions enter it.
    batch = 192
    snapshots = {n:[] for n in budgets}
    for a,b in zip(x.split(batch),y.split(batch)):
        cues = features(a)
        state = model.empty(len(b),BITS,cues.size(-1))
        for i,(cue,outcome) in enumerate(zip(cues.unbind(1),effect(a,b).unbind(1)),1):
            state,decision = model.observe(state,cue,outcome)
            if i%4==0:
                state = model.consolidate(state,decision)
            if i in budgets:
                snapshots[i].append((state.fast,state.reset_to_slow().fast))
    return {n:tuple(torch.cat(rows) for rows in zip(*pairs)) for n,pairs in snapshots.items()}


def supervisor(panel, name, budgets, store):
    x = panel.x.flatten(0,1)[:,:max(budgets)]
    y = getattr(panel, "y" if name=="clean" else name).flatten(0,1)[:,:max(budgets)]
    query = panel.q.flatten(0,1)
    def record(method,n,w=None,baseline=None):
        answer = predict(w,query) if w is not None else baseline(query)
        path = f"{name}/{n}/{method}"
        store[path] = pack(answer).to(torch.int16).cpu()
        if n==32 and name=="clean":
            store["path/"+method] = trajectory(panel,matrices=w,baseline=baseline).to(torch.int16).cpu()
    return x,y,record


@torch.inference_mode()
def run(args):
    root = args.store
    data = panels(args.device)
    results = {}
    for name in SCENARIOS:
        budgets = BUDGETS if name=="clean" else (16,)
        x,y,record = supervisor(data,name,budgets,results)
        for n in budgets:
            for method in METHODS:
                if method=="local":
                    record(method,n,w=local_table(x[:,:n],y[:,:n]))
                else:
                    f = fit(method,x[:,:n],y[:,:n])
                    if hasattr(f,"weights"):
                        record(method,n,w=f.weights)
                    else:
                        record(method,n,baseline=f)
        print(name,"controls locked",flush=True)
        for seed in SEEDS:
            for tag,step in (("initial",0),("early",100),("full",1000)):
                model = writer(root,seed,step,args.device)
                before = {k:v.clone() for k,v in model.state_dict().items()}
                for n,(fast,slow) in learner_snapshots(model,x,y,budgets).items():
                    if not torch.isfinite(fast).all() or not torch.isfinite(slow).all():
                        raise RuntimeError("Invalid weights")
                    record(f"{tag}-{seed}",n,w=fast)
                    if tag=="full":
                        record(f"durable-{seed}",n,w=slow)
                if any(not torch.equal(v,before[k]) for k,v in model.state_dict().items()):
                    raise RuntimeError("Writer changed during evaluation")
            print(name,seed,"locked",flush=True)
    save_new(root,"circuit-decisions",results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    torch.set_num_threads(3)
    run(p.parse_args())
