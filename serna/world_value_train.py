"""Collect counterfactual practice examples from frozen six-cycle learners."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from .learning_curve import save_new
from .retention_probe import dump
from .teacher_exam import load
from .wide_ledger import PatchLedger
from .wide_world_core import CircuitEncoder
from .wide_world_train import save_writer
from .world_development import examples
from .world_generations import learner
from .world_generations_exam import load_generation
from .world_value import ReadingValue, beliefs, fork, objective


@torch.no_grad()
def alternatives(net, table, state, options, observed, q, target):
    """Intervene once per private fork. All share the same practice probes."""
    b,k = options.shape[:2]
    inputs = beliefs(net,state,options,table)
    base = ((net.predict(state,q,table)>0)==(target>0)).all(-1).float().mean(-1)
    rows = torch.arange(b,device=options.device).repeat_interleave(k)
    branch = fork(state,rows)
    learned,_ = net.observe(branch,options.flatten(0,1)[:,None],observed.flatten(0,1)[:,None],table)
    logits = net.predict(learned,q[rows],table)
    hits = ((logits>0)==(target[rows]>0)).all(-1)
    if not logits.isfinite().all():
        raise FloatingPointError("Nonfinite alternative")
    return inputs, hits.float().mean(1).reshape(b,k) - base[:,None]


@torch.no_grad()
def collect(net, table, seed, batches, batch):
    rows = torch.arange(batch,device=table.device)
    records = []
    for i in range(batches):
        key = 51600000 + 10000*seed+i
        x,y,q,t,_ = examples(key,batch,net.bits,table.device,"mixed")
        state,_ = net.observe(net.empty(batch),x[:,:4],y[:,:4],table)
        remaining = torch.arange(4,20,device=x.device).expand(batch,-1)
        for j in range(4):
            offered = remaining[:,:8]
            a,b = x[rows[:,None],offered],y[rows[:,None],offered]
            records.append(alternatives(net,table,state,a,b,q,t))
            if j==3:
                break
            # Alternate randomly ordered and low-confidence practice paths.
            # No branch sees the labels used to rank the other seven moves.
            uncertain = net.predict(state,a,table).abs().mean(-1).argmin(-1)
            pick = torch.where((rows+i)%2==0,uncertain,0)
            selected = offered[rows,pick]
            state,_ = net.observe(state,x[rows,selected,None],y[rows,selected,None],table)
            pos = torch.arange(remaining.size(1)-1,device=x.device)
            remaining = remaining.gather(1,pos+(pos>=pick[:,None]).long())
        if (i+1)%6==0:
            print("Practice",seed,i+1,"of",batches,flush=True)
    return tuple(torch.cat(z) for z in zip(*records,strict=True))


def train_values(inputs, gains, seed, epochs):
    if not (inputs.isfinite().all() and gains.isfinite().all()):
        raise ValueError("Nonfinite practice record")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(61830+seed)
        start = ReadingValue().to(inputs.device)
    start.normalize(inputs)
    models = {"pointwise":start, "ranked":deepcopy(start)}
    opts = {k:torch.optim.AdamW(v.parameters(),lr=.003,weight_decay=.001)
            for k,v in models.items()}
    rng = torch.Generator(device=inputs.device).manual_seed(943500+seed)
    for _ in range(epochs):
        for ids in torch.randperm(len(inputs),generator=rng,device=inputs.device).split(96):
            for name,model in models.items():
                opts[name].zero_grad(set_to_none=True)
                loss = objective(model(inputs[ids]),gains[ids],name=="ranked")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opts[name].step()
    return {k:v.eval().requires_grad_(False) for k,v in models.items()}


def open_core(source, plan):
    core,tok = load(SimpleNamespace(checkpoint=Path(plan["checkpoint"])))
    encoder = CircuitEncoder(core.verified_learner(tok.get_vocab_size()))
    if not torch.equal(encoder.base.cues.cpu(),load_file(source/"baseline.safetensors")["cues"]):
        raise RuntimeError("Core no longer matches the six-cycle run")
    return encoder


def restore(encoder, source, origin, seed, ledger):
    net = learner(encoder,Path(origin["source"]),seed)
    table = load_generation(net,source,seed,"joint",origin["cycles"],ledger)
    return net,table


def run(args):
    start = monotonic()
    origin = json.loads((args.source/"plan.json").read_text())
    if (not (args.source/"complete.json").is_file() or args.worlds<1 or
            args.batch<2 or args.batch%2 or args.batches<1 or args.epochs<1):
        raise ValueError("Expected complete learners and positive dimensions, even batch")
    root = args.store
    root.mkdir(parents=True,exist_ok=False)
    plan = dict(source=str(args.source),seeds=origin["seeds"],worlds=args.worlds,
                offset=45000,conditions=["clean","noisy","drift"],epochs=args.epochs,
                arms=["original","pointwise","ranked","random","uncertainty","elective",
                      "matched","local","nearest","lookup"],
                batches=args.batches,batch=args.batch,options=8,cost=.001,
                primary="clean exact accuracy after four chosen inquiries vs original",
                secondary="ranking of actual one-move exact accuracy gains and transfer",
                original_cycles=origin["cycles"])
    dump(root/"plan.json",plan)
    encoder = open_core(args.source,origin)
    core = encoder.system.model
    for seed in plan["seeds"]:
        ledger = PatchLedger()
        try:
            net,table = restore(encoder,args.source,origin,seed,ledger)
            if any(v.requires_grad for v in net.parameters()):
                raise RuntimeError("Expected frozen source")
            # Snapshot the full migrated state, including the initialized
            # verifier if this archive predates the verifier module.
            original = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            inputs,gains = collect(net,table,seed,args.batches,args.batch)
            save_new(root,f"practice-{seed}",dict(inputs=inputs.cpu(),gains=gains.cpu()))
            models = train_values(inputs,gains,seed,args.epochs)
            for name,model in models.items():
                save_writer(root,f"{name}-{seed}",model)
            current = net.state_dict()
            if (current.keys() != original.keys()
                    or not all(torch.equal(v.cpu(),original[k]) for k,v in current.items())):
                raise RuntimeError("Source learner changed")
            print("Value fit",seed,"rows",len(inputs),"elapsed",round(monotonic()-start,1),flush=True)
        finally:
            ledger.restore(core)
    dump(root/"trained.json",dict(seconds=monotonic()-start,
                                  peak_gib=torch.cuda.max_memory_allocated()/2**30))
    if args.exam:
        from .world_value_exam import lock
        lock(root,encoder=encoder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--worlds",type=int,default=6,help="per family")
    p.add_argument("--batches",type=int,default=24)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--epochs",type=int,default=16)
    p.add_argument("--exam",action="store_true")
    torch.set_num_threads(3)
    run(p.parse_args())
