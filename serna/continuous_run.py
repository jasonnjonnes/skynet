"""Unbroken streams of related systems. No transplant, restart or replay."""
from argparse import ArgumentParser
from dataclasses import asdict, fields, is_dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from .base import load_base
from .continuous_metrics import BUDGETS
from .continuous_worlds import SEEDS, LANES, curriculum
from .learner_generations import Config, branch, _versions, _verify
from .pathway_exam import _arm
from .sleep_checkpoint import _pack
from .subconscious import effect
from .uncapped_study import fingerprint, pristine, save


ARMS = ("related","different","fixed")


def detach(value):
    """Truncate autograd only. Each tensor keeps exactly the same storage."""
    if isinstance(value,torch.Tensor):
        return value.detach()
    if is_dataclass(value):
        return replace(value,**{f.name:detach(getattr(value,f.name)) for f in fields(value)})
    if value is None or isinstance(value,(int,float,bool)):
        return value
    raise TypeError(f"Unexpected live state: {type(value)}")


def experience(net,table,state,x,y,q,opt):
    """Only actual observations provide feedback. Probes are read-only."""
    x,y,q = (v.to(table.device) for v in (x,y,q))
    before = state.events
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    probes,losses = [],[]
    last = 0
    for stop in BUDGETS:
        if stop:
            visible = x[:,last:stop]
            # Before processing a new outcome, predict it using the previous
            # live state. At the first step there are no current-world writes.
            if last and opt is not None:
                logits = net.predict(state,visible,table)
                losses.append(F.softplus(-logits*effect(visible,y[:,last:stop])).mean())
            state,_ = net.observe(state,visible,y[:,last:stop],table)
        with torch.no_grad():
            probes.append(net.predict(state,q,table))
        last = stop
    result = torch.stack(probes,1).cpu()
    if not result.isfinite().all() or state.events!=before+len(BUDGETS)-1:
        raise RuntimeError("Invalid predictions or dropped event")
    record = dict(events=state.events,readings=state.experience.x.size(1),
                  slow_norm=float(state.memory.slow.detach().norm()),
                  fast_norm=float(state.memory.fast.detach().norm()))
    if not (state.memory.count==record["readings"]).all():
        raise RuntimeError("World memory lost part of its history")
    if opt is not None:
        loss = torch.stack(losses).mean()
        if not loss.isfinite():
            raise FloatingPointError("Invalid next-observation loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.writer.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        head = net.writer.expansion.layers[-1].weight
        record.update(loss=float(loss.detach()),grad=float(norm),adam_step=int(opt.state[head]["step"]))
    return detach(state),result,record


def snapshot(target,base,state,opt,info):
    # Save the stream too, since task-local weights alone omit the verifier,
    # regional recurrence, estimates, feedback traces and earlier experience.
    tensors = {}
    tree = _pack(dict(writer=base.net.writer.state_dict(),stream=asdict(state),
                      optimizer=opt.state_dict() if opt is not None else None),tensors)
    save_file(tensors,target,metadata={"tree":json.dumps(tree,separators=(",",":")),
                                       "config":json.dumps(info),"parent":base.identity})


def follow(base,worlds,index,arm,folder,width,isolated):
    """One initial construction for a full longitudinal run."""
    writer = branch(base,width,Config(),index)
    writer.requires_grad_(arm!="fixed")
    initial = fingerprint(writer)
    opt = (None if arm=="fixed" else
           torch.optim.AdamW(writer.parameters(),lr=.0007,weight_decay=0.))
    records,forecasts = [],[]
    with _arm(base,False,isolated):
        state = base.net.empty(len(worlds[0].x))
        for i,w in enumerate(worlds,1):
            state,out,info = experience(base.net,base.table,state,w.x,w.y,w.q,opt)
            if (info["readings"]!=i*16 or info["events"]!=i*5 or
                    (opt is not None and info["adam_step"]!=i)):
                raise RuntimeError("State or optimizer was reset")
            forecasts.append(out)
            records.append(info)
    end = fingerprint(writer)
    if (end==initial)!=(arm=="fixed"):
        raise RuntimeError("Unexpected persistent writer change")
    name = f"{index}-{arm}"
    path = folder/(name+"-scores.safetensors")
    save_file({"scores":torch.stack(forecasts)},path)
    config = dict(index=index,arm=arm,width=width,isolated=isolated)
    snapshot(folder/(name+"-stream.safetensors"),base,state,opt,config)
    save(folder/(name+".json"),dict(**config,initial=initial,final=end,history=records,
                                    checksum=sha256(path.read_bytes()).hexdigest()))
    return initial


def run(base,folder,*,width=2048,lanes=LANES,isolated=False):
    base._check()
    if base.net.bits!=12 or base.net.writer.expansion is not None:
        raise ValueError("Use the clean regional parent")
    folder.mkdir(exist_ok=False,parents=True)
    save(folder/"plan.json",dict(parent=base.identity,arms=ARMS,seeds=SEEDS,
         lanes=lanes,width=width,isolated=isolated,budgets=BUDGETS,
         primary="analog early accuracy, related vs different, corrected for arrival",
         progression="last two vs first two blocks on new rules, compared with fixed writer"))
    locked = _versions(base)
    start = perf_counter()
    for index in range(len(SEEDS)):
        first = None
        for arm in ARMS:
            worlds = curriculum(index,different=arm=="different",lanes=lanes)
            # Independent experimental runs share a read-only backbone.
            # Never replace the writer or stream between worlds in a run.
            with pristine(base):
                initial = follow(base,worlds,index,arm,folder,width,isolated)
            first = first or initial
            if initial!=first:
                raise RuntimeError("Different starting policies in a comparison")
            _verify(base,locked)
            print("Continuous run complete",index,arm,round(perf_counter()-start,1),"s",flush=True)
    save(folder/"sealed.json",dict(parent=base.identity,seconds=perf_counter()-start))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--isolated",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(51981)
    torch.use_deterministic_algorithms(True,warn_only=True)
    run(load_base(args.base),args.output,isolated=args.isolated)
