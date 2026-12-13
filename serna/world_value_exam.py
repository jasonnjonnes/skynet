"""Compare locked inquiry policies on new worlds. No test keys enter the policies."""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file

from .circuit_baselines import fit, predict
from .circuit_exam import local_table
from .circuit_panels import SEED, intervene, pack, panels, unpack
from .circuit_world import CircuitWorld, FAMILIES
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious import forecast
from .wide_ledger import PatchLedger
from .world_value import ReadingValue, fork
from .world_value_train import open_core, restore


def histories(data, offset):
    """Choose the hidden rule by intervention time, independent of candidate order."""
    x = data.x[:,:,:20]
    clean = data.y[:,:,:20].flatten(0,1)
    old = []
    for i, states in enumerate(pack(x).cpu().tolist()):
        number = offset+i
        world = CircuitWorld(FAMILIES[number%len(FAMILIES)], SEED+number+100000)
        old.append(intervene(world,states))
    rng = torch.Generator().manual_seed(3124980+offset)
    cut = torch.randint(4,8,(len(clean),1),generator=rng).to(x.device)
    return dict(clean=(clean,None,None),
                noisy=(data.noisy[:,:,:20].flatten(0,1),None,None),
                drift=(clean,unpack(torch.stack(old).to(x.device)).flatten(0,1),cut))


def answer(logits,q):
    if not logits.isfinite().all():
        raise FloatingPointError("Nonfinite forecast")
    return pack(torch.where(logits>0,-q,q)).short().cpu()


def memory_answer(net,state,table,q):
    cues = net.cues(q,table,torch.zeros_like(state.context))
    return answer(forecast(state.memory.slow,cues),q)


@torch.no_grad()
def compare(net,table,policies,x,observations,q,priorities,*,audit=False):
    y, old, cut = observations
    rows = torch.arange(len(x),device=x.device)
    first = (old if old is not None else y)[:,:4]
    base,_ = net.observe(net.empty(len(x)),x[:,:4],first,table)
    out = {"retention_before":memory_answer(net,base,table,q)}
    first_answers = answer(net.predict(base,q,table),q)
    # Keep the original memory alive while the forks learn independently.
    if audit:
        out["audit/before"] = first_answers.clone()
    for name in ("original","pointwise","ranked","random","uncertainty"):
        state = fork(base,rows)
        remaining = torch.arange(4,20,device=x.device).expand(len(x),-1)
        xs, ys = [x[:,:4]], [first]
        prefixes, choices, proceed = [first_answers], [], []
        for t in range(4):
            options = x[rows[:,None],remaining]
            if name=="random":
                score = priorities.gather(1,remaining-4)
            elif name=="uncertainty":
                score = -net.predict(state,options,table).abs().mean(-1)
            elif name=="original":
                _,score = net.options(state,options,table)
            else:
                logits,score = policies[name].options(net,state,options,table)
                if name=="ranked":
                    proceed.append(logits.argmax(1)!=remaining.size(1))
            if not score.isfinite().all():
                raise FloatingPointError("Nonfinite policy")
            if audit and not t and name!="random":
                out["audit/"+name] = score.cpu()
            pick = score.argmax(1)
            selected = remaining[rows,pick]
            choices.append(selected)
            observed = y[rows,selected]
            if old is not None:
                observed = torch.where(cut>4+t,old[rows,selected],observed)
            xs.append(x[rows,selected,None])
            ys.append(observed[:,None])
            state,_ = net.observe(state,xs[-1],ys[-1],table)
            prefixes.append(answer(net.predict(state,q,table),q))
            j = torch.arange(remaining.size(1)-1,device=x.device)
            remaining = remaining.gather(1,j+(j>=pick[:,None]).long())
        out[name] = prefixes[-1]
        out[name+"_choices"] = torch.stack(choices,1).cpu()
        if name=="ranked":
            # Evaluate stop with only the prefix preceding the first decline.
            out["steps"] = torch.stack(proceed,1).cumprod(1).sum(1).cpu()
            out["elective"] = torch.stack(prefixes,1)[rows.cpu(),out["steps"]]
            a,b = torch.cat(xs,1),torch.cat(ys,1)
            # These controls get precisely the observations selected by ranked.
            out["local"] = pack(predict(local_table(a,b),q)).short().cpu()
            for method in ("nearest","lookup"):
                out[method] = pack(fit(method,a,b)(q)).short().cpu()
        if name=="random":
            out["matched"] = torch.stack(prefixes,1)[rows.cpu(),out["steps"]]
    out["retention_after"] = memory_answer(net,base,table,q)
    if not torch.equal(out["retention_before"],out["retention_after"]):
        raise RuntimeError("An intervention changed the preserved slow-memory predictions")
    if audit:
        # Only now simulate all sixteen alternatives from the original state.
        # Rankers never see any of the outcomes or predictions made here.
        if old is not None:
            raise ValueError("Ranking audit requires a stationary panel")
        predictions = []
        ids = rows.repeat_interleave(16)
        actions = torch.arange(4,20,device=x.device).repeat(len(x))
        for r,a in zip(ids.split(192),actions.split(192),strict=True):
            alt,_ = net.observe(fork(base,r),x[r,a,None],y[r,a,None],table)
            predictions.append(answer(net.predict(alt,q[r],table),q[r]))
        out["audit/predictions"] = torch.cat(predictions).view(len(x),16,-1)
    return out


def load_policy(root,seed,name,device):
    model = ReadingValue().to(device)
    model.load_state_dict(load_file(root/f"{name}-{seed}.safetensors"))
    return model.eval().requires_grad_(False)


@torch.no_grad()
def lock(root, *, encoder=None):
    start = monotonic()
    if not (root/"trained.json").is_file():
        raise RuntimeError("Complete practice before the test")
    plan = json.loads((root/"plan.json").read_text())
    source = Path(plan["source"])
    origin = json.loads((source/"plan.json").read_text())
    for key in ("offset","inquiry_offset"):
        if max(origin[key],plan["offset"]) < min(origin[key]+3*origin["worlds"],
                                                plan["offset"]+3*plan["worlds"]):
            raise ValueError("New test must be independent of the last experiment")
    if encoder is None:
        encoder = open_core(source,origin)
    core = encoder.system.model
    device = core.tokens.weight.device
    panel = panels(device,worlds=plan["worlds"],offset=plan["offset"],variable=True)
    x,q = panel.x[:,:,:20].flatten(0,1),panel.q.flatten(0,1)
    cases = histories(panel,plan["offset"])
    del panel
    rng = torch.Generator().manual_seed(4107471)
    priorities = torch.rand((len(x),16),generator=rng).to(device)
    for seed in plan["seeds"]:
        ledger = PatchLedger()
        stored = {}
        try:
            net,table = restore(encoder,source,origin,seed,ledger)
            policies = {k:load_policy(root,seed,k,device) for k in ("ranked","pointwise")}
            for name,history in cases.items():
                chunks = []
                for i in range(0,len(x),144):
                    s = slice(i,i+144)
                    subset = tuple(v[s] if v is not None else None for v in history)
                    chunks.append(compare(net,table,policies,x[s],subset,q[s],
                                          priorities[s],audit=name=="clean"))
                for key in chunks[0]:
                    tag = key if key.startswith("audit/") else name+"/"+key
                    stored[tag] = torch.cat([v[key] for v in chunks])
                print(seed,name,"sealed",round(monotonic()-start,1),flush=True)
            save_new(root,f"test-{seed}",stored)
        finally:
            ledger.restore(core)
    if not torch.equal(encoder.refresh().cues, encoder.base.cues):
        raise RuntimeError("Original sensory representation failed to restore")
    dump(root/"locked.json",dict(seconds=monotonic()-start,restored=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store",type=Path,required=True)
    torch.set_num_threads(3)
    lock(parser.parse_args().store)
