"""Compare a history-sensitive writer with the same trained hybrid given equal sleep."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from .hybrid_comparison import BUDGETS, FAMILIES, _save, _write, panel, grade, load_writer
from .hybrid_writer import HybridWriter
from .metaplastic import MetaWriter
from .subconscious import Synapses, forecast


def _reset(writer, state, reset=False):
    if reset or not hasattr(writer, "carry"):
        return state.reset_to_slow()
    return writer.carry(state)


def _blank(state):
    return replace(state, fast=torch.zeros_like(state.fast), slow=torch.zeros_like(state.slow))


def _read(writer, state, cues, labels, checkpoints):
    saved = []
    for step,(x,y) in enumerate(zip(cues.unbind(1),labels.unbind(1),strict=True),1):
        state = _write(writer,state,x,y,step%4 == 0)
        if step in checkpoints:
            saved.append(state)
    return state, saved


def _merge(*states):
    return Synapses(*(torch.cat(values) for values in zip(*(s.tensors() for s in states),strict=True)))


def _to(batch,device):
    return [type(d)(*(item.to(device) for item in vars(d).values())) for d in batch]


def _score(weights, queries, target, active, *, reversal=False):
    # This training loss alone has the practice key. Never expose it to _read.
    errors = F.softplus(-forecast(weights,queries)*target)
    selected = errors.gather(-1,active[:,None].expand(-1,queries.size(1),-1))
    if reversal:
        return .55*selected[...,0].mean()+.30*selected[...,1:].mean()+.15*errors.mean()
    return .65*selected.mean()+.35*errors.mean()


def _noisy(lesson,key):
    """Generate the eight visible readings on the isolated-error branch."""
    stable = lesson.corrections.clone()
    i = key.active[:,None,:1].expand(-1,stable.size(1)-1,-1)
    stable[:,1:].scatter_(-1,i,-stable[:,1:].gather(-1,i))
    return stable


def practice_loss(writer, seed, worlds=6):
    """Backpropagate through learning, a reset and three subsequent trajectories.

    One rule reverses, one stream includes a single unreliable reading, and a
    new world of the same family is learned without carrying any weight values.
    No persistent profile is read or published by these simulations.
    """
    if type(worlds) is not int or worlds<3 or worlds%3:
        raise ValueError("Practice requires equal numbers from three families")
    device = next(writer.parameters()).device
    seed = int(seed) % (2**62)
    a,key = _to(panel(seed,worlds//3,exam=False),device)
    b,other = _to(panel(seed+1,worlds//3,exam=False),device)
    state, milestones = _read(writer,writer.empty(worlds,12,a.cues.size(-1)),
                               a.cues,a.observations,BUDGETS)
    initial = torch.stack([_score(s.fast,a.queries,key.first,key.active) for s in milestones]).mean()
    durable = _reset(writer,state)
    recall = _score(durable.slow,a.queries,key.first,key.active)
    # Reconstruct the original observations on replacement inputs using the
    # generator's law. Only the first reading of this branch is contradicted.
    stable = _noisy(a,key)
    cues = torch.cat((a.replacement,a.replacement,b.cues[:,:8]))
    labels = torch.cat((a.corrections,stable,b.observations[:,:8]))
    combined = _merge(durable,durable,_blank(durable))
    last, stages = _read(writer,combined,cues,labels,(2,4,8))

    def future(w):
        rev,noise,new = w.chunk(3)
        return (.55*_score(rev,a.queries,key.second,key.active,reversal=True)
                +.2*_score(noise,a.queries,key.first,key.active)
                +.25*_score(new,b.queries,other.first,other.active))
    later = torch.stack([future(s.fast) for s in stages]).mean()
    return .28*initial+.12*recall+.48*later+.12*future(last.slow)


def train(base, output, steps=64, worlds=6, seed=11053017, controller_seed=731, lr=.0025):
    if min(steps,worlds)<1 or worlds%3 or not 0<lr<=1:
        raise ValueError("Invalid budget")
    parent, identity = load_writer(base, HybridWriter)
    output.mkdir(exist_ok=False,parents=True)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(controller_seed)
        new = MetaWriter.from_hybrid(parent)
    hashes = {"parent":_save(parent,output/"parent.safetensors"),
              "initial":_save(new,output/"initial.safetensors")}
    training = {}
    for name,model in (("control",parent),("hybrid",new)):
        model.train().requires_grad_(True)
        opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.)
        start = perf_counter()
        history = []
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = practice_loss(model,seed+step*2,worlds)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            history.append(dict(loss=loss.item(),norm=norm.item()))
            if step%16 == 0:
                print(name,step+1,history[-1],flush=True)
        hashes[name] = _save(model,output/(name+".safetensors"))
        training[name] = dict(seconds=perf_counter()-start,history=history,
                              parameters=sum(p.numel() for p in model.parameters()))
    plan = dict(writer_architecture=MetaWriter.architecture,parent=identity,controller_seed=controller_seed,
                seed=seed,steps=steps,worlds_per_step=worlds,sha256=hashes,lr=lr,training=training,
                exam_seeds=list(range(12455291,12455315,2)),exam_per_family=6,budgets=BUDGETS)
    (output/"plan.json").write_text(json.dumps(plan,indent=2,allow_nan=False))
    return plan


@torch.no_grad()
def predict(writer,a,b,noisy,reset=False):
    """Every branch reads lessons only. grade_branches supplies the hidden exam."""
    empty = writer.empty(len(a.cues),12,a.cues.size(-1))
    last,stages = _read(writer,empty,a.cues,a.observations,BUDGETS)
    curve = torch.stack([forecast(s.fast,a.queries) for s in stages],1)
    durable = _reset(writer,last,reset)
    # Reversal, no old weights or history, a single bad reading, new rule
    # retaining only the profile, and the same new rule from a cold start.
    batch = _merge(durable,empty,durable,_blank(durable),empty)
    x = torch.cat((a.replacement,)*3+(b.cues[:,:8],)*2)
    y = torch.cat((a.corrections,a.corrections,noisy,b.observations[:,:8],b.observations[:,:8]))
    after,checks = _read(writer,batch,x,y,(1,2,4,8))
    extra = {}
    for t,s in zip((1,2,4,8),checks,strict=True):
        rev,cold,noise,warm,fresh = s.fast.chunk(5)
        extra[t] = (forecast(rev,a.queries),forecast(noise,a.queries),
                    forecast(warm,b.queries),forecast(fresh,b.queries))
    preds = (curve,forecast(durable.fast,a.queries),extra[8][0],forecast(cold,a.queries))
    return preds,extra,forecast(after.slow.chunk(5)[0],a.queries)


def grade_branches(outputs,key,other):
    predictions,extra,slow = outputs
    if not all(torch.isfinite(t).all() for t in (*predictions,slow,*sum(extra.values(),()))):
        raise FloatingPointError("Nonfinite exam prediction")
    result = grade(predictions,key)
    def exact(x,y):
        return ((x>0)==(y>0)).all(-1).double().mean(1)
    def changed(x,y):
        return ((x>0)==(y>0)).gather(-1,key.active[:,None,:1].expand(-1,x.size(1),-1)).double().mean((1,2))
    result["slow_revised"] = changed(slow,key.second)
    result["slow_revised_exact"] = exact(slow,key.second)
    result["before_glitch"] = changed(predictions[1],key.first)
    for t,(rev,noise,warm,fresh) in extra.items():
        result[f"reversal_{t}"] = changed(rev,key.second)
        result[f"glitch_{t}"] = changed(noise,key.first)
        result[f"new_{t}"] = exact(warm,other.first)
        result[f"cold_{t}"] = exact(fresh,other.first)
        result[f"history_gain_{t}"] = result[f"new_{t}"]-result[f"cold_{t}"]
    return result


@contextmanager
def _hooks(model,controller,adaptation,credit,persistence):
    with ExitStack() as stack:
        for module,fn in ((model.controller,controller),(model.adaptation,adaptation),
                          (model.controller.credit,credit),(model.adaptation.persistence,persistence)):
            stack.callback(module.register_forward_hook(fn).remove)
        yield


@torch.no_grad()
def mean_gates(model,seed):
    """Average *activated* controls on practice worlds. Keep every local equation."""
    saved = []
    obs = {"local":[],"credit":[],"persistence":[]}
    def base(module,args,value):
        saved.append(value[1])
    def gates(module,args,value):
        raw = torch.cat((saved.pop()+value[...,:12],value[...,12:]),-1)
        # Coordinate 11 is a reporting head only.
        obs["local"].append(torch.cat((raw[...,:4].softmax(-1),raw[...,4:].sigmoid()),-1))
    def collect(name):
        def hook(module,args,value):
            obs[name].append(value.sigmoid())
        return hook
    with _hooks(model,base,gates,collect("credit"),collect("persistence")):
        for i in range(4):
            (a,k),(b,_) = [panel(seed+i*2+j,3,exam=False) for j in range(2)]
            predict(model,a,b,_noisy(a,k))
    means = {k:torch.cat(v).mean((0,1)).clamp(1.e-6,1.-1.e-6) for k,v in obs.items()}
    local = means["local"]
    return (torch.cat((local[:4].log(),local[4:].logit())),means["credit"].logit(),
            means["persistence"].logit())


def freeze(model,means):
    local,credit,persistence = means
    def clear(module,args,value):
        return value[0], torch.zeros_like(value[1])
    def constant(c):
        return lambda module,args,value: c.expand_as(value)
    return _hooks(model,clear,constant(local),constant(credit),constant(persistence))


def evaluate(output):
    from .base import _digest
    plan = json.loads((output/"plan.json").read_text())
    arms = {}
    for name,kind in (("parent",HybridWriter),("control",HybridWriter),
                      ("initial",MetaWriter),("hybrid",MetaWriter)):
        path = output/(name+".safetensors")
        if _digest(path) != plan["sha256"][name]:
            raise ValueError("Invalid practice writer")
        arm = kind()
        arm.load_state_dict(load_file(path),strict=True)
        arms[name] = arm.eval().requires_grad_(False)
    means = mean_gates(arms["hybrid"],plan["seed"])
    exams = []
    for seed in plan["exam_seeds"]:
        (a,key),(b,other) = [panel(seed+j,plan["exam_per_family"],exam=True) for j in range(2)]
        exams.append(((a,b,_noisy(a,key)),(key,other)))

    results = {}
    arms.update(clear_history=arms["hybrid"],fixed_gates=arms["hybrid"])
    for name,model in arms.items():
        with (freeze(model,means) if name=="fixed_gates" else ExitStack()):
            rows = [grade_branches(predict(model,*inputs,reset=name=="clear_history"),*keys)
                    for inputs,keys in exams]
        scores = {k:torch.stack([v[k].view(len(FAMILIES),-1) for v in rows]) for k in rows[0]}
        avg = {k:float(x.mean()) for k,x in scores.items()}
        results[name] = dict(average=avg,
            by_family={f:{k:float(x[:,i].mean()) for k,x in scores.items()} for i,f in enumerate(FAMILIES)},
            by_seed={k:x.mean((1,2)).tolist() for k,x in scores.items()})
        print(name,{k:round(avg[k],4) for k in ("mean_exact","slow_exact","revised","from_scratch",
              "retained_after","revised_exact","slow_revised","glitch_1","glitch_8","history_gain_8")},flush=True)
    report = dict(worlds=len(exams)*len(FAMILIES)*plan["exam_per_family"],arms=results,
                  fixed_gate_logits=[t.tolist() for t in means])
    (output/"results.json").write_text(json.dumps(report,allow_nan=False,indent=2))
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--steps",type=int,default=64)
    cli.add_argument("--seed",type=int,default=11053017,help="Initial practice seed")
    cli.add_argument("--controller-seed",type=int,default=731,help="New adaptation layers only")
    cli.add_argument("--evaluate-only",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    if not args.evaluate_only:
        if args.base is None:
            cli.error("Training requires --base")
        train(args.base,args.output,args.steps,seed=args.seed,controller_seed=args.controller_seed)
    evaluate(args.output)
