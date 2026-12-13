"""Reopen one complete continuous stream on its original regional parent."""
from contextlib import contextmanager
from dataclasses import fields, is_dataclass, replace
import json
from pathlib import Path

import torch
from safetensors import safe_open

from .continuous_run import ARMS, BUDGETS, SEEDS
from .learner_generations import Config, branch
from .neural_verifier import Assessment, Prediction
from .pathway_exam import _arm
from .sleep_checkpoint import _unpack
from .uncapped_study import fingerprint, pristine
from .world_skills import Experience, Retrieval


def _rebuild(template, data):
    """Restore only fields and types of the known live stream."""
    if is_dataclass(template):
        if not isinstance(data,dict) or data.keys()!=vars(template).keys():
            raise ValueError("Incomplete stream fields")
        return replace(template,**{f.name:_rebuild(getattr(template,f.name),data[f.name])
                                   for f in fields(template)})
    if isinstance(template,torch.Tensor):
        if (not isinstance(data,torch.Tensor) or data.shape!=template.shape
                or data.dtype!=template.dtype or not data.isfinite().all()):
            raise ValueError("Invalid continuation tensor")
        return data.to(template.device)
    if data!=template:
        raise ValueError("Mismatched stream field")
    return data


def _stream(net,table,state,lanes,steps):
    # The blank object is just a schema. No observation is replayed.
    if "working" not in state:
        state = dict(state,working=None)  # Before opt-in context inference.
    blank = net.empty(lanes)
    bits,n = net.bits,steps*BUDGETS[-1]
    z = blank.context.new_empty
    window = BUDGETS[-1]-BUDGETS[-2]
    row = z((lanes,window,bits))
    pred = Prediction(row,z((lanes,window,3)),z((lanes,32)))
    report = Assessment(pred,row,blank.monitor.hidden,z((lanes,3)),row)
    history = z((lanes,n,bits))
    hit = None
    if n>=net.skills.minimum:
        hit = Retrieval(z((lanes,),dtype=torch.bool),z((lanes,bits),dtype=torch.bool))
        if len(net.skills.library):
            k = sum(min(6,len(net.skills.index.groups(net.skills.library,group,table))) for group,enabled in
                    (("skill",net.skills.skills),("memory",net.skills.memory and net.skills.consensus))
                    if enabled)
            hit = replace(hit,weights=blank.memory.fast,strength=z((lanes,bits)),
                          hypotheses=z((lanes,bits,k,net.nfeatures)) if k else None,
                          votes=z((lanes,bits,k)) if k else None)
    expected = replace(blank,events=steps*(len(BUDGETS)-1),experience=Experience(history,history),
                       monitor=replace(blank.monitor,last=report),retrieval=hit)
    result = _rebuild(expected,state)
    if (not (result.memory.count==n).all() or not (result.experience.x.abs()==1).all()
            or not (result.experience.y.abs()==1).all()
            or not torch.equal(result.monitor.hidden,result.monitor.last.hidden)):
        raise ValueError("Corrupt continuous history")
    return result


def _optimizer(writer,data,steps):
    opt = torch.optim.AdamW(writer.parameters(),lr=.0007,weight_decay=0.)
    if data is None or data["param_groups"]!=opt.state_dict()["param_groups"]:
        raise ValueError("Mismatched optimizer")
    # Persistence gates participate only during a reset, which never ran.
    expected = {i:p for i,(name,p) in enumerate(writer.named_parameters())
                if not name.startswith("adaptation.persistence.")}
    if data["state"].keys()!=expected.keys():
        raise ValueError("Missing writer moments")
    for i,p in expected.items():
        state = data["state"][i]
        if (state.keys()!={"step","exp_avg","exp_avg_sq"} or state["step"].ndim!=0
                or state["step"].item()!=steps):
            raise ValueError("Incorrect AdamW step")
        for field in ("exp_avg","exp_avg_sq"):
            _rebuild(p,state[field])
    opt.load_state_dict(data)
    return opt


@contextmanager
def resume(base,folder,index=0,arm="related"):
    """Yield (live stream, AdamW or None). Keep all further worlds in this context."""
    if type(index)!=int or not 0<=index<len(SEEDS) or arm not in ARMS:
        raise ValueError("Unknown continuous run")
    root = Path(folder)
    label = f"{index}-{arm}"
    plan = json.loads((root/"plan.json").read_text())
    run = json.loads((root/(label+".json")).read_text())
    config = dict(index=index,arm=arm,width=plan["width"],isolated=plan["isolated"])
    if (plan["parent"]!=base.identity or plan["seeds"]!=list(SEEDS)
            or plan["budgets"]!=list(BUDGETS) or plan["arms"]!=list(ARMS)
            or type(plan["isolated"])!=bool or type(plan["lanes"])!=int or plan["lanes"]<1
            or any(run[k]!=v for k,v in config.items()) or not run["history"]):
        raise ValueError("Wrong parent or run configuration")
    for t,record in enumerate(run["history"],1):
        if (record["events"]!=t*(len(BUDGETS)-1) or record["readings"]!=t*BUDGETS[-1]
                or record.get("adam_step")!=(None if arm=="fixed" else t)):
            raise ValueError("Invalid world history")
    with safe_open(root/(label+"-stream.safetensors"),framework="pt",device="cpu") as archive:
        meta = archive.metadata()
        if meta["parent"]!=base.identity or json.loads(meta["config"])!=config:
            raise ValueError("Mismatched snapshot")
        data = _unpack(json.loads(meta["tree"]),archive,"cpu")
    with pristine(base):
        writer = branch(base,plan["width"],Config(),index)
        if fingerprint(writer)!=run["initial"]:
            raise ValueError("Mismatched initial writer")
        shapes = writer.state_dict()
        if data["writer"].keys()!=shapes.keys():
            raise ValueError("Incomplete writer")
        writer.load_state_dict({k:_rebuild(p,data["writer"][k]) for k,p in shapes.items()})
        if fingerprint(writer)!=run["final"] or (data["optimizer"] is None)!=(arm=="fixed"):
            raise ValueError("Mismatched final writer or optimizer")
        writer.requires_grad_(arm!="fixed")
        steps = len(run["history"])
        opt = None if arm=="fixed" else _optimizer(writer,data["optimizer"],steps)
        with _arm(base,False,plan["isolated"]):
            yield _stream(base.net,base.table,data["stream"],plan["lanes"],steps),opt
