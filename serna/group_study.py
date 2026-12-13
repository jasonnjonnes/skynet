"""Matched training of the current writer and a group-connected copy.

Later token losses update the shared writer and (only in the experiment) the
direct connections. The language backbone, verifier and vocabulary stay fixed.
Each exported writer is tied to the original full regional checkpoint.
"""
from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from .base import load_base
from .base_speech_sleep import _record, _unroll
from .custom import METAPLASTIC
from .language import _logits, _precision
from .pathway_lessons import lessons


def inputs(base, texts):
    tok = base.tokenizer
    bos = tok.token_to_id("<bos>")
    rows = [torch.tensor([bos,*tok.encode(t,add_special_tokens=False).ids]) for t in texts]
    ids = torch.nn.utils.rnn.pad_sequence(rows,batch_first=True,
                                          padding_value=tok.token_to_id("<pad>")).to(base.table.device)
    if not all(len(row)>1 for row in rows) or int(ids.max())>=base.system.vocabulary:
        raise ValueError("Invalid or out-of-vocabulary text")
    return ids,ids.ne(tok.token_to_id("<pad>"))


def answers(base,examples):
    codes = [base.tokenizer.encode(e.answer,add_special_tokens=False).ids for e in examples]
    if any(len(c)!=1 for c in codes):
        raise ValueError("Need a single token per completion")
    return torch.tensor([c[0] for c in codes],device=base.table.device)


def forecasts(base, prefixes, memory=None):
    """Independent full-vocabulary predictions. No answer input or pair features."""
    ids,valid = inputs(base,prefixes)
    edits = None
    if memory is not None:
        edits = base.system.edits(replace(memory,fast=memory.fast.repeat(len(prefixes),1,1)))
    with _precision(ids.device):
        logits,_,_ = _logits(base.core,ids,base.system.vocabulary,core_edits=edits,valid=valid)
    return logits[torch.arange(len(ids),device=ids.device),valid.sum(1)-1].float()


def _norm(parameters):
    gradients = [p.grad.detach().float().norm() for p in parameters if p.grad is not None]
    return torch.stack(gradients).norm().item() if gradients else 0.


def paired_loss(logits,gold,order):
    """Use only training labels after forecasting each prefix independently.

    Reversing the premise reverses the preferred word. A fixed preference
    for either word cancels in the pair term, even if both logits rise.
    """
    if len(order)!=len(logits) or len(order)%2 or sorted(order)!=list(range(len(order))):
        raise ValueError("Expected complete opposing pairs and a permutation")
    index = torch.tensor(order,device=logits.device).argsort()
    ordered = logits[index]
    labels = gold[index]
    foil = labels.reshape(-1,2).flip(1).reshape(-1)
    if (labels==foil).any():
        raise ValueError("Each training pair needs opposite outcomes")
    rows = torch.arange(len(logits),device=logits.device)
    margin = ordered[rows,labels]-ordered[rows,foil]
    choose = F.softplus(-margin).mean()
    reverse = F.softplus(-margin.reshape(-1,2).mean(1)).mean()
    return choose,reverse


def practice(base,item,opt,rng,*,signal="token"):
    # Record observed prose on the real core. Recompute for each update so the
    # new connections affect the next recording. Never replay a test question.
    writer = base.net.writer
    row = inputs(base,[item.text])[0][0]
    _,trace = _record(base,row,len(row)-1,[])
    source = [e for pair in item.pairs for e in pair]
    order = list(range(len(source)))
    rng.shuffle(order)
    examples = [source[j] for j in order]
    opt.zero_grad(set_to_none=True)
    writer.requires_grad_(True)
    try:
        # Reset all transient state before independent, later questions.
        memory = writer.carry(_unroll(base.system,[trace]))
        logits = forecasts(base,[e.prefix for e in examples],memory)
        gold = answers(base,examples)
        token = F.cross_entropy(logits,gold)
        loss = token
        metrics = dict(token_loss=token.item())
        if signal=="paired":
            choose,reverse = paired_loss(logits,gold,order)
            loss = .10*token+.45*choose+.45*reverse
            metrics.update(conditional=choose.item(),reversal=reverse.item())
        elif signal!="token":
            raise ValueError("Unknown training signal")
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite practice loss")
        loss.backward()
        shared = [p for k,p in writer.named_parameters() if not k.startswith("group_control.")]
        norms = dict(shared=_norm(shared))
        control = writer.group_control
        if control is not None:
            norms.update(edges=_norm([control.edges]),modulation=_norm([control.modulation]))
            if control.modulation.grad is not None:
                for key,col in (("rate",4),("gain",11),("sensitivity",12)):
                    norms[key] = float(control.modulation.grad[...,col].norm())
        torch.nn.utils.clip_grad_norm_(writer.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if not all(p.isfinite().all() for p in writer.parameters()):
            raise FloatingPointError("Invalid writer after practice")
        return dict(tokens=len(row)-1,queries=len(examples),loss=loss.item(),grad=norms,**metrics,
                    hits=int((logits.argmax(-1)==gold).sum()))
    finally:
        writer.requires_grad_(False)
        opt.zero_grad(set_to_none=True)


def _save(base, folder, name):
    path = folder/(name+".safetensors")
    if path.exists():
        raise FileExistsError(path)
    writer = base.net.writer
    metadata={"parent":base.identity,"arm":name,"type":"serena-group-study-1"}
    if writer.uncapped:
        metadata["uncapped_version"]=base.metadata["uncapped_version"]
    save_file({k:v.detach().contiguous().cpu() for k,v in writer.state_dict().items()},path,
              metadata=metadata)
    return sha256(path.read_bytes()).hexdigest()


def restore(base,folder,name):
    """Load a standalone experimental overlay into a disposable clean parent."""
    manifest = json.loads((folder/(name+".json")).read_text())
    path = folder/(name+".safetensors")
    if (name not in ("base","connected") or manifest["parent"]!=base.identity
            or manifest["sha256"]!=sha256(path.read_bytes()).hexdigest()
            or base.net.transfer is not None or base.core.group_paths):
        raise ValueError("Unmatched checkpoint or comparison arm")
    with safe_open(path,framework="pt",device="cpu") as f:
        metadata={"parent":base.identity,"arm":name,"type":"serena-group-study-1"}
        if manifest.get("uncapped"):
            from .custom_io import UNCAPPED_VERSION
            metadata["uncapped_version"]=UNCAPPED_VERSION
        if f.metadata()!=metadata:
            raise ValueError("Unexpected writer metadata")
        if manifest.get("uncapped") and not base.net.writer.uncapped:
            base.remove_plasticity_ceiling()
        if bool(manifest.get("uncapped")) != base.net.writer.uncapped:
            raise ValueError("Mismatched plasticity mode")
        if name=="connected":
            base.enable_group_writer()
        base.net.writer.load_state_dict({k:f.get_tensor(k) for k in f.keys()},strict=True)
    base._check()


def _fit(base,folder,name,epochs,seed,*,signal="token",initial_hash=None):
    base._check()
    writer = base.net.writer
    start = perf_counter()
    before = {k:p.detach().clone() for k,p in writer.named_parameters()}
    opt = torch.optim.AdamW(writer.parameters(),lr=.0025,weight_decay=0.)
    history = []
    data = lessons("train")
    rng = Random(seed)
    for epoch in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for i in order:
            step = practice(base,data[i],opt,rng,signal=signal)
            history.append(dict(lesson=i,**step))
            if len(history)==1 or len(history)%5==0:
                print(name,len(history),step,round(perf_counter()-start,1),"sec",flush=True)
    changed = {k:int((v!=before[k]).sum()) for k,v in writer.named_parameters()}
    if not sum(changed.values()):
        raise RuntimeError("No writer updates")
    if writer.group_control is not None:
        for key in ("edges","modulation"):
            if not changed["group_control."+key] or not any(t["grad"][key]>0 for t in history):
                raise RuntimeError("No learning signal on "+key)
    report = dict(parent=base.identity,seed=seed,epochs=epochs,steps=len(history),name=name,
                  uncapped=writer.uncapped,signal=signal,initial_hash=initial_hash,
                  seconds=perf_counter()-start,history=history,changed=changed,
                  peak_allocated=torch.cuda.max_memory_allocated() if base.table.is_cuda else None,
                  sha256=_save(base,folder,name))
    with (folder/(name+".json")).open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    return report


def compare(base,folder,*,epochs=3,seed=51981):
    base._check()
    if (base.net.transfer is not None or base.core.group_paths or epochs<1
            or base.metadata.get("writer_architecture")!=METAPLASTIC):
        raise ValueError("Load an unmodified metaplastic generation")
    folder.mkdir(exist_ok=False,parents=True)
    writer = base.net.writer
    parent = deepcopy(writer.state_dict())
    versions = [(p,p._version) for k,p in base.core.named_parameters()
                if not k.startswith("native_writer.")]
    for name in ("base","connected"):
        if base.table.is_cuda:
            torch.cuda.reset_peak_memory_stats()
        if name=="connected":
            writer.load_state_dict(parent)
            base.enable_group_writer()
        print("Training",name,base.identity,flush=True)
        _fit(base,folder,name,epochs,seed)
        if any(p._version!=v for p,v in versions):
            raise RuntimeError("Unexpected backbone change")
    # Run only after both exports are sealed. Evaluation cannot update training.
    from .group_grading import grade
    grade(base,folder,parent)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--epochs",type=int,default=3)
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(51981)
    torch.use_deterministic_algorithms(True,warn_only=True)
    compare(load_base(args.base),args.output,epochs=args.epochs)


if __name__=="__main__":
    main()
