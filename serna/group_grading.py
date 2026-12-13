"""Fresh-session evaluation of sealed group-writer overlays. No exam training."""
from contextlib import contextmanager
from copy import deepcopy
from math import exp
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

import torch

from .continual_language import _speech_start, _study_stream
from .group_study import inputs, answers, forecasts, restore
from .pathway_lessons import lessons


def _study(base, text, initial):
    # The actual text writer and verifier see only the short lesson.
    row,_ = inputs(base,[text])
    learned,_ = _study_stream(base.system,row,base.net.verifier,initial=initial)
    return base.net.writer.carry(learned)


def _score(base, lesson, memory):
    # Only prefixes are available to the model, with no prompt from the teacher.
    examples = [e for pair in lesson.pairs for e in pair]
    logits = forecasts(base,[e.prefix for e in examples],memory)
    gold = answers(base,examples)
    other = gold.reshape(-1,2).flip(1).flatten()
    if not (other!=gold).all() or not logits.isfinite().all():
        raise ValueError("Need finite forecasts and opposite paired answers")
    i = torch.arange(len(gold),device=logits.device)
    margin = logits[i,gold]-logits[i,other]
    return dict(domain=lesson.domain,margin=margin.tolist(),
                nll=(-logits.log_softmax(-1)[i,gold]).tolist(),
                hits=int((logits.argmax(1)==gold).sum()),pred=logits.argmax(1).tolist(),
                correct=(margin>0).tolist())


def summary(rows):
    margins = [m for row in rows for m in row["margin"]]
    correct = sum(m>0 for m in margins)
    paired = list(zip(margins[::2],margins[1::2],strict=True))
    return dict(n=len(margins),preferred=correct,ties=margins.count(0.),
                both=sum(a>0 and b>0 for a,b in paired),
                ordered=sum(a+b>0 for a,b in paired),
                rank_ties=sum(a+b==0 for a,b in paired),
                margin=mean(margins),top1=sum(r["hits"] for r in rows),
                nll=mean(e for row in rows for e in row["nll"]))


def contrast(folder):
    """Check for learning answer vocabulary without learning the distinction."""
    def read(name):
        return json.loads((folder/(name+"-scores.json")).read_text())["rows"]

    def values(rows):
        return [(exp(-loss),exp(-loss-margin),margin>0) for row in rows
                for loss,margin in zip(row["nll"],row["margin"],strict=True)]

    baseline = read("base")
    report = {}
    for arm in ("base","connected","initial","without_group_input","without_edges"):
        actual = read(arm)
        report[arm] = {}
        for split in ("source","studied"):
            if [r["domain"] for r in baseline[split]] != [r["domain"] for r in actual[split]]:
                raise ValueError("Mismatched comparison panels")
            before,now = values(baseline[split]),values(actual[split])
            pairs = list(zip(before,now,strict=True))
            report[arm][split] = dict(summary(actual[split]),
                changed=sum(a[2]!=b[2] for a,b in pairs),
                gold_increased=sum(b[0]>a[0] for a,b in pairs),
                opposite_increased=sum(b[1]>a[1] for a,b in pairs),
                mean_gold=mean(g for g,_,_ in now),
                mean_opposite=mean(o for _,o,_ in now))
    return report


@torch.no_grad()
def _evaluate(base,name,*,source_snapshot=None):
    base._check()
    versions = [(p,p._version) for m in (base.core,base.net)
                for p in (*m.parameters(),*m.buffers())]
    train = lessons("train")
    # Exactly the same independent source reading in every condition.
    # No target selection and no explicit matching or solution retrieval.
    slow = _speech_start(base.system)
    for lesson in train:
        slow = _study(base,lesson.text,slow)
    frozen = [t.clone() for t in slow.tensors()]
    if source_snapshot is not None:
        source_snapshot(slow.fast.detach().clone())
    print("Read",name,"slow norm",float(slow.slow.norm()),flush=True)
    rows = {k:[] for k in ("train","validation","cold","source","studied")}
    for split in ("train","validation"):
        rows[split] = [_score(base,item,slow) for item in lessons(split)]
    exam = lessons("exam")
    for item in exam:
        rows["cold"].append(_score(base,item,None))
        rows["source"].append(_score(base,item,slow))
    # Lock all transfer scores before studying any material from the target.
    for item in exam:
        prior = replace(slow,**{k:v.clone() for k,v in vars(slow).items()})
        fresh = _study(base,item.text,prior)
        rows["studied"].append(_score(base,item,fresh))
    if not all(torch.equal(v,t) for v,t in zip(frozen,slow.tensors(),strict=True)):
        raise RuntimeError("A target study leaked into another session")
    if any(t._version!=v for t,v in versions):
        raise RuntimeError("Grading changed a learned parameter")
    summary_rows = {k:summary(v) for k,v in rows.items()}
    for k in ("cold","source","studied"):
        for plumbing,label in ((True,"plumbing"),(False,"other")):
            group = [r for r in rows[k] if r["domain"].startswith("plumbing")==plumbing]
            summary_rows[k+"_"+label] = summary(group)
    print(name,{k:summary_rows[k] for k in ("source","studied")},flush=True)
    return dict(name=name,summary=summary_rows,rows=rows)


@contextmanager
def _parent_arm(base,parent):
    """Restore the exact parent writer and remove the experimental parameters."""
    writer = base.net.writer
    group = writer.group_control
    trained = deepcopy(writer.state_dict())
    flags = {k:base.metadata.pop(k) for k in ("pathway_version","group_writer_version")}
    opt = base.opt.param_groups[0]
    prev = opt["params"]
    try:
        writer.group_control = None
        base.core.group_paths = False
        opt["params"] = list(writer.parameters())
        writer.load_state_dict(parent,strict=True)
        base._check()
        yield
    finally:
        writer.group_control = group
        base.core.group_paths = True
        base.metadata.update(flags)
        opt["params"] = prev
        writer.load_state_dict(trained,strict=True)
        base._check()


@torch.no_grad()
def grade(base,folder,parent):
    """Both training runs must already have finished. Never tune on these scores."""
    for arm in ("base","connected"):
        if not (folder/(arm+".json")).exists():
            raise ValueError("Expected two sealed practice runs")
    def save(name):
        target = folder/(name+"-scores.json")
        if target.exists():
            raise FileExistsError(target)
        report = _evaluate(base,name)
        with target.open("x") as f:
            json.dump(report,f,allow_nan=False,indent=2)
    with _parent_arm(base,parent):
        save("initial")
        restore(base,folder,"base")
        save("base")
    save("connected")
    # Within the trained arm isolate the new input to the writer from the
    # permanent edges' direct effect on the core. No retraining or tuning.
    control = base.net.writer.group_control
    for name,tensor in (("without_group_input",control.modulation),("without_edges",control.edges)):
        original = tensor.clone()
        try:
            tensor.zero_()
            save(name)
        finally:
            tensor.copy_(original)
    with (folder/"comparison.json").open("x") as f:
        json.dump(contrast(folder),f,allow_nan=False,indent=2)
