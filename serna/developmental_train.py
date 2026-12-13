"""Time-bounded backpropagation curriculum on an independent Serena generation."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
from time import monotonic

import torch

from .base import load_base
from .continual_language import _signals
from .custom import REGIONS
from .developmental_data import Curriculum
from .developmental_exam import evaluate
from .developmental_update import Development
from .language_school_writer import Classroom
from .receptive_data import pair
from .receptive_learning import experience, sleep
from .receptive_trial import audit
from .studio_regional import RegionalChat
from .verifier_speech import teach


def write(file, data):
    tmp = file.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False),encoding="utf-8")
    tmp.replace(file)


def log(event, **data):
    print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),event=event,**data),
                     allow_nan=False),flush=True)


def rehearse(student, index, seed):
    """Writer and action sleep on training histories. Do not overwrite Adam's bank masters."""
    chat = RegionalChat(student.base)
    items = pair("train",index,seed)
    records = [experience(chat,item,student.base.system.layer) for item in items]
    with torch.no_grad():
        observed = []
        for item in records:
            hidden, _, _, target, *_ = item.correction
            logits = hidden @ student.table.T
            signals, predicted = _signals(logits,logits,student.counts.expand(len(hidden),-1))
            regions = hidden.view(len(hidden),len(REGIONS),4,-1).mean(-1).flatten(1)
            forecast = student.verifier.predict(student.monitor.expand(len(hidden),-1),signals,regions,speech=True)
            observed.append((forecast.token_features.flatten(0,2),predicted.flatten().eq(target).float()))
    result = sleep(student,records)
    teach(student.verifier,observed,epochs=2)
    return dict(topic=items[0].topic, verifier_steps=int(student.verifier.token_steps), **result)


def run(base, course, out, *, seconds=1800., seed=34817, lr=5.e-5, groups=4,
        chunk=96, sleep_every=128, max_steps=None):
    student = Classroom(base)
    cuda = base.core.tokens.weight.is_cuda
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    trainer = Development(base,lr=lr,groups=groups,chunk=chunk)
    e = trainer.engine
    stats = Counter()
    counts, targets, gradients = Counter(), Counter(), Counter()
    depth = Counter()
    log("ready",parent=base.identity, data=course.counts, engine=e.report())
    start = monotonic()
    elapsed = 0.
    pairs = 0
    with (out/"lessons.jsonl").open("x",encoding="utf-8") as records:
        while elapsed < seconds and (max_steps is None or e.steps < max_steps):
            progress = elapsed/seconds
            lesson = course.next(progress)
            if lesson.turns:
                pairs += 1
            # Interleave joined and separated presentations from the start.
            separate = lesson.family == "weakness" or pairs % 2 == 1
            row = trainer.step(lesson,progress=progress,separate=separate)
            course.feedback(lesson.topic,row["loss"])
            counts[lesson.family] += 1
            targets[lesson.family] += sum(map(len,lesson.answers))
            gradients.update({k:1 for k,v in row["gradients"].items() if v>0})
            depth.update(dict(enumerate(row["depth"])))
            stats["separated_pairs"] += int(row["separate"])
            stats["questions"] += len(lesson.questions)
            stats["shared_passages"] += int(len(lesson.context)>1 and len(lesson.questions)>1)
            if lesson.family == "science":
                stats[lesson.topic] += len(lesson.answers)
            if sleep_every and (e.steps==8 or e.steps % sleep_every==0):
                trainer.pause()
                review = rehearse(student,stats["sleep"],seed+1)
                stats["sleep"] += 1
                row["rehearsal"] = review
                trainer.resume()
                log("replay",step=e.steps,topic=review["topic"],writer=review["writer_changed"],
                    memory=review["memory_changed"],actions=review["actions"]["changed"],
                    gains=review["gain"],verifier_steps=review["verifier_steps"])
            elapsed = monotonic()-start
            row.update(step=e.steps,elapsed=elapsed)
            records.write(json.dumps(row,allow_nan=False)+"\n")
            if e.steps<=10 or e.steps%32==0 or elapsed>=seconds:
                records.flush()
                summary = dict(parent=base.identity,step=e.steps,elapsed=elapsed,seconds=seconds,
                    family=lesson.family,loss=row["loss"],norm=row["norm"],questions=stats["questions"],
                    input_tokens=sum(course.tokens.values()),reply_tokens=sum(targets.values()),
                    gradient_steps=gradients,depth=depth,stats=stats,
                    groups=e.budget.stats() if e.budget else {},
                    peak_gib=torch.cuda.max_memory_allocated()/2**30 if cuda else None)
                write(out/"progress.json",summary)
                log("training",**summary)
            if (out/"STOP").exists():
                break
    trainer.close()
    finished = dict(parent=base.identity,step=e.steps,elapsed=elapsed,requested=seconds,seed=seed,
                    lessons=counts,input_tokens=course.tokens,reply_tokens=targets,gradient_steps=gradients,
                    depth=depth,stats=stats,groups=e.budget.stats() if e.budget else {},
                    peak_gib=torch.cuda.max_memory_allocated()/2**30 if cuda else None)
    write(out/"trained.json",finished)
    log("trained",**finished)
    return finished


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(args):
    if (not math.isfinite(args.seconds) or args.seconds<=0 or args.pairs<1 or args.groups<1
            or args.chunk<8 or args.sleep_every<1 or not math.isfinite(args.lr) or args.lr<=0):
        raise ValueError("Expected a positive training budget and valid learning settings")
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    write(out/"plan.json",{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    log("load",source=str(args.base))
    base = load_base(args.base,device=args.device)
    audit(base.tokenizer,"test",args.pairs,args.exam_seed)
    if args.baseline:
        before = json.loads(args.baseline.read_text())
        if (before["identity"],before["split"],before["seed"],before["pairs"]) != (
                base.identity,"test",args.exam_seed,args.pairs):
            raise ValueError("Mismatched reference checkpoint or test panel")
    else:
        before = dict(identity=base.identity,**evaluate(base,"test",seed=args.exam_seed,pairs=args.pairs))
    write(out/"before.json",before)
    course = Curriculum(base.tokenizer,args.foundation,args.text,args.seed)
    finished = run(base,course,out,seconds=args.seconds,seed=args.seed,lr=args.lr,groups=args.groups,
                   chunk=args.chunk,sleep_every=args.sleep_every)
    release()
    base.metadata["training_steps"] = base.metadata.get("training_steps",0)+finished["step"]
    base.metadata["developmental"] = dict(parent=base.identity,steps=finished["step"],
        sleep=finished["stats"].get("sleep",0),seconds=finished["elapsed"],seed=args.seed)
    base.refresh()
    identity = base.save(out/"base")
    log("saved",identity=identity)
    del course,base
    release()
    fresh = load_base(out/"base",device=args.device)
    if fresh.identity != identity:
        raise RuntimeError("Wrong generation on reload")
    log("reloaded",identity=identity)
    final = dict(identity=identity,**evaluate(fresh,"test",seed=args.exam_seed,pairs=args.pairs))
    write(out/"after.json",final)
    comparison = dict(parent=before["identity"],child=identity,
                      before=before["summary"],after=final["summary"])
    write(out/"complete.json",comparison)
    log("complete",**comparison)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--text",type=Path,required=True)
    cli.add_argument("--foundation",type=Path,default=Path(".serna/foundation-data-001"))
    cli.add_argument("--baseline",type=Path)
    cli.add_argument("--seconds",type=float,default=1800.)
    cli.add_argument("--pairs",type=int,default=32)
    cli.add_argument("--seed",type=int,default=34817)
    cli.add_argument("--exam-seed",type=int,default=13903)
    cli.add_argument("--groups",type=int,default=4)
    cli.add_argument("--chunk",type=int,default=96)
    cli.add_argument("--sleep-every",type=int,default=128)
    cli.add_argument("--lr",type=float,default=.00005)
    cli.add_argument("--device",default="cuda")
    main(cli.parse_args())
