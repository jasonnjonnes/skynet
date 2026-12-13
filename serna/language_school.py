"""Run a timed English class on a private copy of the regional Serena model."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
from time import monotonic

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .base import load_base
from .custom import REGIONS
from .lesson_study import checksum, set_writer
from .language_school_course import School, encode, panel_digest
from .language_school_exam import evaluate, _generate
from .language_school_writer import Classroom
from .receptive_learning import practice
from .receptive_exam import evaluate as evaluate_conversations
from .studio_regional import RegionalChat
from .sleep_checkpoint import _pack, _unpack
from .uncapped_study import save, fingerprint


def log(label, **info):
    print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),event=label,**info),
                     allow_nan=False), flush=True)


def attend(base, row):
    tok = base.tokenizer
    prefix = (tok.token_to_id("<bos>"),*tok.encode(row.prompt,add_special_tokens=False).ids)
    # No reference, label length or alternatives enter generation.
    with torch.inference_mode():
        return _generate(base,[prefix])[prefix]


def snapshot(out, student, school, progress):
    out.mkdir(exist_ok=False)
    base = student.base
    base.refresh()
    base.metadata["english_school"] = dict(parent=progress["parent"],observations=progress["step"],
                                            tokens=progress["tokens"],method="local_teacher",
                                            receptive_pairs=progress.get("receptive_pairs",0))
    identity = base.save(out/"base")
    tensors = {}
    opt = _pack(student.optimizer.state_dict(),tensors)
    save_file(tensors,out/"optimizer.safetensors")
    save(out/"resume.json",dict(progress=progress,identity=identity,school=school.state(),
                                optimizer=opt,digest=checksum(out/"optimizer.safetensors")))
    # Checkpoints are intentional classroom boundaries. Even the live path
    # discards the brief confidence state and token counts at this point.
    student.reset()
    log("saved",directory=str(out),identity=identity,step=progress["step"])
    return identity


def restore(folder,student,school):
    state = json.loads((folder/"resume.json").read_text())
    file = folder/"optimizer.safetensors"
    if student.base.identity!=state["identity"] or checksum(file)!=state["digest"]:
        raise ValueError("Mismatched classroom save")
    with safe_open(file,framework="pt",device="cpu") as archive:
        student.optimizer.load_state_dict(_unpack(state["optimizer"],archive,"cpu"))
    school.restore(state["school"])
    return state["progress"]


def check(base,school,out,split,tag,n):
    scores = evaluate(base,school.exam[split],max_generate=n)
    save(out/f"{tag}-{split}.json",scores)
    log("exam",stage=tag,panel=split,loss=scores["loss"],accuracy=scores["accuracy"],
        passage_gain=scores["passage_accuracy_gain"],questions=scores["questions"])
    if split == "test":
        turns = evaluate_conversations(RegionalChat(base), split, 8, school.seed)
        save(out/f"{tag}-{split}-conversations.json",turns)
        log("conversations",stage=tag,panel=split,**turns["summary"])
    return scores


def teach_block(student, school, progress, fraction, journal, step_count=16):
    start = progress["step"]
    summary = Counter()
    visits = []
    for i in range(start,start+step_count):
        ex,review = school.next(i,fraction)
        # Explicitly attempt an answer before any corrective teaching.
        # Ordinary reading and dialogue are also trained as continuations.
        quiz = ex.source in ("squad","ropes","lesson") and (review or i%3==0)
        ok = None
        if quiz:
            response = attend(student.base,ex)
            reference = ex.continuation.strip()
            ok = response.strip().casefold()==reference.casefold()
            school.respond(i,ex,review,ok)
            summary["oral"]+=1
            summary["oral_exact"]+=int(ok)
            journal.write(json.dumps(dict(step=i,source=ex.source,topic=ex.topic,
                review=review,generated=response,reference=reference,exact=ok,
                explanation=bool(ex.explanation)))+"\n")
        args = encode(school.tok,ex,student.table.device)
        report,trace = student.lesson(*args,i,response_ok=ok)
        if i==start+step_count-2:
            support = trace
        summary["tokens"]+=report["tokens"]
        summary["nll"]+=report["answer_loss"]*report["answer_tokens"]
        summary["continuation_tokens"]+=report["answer_tokens"]
        summary["token_changes"]+=report["token_changes"]
        summary["projection_changes"]+=sum(report["projection"])
        summary["bank_changes"]+=sum(map(sum,report["groups"]))
        summary["reviewed"]+=int(review)
        visits.append(report)
    journal.flush()
    sleep = student.sleep(support,trace)
    # A separate chat per history, with no state reset inside the history.
    # Replay related turns in addition to general text rehearsal. Older saves
    # have no conversation cursor and begin at the first training pair.
    index = progress.get("receptive_pairs",0)
    conversation = practice(student,index,school.seed)
    progress["receptive_pairs"] = index+1
    visits.extend(conversation["corrections"])
    for row in conversation["corrections"]:
        summary["token_changes"]+=row["token_changes"]
        summary["projection_changes"]+=sum(row["projection"])
        summary["bank_changes"]+=sum(map(sum,row["groups"]))
    progress["conversation_tokens"] = progress.get("conversation_tokens",0) + conversation["tokens"]
    if not all(summary[key] for key in ("token_changes","projection_changes","bank_changes")):
        raise RuntimeError("No measurable native changes")
    for row in visits:
        layer = row["layer"]
        for r,(value,groups) in enumerate(zip(row["projection"],row["groups"],strict=True)):
            progress["projection"][layer][r]+=value
            for g,edits in enumerate(groups):
                progress["groups"][layer][r][g]+=edits
    for k in ("tokens","oral","oral_exact","token_changes","projection_changes","bank_changes","reviewed"):
        progress[k]+=summary[k]
    progress["sleep"]+=1
    progress["step"]+=step_count
    return dict(loss=summary["nll"]/summary["continuation_tokens"],sleep=sleep,
                conversation={k:v for k,v in conversation.items() if k!="corrections"},
                token_changes=summary["token_changes"],projection_changes=summary["projection_changes"],
                bank_changes=summary["bank_changes"],peak=max(r["peak"] for r in visits),
                oral=summary["oral"],correct=summary["oral_exact"])


def new_progress(base):
    depth,groups = len(base.core.blocks),base.core.config.skills
    return dict(step=0,tokens=0,sleep=0,oral=0,oral_exact=0,elapsed=0.,parent=base.identity,
                token_changes=0,projection_changes=0,bank_changes=0,reviewed=0,
                projection=[[0]*len(REGIONS) for _ in range(depth)],
                groups=[[[0]*groups for _ in REGIONS] for _ in range(depth)])


def train(args):
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    log("loading",output=str(out),hours=args.hours)
    base = load_base(args.resume/"base" if args.resume else None,device=args.device)
    if not args.resume:
        set_writer(base,args.archive)
    school = School(base.tokenizer,args.foundation,args.text,args.seed)
    student = Classroom(base)
    progress = restore(args.resume,student,school) if args.resume else new_progress(base)
    panels = {k:panel_digest(v) for k,v in school.exam.items()}
    total = args.hours*3600
    if args.resume and (progress["panels"]!=panels or progress["duration"]!=total):
        raise ValueError("Exam or training duration changed at resume")
    progress.update(panels=panels,duration=total)
    start = progress["elapsed"]
    save(out/"plan.json",dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        panels=panels,initial=base.identity,writer=fingerprint(base.net.writer),
        coverage=base.editor.coverage(),sources=school.corpus.counts,
        protocol="Local text lessons plus paired multi-turn practice. Delayed lexical and memory credit, verifier and action practice in sleep."))
    log("ready",parent=base.identity,writer=fingerprint(base.net.writer),sources=school.corpus.counts)
    # Test is never used for writer, scheduling, early stopping or model selection.
    check(base,school,out,"validation","initial",0)
    check(base,school,out,"test","initial",12)
    log("started",step=progress["step"],seconds=total-start)
    next_checkpoint = (int(start//args.checkpoint)+1)*args.checkpoint
    next_check = (int(start//args.check_every)+1)*args.check_every
    with (out/"teacher.jsonl").open("x") as journal,(out/"metrics.jsonl").open("x") as records:
        while progress["elapsed"]<total:
            t=monotonic()
            stats = teach_block(student,school,progress,progress["elapsed"]/total,journal)
            elapsed = progress["elapsed"] = progress["elapsed"]+monotonic()-t
            step = progress["step"]
            stats.update(step=step,elapsed=elapsed,tokens=progress["tokens"],
                         remaining=max(total-elapsed,0.),phase=min(4,1+int(elapsed*4/total)))
            records.write(json.dumps(stats,allow_nan=False)+"\n")
            records.flush()
            if step<=64 or step%128==0:
                log("trained",**stats)
            if step==16 or step%1024==0:
                log("coverage",layers=sum(bool(sum(r)) for r in progress["projection"]),
                    active_groups=sum(v>0 for block in progress["groups"] for r in block for v in r),
                    regions={k:sum(sum(b[i]) for b in progress["groups"]) for i,k in enumerate(REGIONS)},
                    peak_gpu_gb=torch.cuda.max_memory_allocated()/1.e9 if args.device=="cuda" else None)
            if elapsed>=total:
                break
            if step==256 or elapsed>=next_check:
                check(base,school,out,"validation",f"step-{step}",2)
                if elapsed>=next_check:
                    next_check+=args.check_every
            if elapsed>=next_checkpoint and total-elapsed>60:
                snapshot(out/f"checkpoint-{step}",student,school,progress)
                next_checkpoint+=args.checkpoint
    endpoint = snapshot(out/"final",student,school,progress)
    save(out/"training.json",dict(**progress,sources=school.shown,endpoint=endpoint))
    return endpoint,school


def main(args):
    if any(not math.isfinite(x) or x<=0 for x in (args.hours,args.checkpoint,args.check_every)):
        raise ValueError("Positive finite times required")
    torch.set_num_threads(3)
    endpoint,school = train(args)
    gc.collect()
    if args.device=="cuda":
        torch.cuda.empty_cache()
    # A verified reload is the only final exam path. Session tensors and
    # teacher responses are unavailable to the read-only examiner.
    reloaded = load_base(args.output/"final"/"base",device=args.device)
    if endpoint!=reloaded.identity:
        raise ValueError("Different generation reloaded")
    check(reloaded,school,args.output,"validation","reloaded",0)
    final = check(reloaded,school,args.output,"test","reloaded",12)
    first = json.loads((args.output/"initial-test.json").read_text())
    delta = {k:final[k]-first[k] for k in ("loss","accuracy","passage_accuracy_gain","passage_loss_gain")}
    save(args.output/"complete.json",dict(identity=endpoint,delta=delta))
    log("complete",identity=endpoint,delta=delta)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--archive",type=Path,required=True)
    cli.add_argument("--resume",type=Path)
    cli.add_argument("--foundation",type=Path,default=Path(".serna/foundation-data-001"))
    cli.add_argument("--text",type=Path,required=True)
    cli.add_argument("--seed",type=int,default=742921)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--hours",type=float,default=2.)
    cli.add_argument("--checkpoint",type=float,default=2400.)
    cli.add_argument("--check-every",type=float,default=1200.)
    main(cli.parse_args())
