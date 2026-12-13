"""Matched live regional recall trial with independent generation and ranking."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from hashlib import sha256
import argparse
import json

import torch

from . import receptive_data, relation_holdout
from .base import load_base
from .custom import Action
from .receptive_exam import score
from .studio_regional import RegionalChat


def summary(rows, complementary):
    result = {"histories":len(rows),"actions":dict(Counter(r["action"] for r in rows))}
    for label in ("regional","recall"):
        values = [row[label] for row in rows]
        info = {"replies":sum(bool(r["reply"]) for r in values)}
        for key in ("ranked","exact","voluntary"):
            flags = [v[key] for v in values]
            info[key] = sum(flags)
            for width,name in ((2,"pairs"),(4,"sets")):
                if width==4 and not complementary:
                    continue
                if len(flags)%width:
                    raise ValueError("Incomplete comparison")
                info[key+"_"+name] = sum(all(flags[i:i+width]) for i in range(0,len(flags),width))
        result[label]=info
    return result


@torch.no_grad()
def compare(chat, step, state, edits, episode):
    action = Action(int(step.action))
    result = dict(facts=episode.facts,question=episode.question,answer=episode.answer,
                  foil=episode.foil,topic=episode.topic,action=action.name)
    # Generate without answer strings first. Only the readout switches.
    for use, label in ((False,"regional"),(True,"recall")):
        guess,_ = chat.respond(step,replace(state),edits,max_tokens=12,probe=True,use_recall=use)
        if action in (Action.SPEAK,Action.ASK):
            reply = guess
        elif action==Action.REFLECT:
            reply,_ = chat.respond(step,replace(state),edits,max_tokens=12,use_recall=use)
        else:
            reply = ""
        result[label] = dict(guess=guess,reply=reply,exact=guess==episode.answer,
                             voluntary=reply==episode.answer)
    for use,label in ((False,"regional"),(True,"recall")):
        good,bad = score(chat,step,state,episode.question,episode.answer,episode.foil,use_recall=use)
        result[label].update(correct_score=good,other_score=bad,ranked=good>bad)
    return result


def panel(name,seed):
    source = relation_holdout if name=="independent" else receptive_data
    episodes = []
    for i in range(32):
        left,right = source.pair("test",i,seed)
        if (left.question!=right.question or left.answer!=right.foil or left.foil!=right.answer
                or not left.facts[0] or left.facts==right.facts):
            raise ValueError("Unmatched pair")
        if name=="independent" and i%2:
            for prev,curr in zip(episodes[-2:],(left,right)):
                if prev.facts!=curr.facts or prev.answer!=curr.foil or prev.question==curr.question:
                    raise ValueError("Non-complementary question")
        episodes.extend((left,right))
    return episodes


def audit(episodes,lessons,tokenizer):
    seen=set()
    firsts=set()
    questions=set()
    for line in lessons.read_text(encoding="utf8").splitlines():
        texts,_=json.loads(line)
        seen.add(tuple(texts))
        firsts.update(texts[:-1])
        questions.add(texts[-1])
    overlaps = sum((*e.facts,e.question) in seen for e in episodes)
    if overlaps:
        raise ValueError("Training example repeated in the test")
    for i in range(0,len(episodes),2):
        a,b=(tokenizer.encode(e.facts[0],add_special_tokens=False).ids for e in episodes[i:i+2])
        if a==b or Counter(a)!=Counter(b):
            raise ValueError("Unmatched tokenization")
    return dict(repeated_episodes=overlaps,known_openings=sum(e.facts[0] in firsts for e in episodes),
                known_questions=sum(e.question in questions for e in episodes),
                unique_histories=len(set((*e.facts,e.question) for e in episodes)))


@torch.no_grad()
def evaluate(chat, name, seed, out, lessons):
    episodes = panel(name,seed)
    checks = audit(episodes,lessons,chat.tokenizer)
    print(name,checks,flush=True)
    independent = name=="independent"
    rows=[]
    saved={}
    with (out/(name+".jsonl")).open("x",encoding="utf8") as f:
        for index,ep in enumerate(episodes):
            # Fresh histories, sharing just the immutable pre-question snapshot
            # between complementary questions. No state survives a scene.
            if index%4==0:
                saved.clear()
            if ep.facts in saved:
                state = chat.restore(saved[ep.facts])
            else:
                state=None
                for observation in ep.facts:
                    _,state=chat.listen(observation,state)
                if independent:
                    saved[ep.facts]=chat.snapshot(state)
            step,state,edits = chat._listen(ep.question,state)
            row=compare(chat,step,state,edits,ep)
            rows.append(row)
            f.write(json.dumps(row,allow_nan=False)+"\n")
            if len(rows)%8==0:
                f.flush()
                print(name,len(rows),flush=True)
    return dict(audit=checks,**summary(rows,independent))


def run(args):
    torch.set_num_threads(3)
    torch.manual_seed(74163)
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    weights=args.fit/"recall.safetensors"
    model=load_base(args.base,device=args.device)
    chat=RegionalChat(model,recall=weights)
    report=dict(parent=model.identity,head=sha256(weights.read_bytes()).hexdigest(),
                independent_seed=41703,previous_seed=13903)
    print("loaded",report,flush=True)
    for name in ("independent","previous"):
        report[name]=evaluate(chat,name,report[name+"_seed"],out,args.fit/"lessons.jsonl")
        print(name, report[name],flush=True)
        (out/(name+".json")).write_text(json.dumps(report[name],indent=2))
    (out/"complete.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--fit",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--device",default="cuda")
    run(cli.parse_args())
