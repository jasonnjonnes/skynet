"""Exploratory text analogies. Only the evaluator sees the two scoring words."""
from dataclasses import replace
import json
from pathlib import Path
import torch

from .custom import Event
from .language import _precision
from .pathway_exam import _arm
from .studio_regional import RegionalChat


# In every pair the first prompt has the first gold word. The model sees each
# natural prefix alone in a fresh session. There are no answer choices in it.
LESSONS = (
    ("Pay for each hour is fixed. Work more hours and total pay goes up. "
     "Work fewer hours and total pay goes down.", (" up"," down"), (
        ("If a worker puts in extra hours, the total wages go",
         "If a worker cuts hours, the total wages go"),
        ("At constant speed, if travel time doubles, the distance covered goes",
         "At constant speed, if travel time halves, the distance covered goes"),
        ("With the same density, if volume increases, the mass goes",
         "With the same density, if volume decreases, the mass goes"),
        ("At a fixed data rate, if a video runs longer, its file size goes",
         "At a fixed data rate, if a video runs for less time, its file size goes"))),
    ("A fixed amount of water is shared equally. When fewer people share it, "
     "each share goes up. With more people, each share goes down.", (" up"," down"), (
        ("If fewer guests split one jug evenly, the amount per guest goes",
         "If more guests split one jug evenly, the amount per guest goes"),
        ("For a fixed journey, if speed falls, the time needed goes",
         "For a fixed journey, if speed rises, the time needed goes"),
        ("For the same ideal gas at constant temperature, if volume falls, pressure goes",
         "For the same ideal gas at constant temperature, if volume rises, pressure goes"),
        ("For a fixed file size, if bandwidth falls, download time goes",
         "For a fixed file size, if bandwidth rises, download time goes"))),
    ("A pump needs two keys together. With both keys turned it is on. "
     "With just one key turned it is off.", (" on"," off"), (
        ("Both required keys are turned, so the pump is",
         "Only one of the required keys is turned, so the pump is"),
        ("Two switches in series feed a lamp. Both are closed. The lamp is",
         "Two switches in series feed a lamp. One is open. The lamp is"),
        ("An AND gate receives two high inputs. Its output is",
         "An AND gate receives one high and one low input. Its output is"),
        ("A machine requires fuel and air. Both are present and it starts. The motor is",
         "A machine requires fuel and air. The fuel is missing. The motor is"))),
    ("Either of two buttons can power a bell. With just one pressed it is on. "
     "When neither is pressed it is off.", (" on"," off"), (
        ("One of two independent buttons is pressed, so the bell is",
         "Neither independent button is pressed, so the bell is"),
        ("Two switches in parallel feed a lamp. One is closed. The lamp is",
         "Two switches in parallel feed a lamp. Both are open. The lamp is"),
        ("An OR gate receives one high and one low input. Its output is",
         "An OR gate receives two low inputs. Its output is"),
        ("A radio can use either mains or battery power. Its battery alone powers it. It is",
         "A radio can use either mains or battery power. Neither is available. It is"))),
)


def _scores(chat, prompt, paths):
    model = chat.model
    ids = chat.tokenizer.encode(prompt,add_special_tokens=False).ids
    tokens = torch.tensor([[chat.bos,*ids]],device=chat.device)
    state = model.initial_state(1)
    if paths is not None:
        state = replace(state,pathways=paths.clone())
    events = torch.full((1,),Event.SPEECH,device=chat.device)
    with _precision(chat.device):
        step = model.observe(tokens,events,state,update_memory=False)
        logits = model.speech_logits(step.hidden[:,-1],chat.system.vocabulary)
    return logits[0].float().cpu()


@torch.no_grad()
def run(base, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    base._check()
    versions = [(t,t._version) for m in (base.core,base.net)
                for t in (*m.parameters(),*m.buffers())]
    records = []
    for connected in (False,True):
        with _arm(base,connected,False):
            chat = RegionalChat(base)
            source = []
            for message,_,_ in LESSONS:
                _,live = chat.complete(message,None,max_tokens=0)
                source.append(getattr(live.native,"pathways",None))
            for i,(_,words,pairs) in enumerate(LESSONS):
                links = ({"reset":None,"matched":source[i],"opposite":source[i^1]}
                         if connected else {"base":None})
                for j,pair in enumerate(pairs):
                    for answer,prompt in enumerate(pair):
                        raw = {k:_scores(chat,prompt,p) for k,p in links.items()}
                        # Score the full vocabulary and a balanced forced choice.
                        # Never feed either possible completion to the model.
                        ids = [chat.tokenizer.encode(w,add_special_tokens=False).ids for w in words]
                        if any(len(x)!=1 for x in ids):
                            raise ValueError("This probe requires single-token alternatives")
                        gold,other = ids[answer][0],ids[1-answer][0]
                        if not connected:
                            records.append(dict(lesson=i,source_check=j==0,prompt=prompt,
                                                gold=words[answer],scores={}))
                        row = records[8*i+2*j+answer]
                        for name,scores in raw.items():
                            row["scores"][name] = dict(
                                margin=float(scores[gold]-scores[other]),
                                predicted=int(scores.argmax()),top1=bool(scores.argmax()==gold),
                                logp=float(scores.log_softmax(-1)[gold]))
    base._check()
    if any(t._version!=v for t,v in versions):
        raise RuntimeError("Text probe changed model weights or buffers")
    report = dict(identity=base.identity,rows=records,summary={},
                  path_nonzero=[int(p.count_nonzero()) for p in source])
    for label,check in (("source",True),("cross",False)):
        rows = [r for r in records if r["source_check"]==check]
        report["summary"][label] = summary = {}
        for name in ("base","reset","matched","opposite"):
            scores = [r["scores"][name] for r in rows]
            summary[name] = dict(total=len(rows),top1=sum(s["top1"] for s in scores),
                preferred=sum(s["margin"]>0 for s in scores),
                ties=sum(s["margin"]==0 for s in scores),
                both=sum(a["margin"]>0 and b["margin"]>0 for a,b in zip(scores[::2],scores[1::2])),
                mean_margin=sum(s["margin"] for s in scores)/len(rows))
    with output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print("Text",report["summary"],flush=True)
    return report
