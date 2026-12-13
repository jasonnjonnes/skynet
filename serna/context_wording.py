"""Test the trained rule on new expressions. Never pool question counts as independent paraphrases."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from .context_trial import LENGTH, STREAMS, TRAIN, get, dump
from .context_policy import contrast, projection, select, text_features
from .context_phrases import PHRASES
from .feedback_trial import grade
from .span_memory import load_source


def rewrite(text, positive, negative):
    # Re-express the same two events without consulting their reliability.
    for color in ("red","blue"):
        for original, replacement in (("on",positive),("off",negative)):
            text=text.replace(f"The {color} lamp is {original}.", replacement.format(color=color))
    return text


def directions(pairs, mode, vocabulary, tok, vectors):
    raw = text_features(pairs,mode,vocabulary,tok,vectors)
    return contrast(raw).view(STREAMS,-1,raw.size(-1))


def decisions(weights, verbs, direction):
    # Same policy as select(), with one batched multiplication on the fixed weights.
    return ((verbs @ weights * direction).sum(-1)<0).long()


@torch.inference_mode()
def predict(root, cache_path):
    cache,tok=load_source(cache_path,"cpu")
    cues=get(root,"cues")["same"]
    practice=[pair for i,pair in enumerate(cues) if i%LENGTH<TRAIN]
    vocabulary={c for pair in practice for c in pair}
    held=[pair for i,pair in enumerate(cues) if i%LENGTH>=TRAIN]
    panels={name:[[rewrite(c,on,off) for c in pair] for pair in held]
            for name,_,on,off in PHRASES}
    states=load_file(root/"critics.safetensors")
    verbs={name.split("-")[0]:v.unflatten(0,(STREAMS,LENGTH))
           for name,v in load_file(root/"activity.safetensors").items()}
    results={}
    table=projection(cache)
    for mode in ("binding","pair"):
        results[mode]={}
        for name,pairs in panels.items():
            direction=directions(pairs,mode,vocabulary,tok,table)
            results[mode][name]={s:decisions(states[s+"-"+mode+"-matrix"],v[:,TRAIN:],direction).tolist()
                                 for s,v in verbs.items()}

    # Refit only the random feature control from the same logged practice outcomes.
    # No held-out label or answer file is opened by this stage.
    outcomes=load_file(root/"reward-table.safetensors")["7"]
    def feedback(t,act):
        return outcomes[torch.arange(STREAMS),t,act]
    control={k:[] for k in panels}
    unique=sorted(set(tuple(p) for p in held))
    indices=torch.tensor([unique.index(tuple(row)) for row in held])
    for seed in range(32):
        table=torch.randn(table.shape,generator=torch.Generator().manual_seed(7100+seed))
        z=directions(practice,"random",vocabulary,tok,table)
        _,weights=select(z,verbs["7"][:,:TRAIN],reward=feedback)
        scores=verbs["7"][:,TRAIN:] @ weights
        for name,_,on,off in PHRASES:
            pairs=[[rewrite(c,on,off) for c in pair] for pair in unique]
            direction=contrast(text_features(pairs,"random",vocabulary,tok,table))[indices].view_as(scores)
            choice=((scores*direction).sum(-1)<0).long()
            control[name].append(choice.flatten())
    dump(root/"phrase-choices.json",results)
    dump(root/"random-choices.json",{k:torch.stack(v).tolist() for k,v in control.items()})


def score(root):
    choices=get(root,"phrase-choices")
    controls=get(root,"random-choices")
    keys=get(root,"test-key")
    pred=get(root,"test-answers")
    winner=torch.tensor([r["winner"] for r in get(root,"audit") if r["phase"]=="test"])
    report={}
    for name,group,on,off in PHRASES:
        row={"on":on,"off":off}
        for mode,decisions_by_phrase in choices.items():
            acc=[]
            for seed, streams in decisions_by_phrase[name].items():
                responses=pred[seed]
                selected=torch.tensor(streams).flatten().tolist()
                acc.extend(sum(grade(pair[a],label))/6 for a,pair,label in zip(selected,responses,keys,strict=True))
            row[mode]=sum(acc)/len(acc)
        row["random_selection"]=float((torch.tensor(controls[name])==winner).float().mean())
        report.setdefault(group,{})[name]=row
    for group,results in report.items():
        print(group,len(results),{k:round(sum(r[k] for r in results.values())/len(results),4)
                                  for k in ("binding","pair","random_selection")})
    dump(root/"phrase-results.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["predict","score"])
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--cache",type=Path)
    args=p.parse_args()
    torch.set_num_threads(3)
    if args.stage=="predict":
        predict(args.store,args.cache)
    else:
        score(args.store)
