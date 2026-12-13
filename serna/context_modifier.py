"""Fresh matched-budget follow-up. Transfer of a learned modifier to other activities."""
import argparse
from pathlib import Path
import random

import torch

from safetensors.torch import load_file
from .context_policy import contrast, coordinates, lexical, projection, select, text_features
from .context_trial import LENGTH, STREAMS, TRAIN, dump, get, grade
from .context_wording import decisions, rewrite
from .feedback_trial import ALT
from .learning_curve import ACTIVITIES, save_new
from .span_memory import load_source

MARKERS = ("now","still","not","no longer","daxon","merlo","zivak","bengo")


def modify(pair,marker,reverse,mode):
    def phrase(status):
        if mode=="label":
            return "A label reads '"+marker+"'. The {color} lamp is "+status+"."
        if mode=="scope":
            return "It is "+marker+" true that the {color} lamp is "+status+"."
        return "The {color} lamp is "+marker+" "+status+"."
    status = ["off","on"] if reverse and mode!="label" else ["on","off"]
    return [rewrite(c,*map(phrase,status)) for c in pair]


def partition(root):
    # Stimulus generation only. The policy receives the descriptions and
    # extracted activity features, never a marker's assigned semantics.
    rng=random.Random(713028)
    cues=get(root,"cues")["same"]
    examples=get(root,"examples")
    design=[]
    for s in range(STREAMS):
        actions=list(ACTIVITIES if s%2==0 else ALT)
        rng.shuffle(actions)
        invert=[False,False,True,True]+rng.sample([False,False,True,True],4)
        slots={v:[] for v in actions}
        evals={v:[] for v in actions}
        for i in range(LENGTH):
            pos=s*LENGTH+i
            v=next(x for x in actions if any(" "+x+" " in line for line in examples[pos][0]))
            (slots if i<TRAIN else evals)[v].append(i)
        plain,lessons=[],[]
        for i,verb in enumerate(actions):
            plain.extend(slots[verb][:4])
            markers=rng.sample(range(i%2,8,2),4)
            for step,j in zip(slots[verb][4:],markers,strict=True):
                lessons.append([step,modify(cues[s*LENGTH+step],MARKERS[j],invert[j],"train")])
        rng.shuffle(plain)
        rng.shuffle(lessons)
        exams={}
        for j,m in enumerate(MARKERS):
            unseen=actions[1-j%2::2]
            ids=[step for v in unseen for step in evals[v]]
            exams[m]=[[step-TRAIN,modify(cues[s*LENGTH+step],m,invert[j],"scope"),
                       modify(cues[s*LENGTH+step],m,invert[j],"label")] for step in ids]
        design.append((plain,lessons,exams))
    dump(root/"modifier-practice.json",[d[:2] for d in design])
    dump(root/"modifier-exam.json",[d[2] for d in design])


def bag(pairs,vocab):
    return torch.stack([coordinates(text,"bag",vocab) for pair in pairs for text in pair]).view(
        STREAMS,-1,2,len(vocab)).mean(2)


def directions(pairs,tok,projection_table):
    return contrast(text_features(pairs,"binding",None,tok,projection_table)).view(STREAMS,-1,768)


def practice(root,tok,projected):
    schedule=get(root,"modifier-practice")
    cues=get(root,"cues")["same"]
    plain=torch.tensor([row[0] for row in schedule])
    lesson=torch.tensor([[i for i,_ in row[1]] for row in schedule])
    p=[cues[s*LENGTH+i] for s,row in enumerate(schedule) for i in row[0]]
    q=[pair for _,trials in schedule for _,pair in trials]
    vocab=sorted({item for pair in p+q for c in pair for item in lexical(c,"bag")})
    dump(root/"modifier-words.json",vocab)
    center=bag(p,vocab).mean(1,keepdim=True)
    changes=bag(q,vocab)-center
    z0,z1=directions(p,tok,projected),directions(q,tok,projected)
    rewards=load_file(root/"reward-table.safetensors")
    results={"center":center}
    b=torch.arange(STREAMS)
    for tag,x in load_file(root/"activity.safetensors").items():
        seed=tag.split("-")[0]
        v=x.unflatten(0,(STREAMS,LENGTH))
        def reward(t,action):
            return rewards[seed][b,plain[:,t],action]
        _,w=select(z0,v[b[:,None],plain],reward=reward)
        base=decisions(w,v[b[:,None],lesson],z1)
        # Learn to preserve or reverse the initial ranking from the shared
        # words in both reports. This update is a deliberately simple control.
        correction=torch.zeros(STREAMS,len(vocab))
        for t in range(lesson.size(1)):
            features=changes[:,t]
            trust=1+(features*correction).sum(1)
            oppose=(trust<0).long()
            chosen=base[:,t]^oppose
            r=rewards[seed][b,lesson[:,t],chosen]
            residual=(2*r-1)*(1-2*oppose)-trust
            correction+=.65*features*(residual/features.square().sum(1).clamp_min(1))[:,None]
        results[seed+"-base"]=w
        results[seed+"-correction"]=correction
    save_new(root,"modifier-policy",results)


def test(root,tok,projected):
    plan=get(root,"modifier-exam")
    vocab=[tuple(k) for k in get(root,"modifier-words")]
    policy=load_file(root/"modifier-policy.safetensors")
    acts=load_file(root/"activity.safetensors")
    results={}
    for m in MARKERS:
        idx=torch.tensor([[i for i,_,_ in row[m]] for row in plan])
        results[m]={}
        for j,key in ((1,"scope"),(2,"label")):
            pairs=[entry[j] for row in plan for entry in row[m]]
            z=directions(pairs,tok,projected)
            changes=bag(pairs,vocab)-policy["center"]
            results[m][key]={}
            for tag,x in acts.items():
                seed=tag.split("-")[0]
                v=x.unflatten(0,(STREAMS,LENGTH))[:,TRAIN:]
                base=decisions(policy[seed+"-base"],v[torch.arange(STREAMS)[:,None],idx],z)
                trust=1+(changes*policy[seed+"-correction"][:,None]).sum(2)
                results[m][key][seed]=torch.stack((base,base^(trust<0).long()),dim=2).tolist()
    dump(root/"modifier-choices.json",results)


def score(root):
    choices=get(root,"modifier-choices")
    answers,labels=get(root,"test-answers"),get(root,"test-key")
    plan=get(root,"modifier-exam")
    summary={}
    for m,panels in choices.items():
        summary[m]={}
        for k,arms in panels.items():
            rates=[]
            for seed,holds in arms.items():
                for s,trials in enumerate(holds):
                    for turn,actions in enumerate(trials):
                        pos=s*(LENGTH-TRAIN)+plan[s][m][turn][0]
                        rates.append([sum(grade(answers[seed][pos][a],labels[pos]))/6 for a in actions])
            summary[m][k]=torch.tensor(rates).mean(0).tolist()
        print(m,summary[m],flush=True)
    dump(root/"modifier-results.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","practice","test","score"])
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--cache",type=Path)
    a=p.parse_args()
    torch.set_num_threads(3)
    with torch.inference_mode():
        if a.stage=="prepare":
            partition(a.store)
        elif a.stage=="score":
            score(a.store)
        else:
            cache,tok=load_source(a.cache,"cpu")
            (practice if a.stage=="practice" else test)(a.store,tok,projection(cache))
