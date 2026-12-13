"""Fresh raw text transfer check. Every question switch requires a choice switch."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import random

import torch

from .context_trial import dump
from .neural_scope import SEEDS
from .online_association import OnlineAssociation
from .retention_probe import load_models
from .scope_experience import index, observe_bank
from .transfer_memory import words


def challenges():
    rng = random.Random(633831)
    panels = {}
    # No subject, state, noun, location or grammatical markers are supplied
    # to a reader. These fields exist only in the stimulus generator.
    for form in ("device","distance","linked","location","new_states"):
        rows, keys = [], []
        for i,flip,positive in product(range(4),range(2),range(2)):
            names = [("upper","lower"),("east","west"),("front","rear"),("small","large")][i]
            places = [("den","shed"),("garage","studio"),("attic","cellar"),("lobby","office")][i]
            device = ("fan","heater","radio","screen")[i]
            if form=="new_states":
                device = ("door","gate","box","cabinet")[i]
                word = ("closed","open")[positive]
            else:
                word = ("off","on")[positive]
            query = places if form=="location" else names
            def body(negated):
                state = [("not " if j==negated else "")+word for j in range(2)]
                names_at = [f"The {n} {device}" for n in names]
                if form in ("linked","location"):
                    intro = " ".join(f"{names_at[j]} is in the {places[j]}." for j in (0,1))
                    tail = " ".join(f"The one in the {places[j]} is {state[j]}." for j in (flip,1-flip))
                    return intro+" "+tail
                gap = " that we checked earlier in the afternoon" if form=="distance" else ""
                return " ".join(f"{names_at[j]}{gap} is {state[j]}." for j in (flip,1-flip))
            order = rng.randrange(2)
            a,b = body(order),body(1-order)
            if Counter(words(a))!=Counter(words(b)):
                raise ValueError("Mismatched pair")
            for target in (0,1):
                rows.append((query[target],a,b))
                keys.append(int(bool(positive)==(target==order)))
        panels[form] = (rows,keys)
    # The learner gets a single chosen-side score in each independent run.
    # Either first-side outcome and either polarity must work.
    for name,noun,lo,hi in (("lamp","lamp","off","on"),("door","door","closed","open")):
        rows, keys = [], []
        for positive,order in product(range(2),repeat=2):
            word = (lo,hi)[positive]
            a,b = (f"The red {noun} is not {word}. The blue {noun} is {word}.",
                   f"The red {noun} is {word}. The blue {noun} is not {word}.")
            rows.append(("red",b if order else a,a if order else b))
            keys.append(positive^order)
        panels["support_"+name] = (rows,keys)
    return panels


@torch.no_grad()
def run(args):
    panels = challenges()
    texts, refs = index({name:rows for name,(rows,_) in panels.items()})
    model,_,tok = load_models(args)
    # This bank lives only during the current forward evaluation. No prior
    # activity features, lamp answer bank, or test keys enter the model.
    bank = observe_bank(model,tok,texts)
    hidden,mask = bank["native"],bank["mask"]
    report = {}
    for seed in SEEDS:
        head = OnlineAssociation.from_run(args.store,seed)
        for support in ("lamp","door"):
            inputs = refs["support_"+support]
            for i,expected in enumerate(panels["support_"+support][1]):
                head.evidence.zero_()
                head.precision.fill_(.01)
                side,score = head(hidden,mask,inputs[i:i+1])
                head.feedback(score.item(),side.item(),int(side.item()==expected))
                for form,(rows,keys) in panels.items():
                    if form.startswith("support_"):
                        continue
                    for mode in ("full","muted"):
                        choice,_ = head(hidden,mask,refs[form],muted=mode=="muted")
                        hits = choice.eq(torch.tensor(keys))
                        report.setdefault(support+"/"+form+"/"+mode,[]).append(
                            [hits.float().mean().item(),hits.view(-1,2).all(1).float().mean().item()])
    for key,stats in report.items():
        print(key,"accuracy / both questions",torch.tensor(stats).mean(0).tolist(),flush=True)
    dump(args.store/"live.json",report)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("store","cache","adaptive"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--base",type=Path,default=Path(".serna/serena-regional"))
    torch.set_num_threads(3)
    run(p.parse_args())
