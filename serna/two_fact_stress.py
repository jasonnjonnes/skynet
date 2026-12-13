"""Freeze the gate and check missing premises and growing numbers of distractors."""
import argparse
import json
import random
from pathlib import Path

import torch
from safetensors.torch import load_file

from .adaptive_facts import HaltAdapter, run_batch
from .memory_challenge import BLIND_NAMES, REAL_PLACES
from .two_fact import encode, from_file, score, texts
from .two_fact_data import COLORS, episodes
from .two_fact_loop import frozen_parts


def stress_cases(n=64, seed=741847):
    test = episodes(n, seed, split="standard")
    rng = random.Random(seed+1)
    cases = {k:[] for k in ("original","no_owner","no_parking","extra_3","extra_6")}
    for row in test:
        def absent(pool, texts, count):
            words = set(" ".join(texts).replace(".","").replace("?","").split())
            return rng.sample([w for w in pool if w not in words],count)
        colors = absent(COLORS, row.questions,6)
        people = absent(BLIND_NAMES, row.ownership,6)
        places = absent(REAL_PLACES, row.parking,6)
        cases["original"].append(row.ownership+row.parking)
        cases["no_owner"].append(row.parking)
        cases["no_parking"].append(row.ownership)
        for num in (3,6):
            facts = list(row.ownership+row.parking)
            for i in range(num):
                facts.extend((f"{people[i]} owns the {colors[i]} car.",
                              f"{people[i]} parked their car at the {places[i]}."))
            rng.shuffle(facts)
            cases[f"extra_{num}"].append(tuple(facts))
    return test,cases


@torch.no_grad()
def run(args):
    torch.set_num_threads(3)
    parts = frozen_parts(args)
    cache,tok = parts[:2]
    test,cases = stress_cases()
    results = {}
    for seed in (7,19,41):
        net = from_file(cache,tok,args.adaptive/f"mixed-{seed}.safetensors",args.device)
        head = HaltAdapter().to(args.device)
        head.load_state_dict(load_file(args.adaptive/f"gate-{seed}.safetensors",device=args.device))
        head.eval()
        outcomes = {}
        for name, batch in cases.items():
            events = encode(tok,[s for facts in batch for s in facts],args.device).view(len(test),len(batch[0]),-1)
            memory = net.write(events)
            guesses = []
            for i in range(0,len(test),4):
                _, prediction, _, _ = run_batch(parts,net,memory[i:i+4],texts(test[i:i+4],"questions"),head)
                guesses.extend(prediction)
            labels = ["unknown"]*len(guesses) if name.startswith("no_") else texts(test,"answers")
            summary = score(guesses,labels)
            summary["errors"] = [g for g,y in zip(guesses,labels) if g!=y][:5]
            outcomes[name] = summary
        print(seed,{k:(v["exact"],v["complete"]) for k,v in outcomes.items()},flush=True)
        results[seed] = outcomes
    with args.output.open("x") as f:
        json.dump(results,f,indent=2)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache","adaptive","bridge","drafts","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--device",default="cuda",choices=["cuda","cpu"])
    run(p.parse_args())
