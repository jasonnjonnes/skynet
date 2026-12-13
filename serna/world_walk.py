"""A no-reset interactive test. Writers take actions without access to world tables."""
import argparse
import json
from pathlib import Path
import random

import torch
from safetensors.torch import load_file

from .latent_world import ACTIONS, SIZE, TEST_FAMILIES, World
from .world_exam import hit, transplant
from .world_memory import Memory, bind, learn, imagine
from .world_queries import queries, truth, lookup
from .world_sleep import SEEDS, CYCLES
from .retention_probe import dump


BUDGETS = (0,6,12,18,30,48)
N_PER_FAMILY = 32
WALK_SEED = 184751478


def scenarios(root,sensor,*,fresh=False):
    used = set()
    for path in [root/"guard-worlds.json",root/"test-worlds.json"]+[root/f"train-worlds-{s}.json" for s in SEEDS]:
        used.update(World(f,s).signature() for f,s in json.loads(path.read_text()))
    if fresh:
        old = json.loads((root/"walk-log.json").read_text())["specs"]
        used.update(World(f,s).signature() for f,s in old)
        for path in [root/"repeat-guard.json"]+[root/f"repeat-train-{s}.json" for s in SEEDS]:
            used.update(World(f,s).signature() for f,s in json.loads(path.read_text()))
    rng = random.Random(WALK_SEED+4099 if fresh else WALK_SEED)
    bank = sensor["native_test_state"]
    verbs = sensor["native_test_action"]
    specs,states,actions,starts = [],[],[],[]
    for _ in range(N_PER_FAMILY):
        for family in TEST_FAMILIES:
            while True:
                seed = rng.randrange(2**61)
                signature = World(family,seed).signature()
                if signature not in used:
                    break
            used.add(signature)
            specs.append((family,seed))
            states.append(rng.sample(range(len(bank)),SIZE))
            actions.append(rng.sample(range(len(verbs)),ACTIONS))
            starts.append(rng.randrange(SIZE))
    return specs,bank[states],verbs[actions],torch.tensor(starts)


def advance(worlds, chosen):
    return torch.tensor([w.step(a) for w,a in zip(worlds,chosen.tolist(),strict=True)])


def play(writer,worlds,states,actions,starts,policy):
    """Only reset/step calls. Scoring occurs after every decision has been saved."""
    memory = Memory.empty(states)
    batch = torch.arange(len(states))
    rng = torch.Generator().manual_seed(WALK_SEED+1)
    current = torch.tensor([w.reset(i) for w,i in zip(worlds,starts.tolist(),strict=True)])
    traces = []
    history = {0:memory}
    for t in range(1,max(BUDGETS)+1):
        x = states[batch,current]
        _,p,_ = imagine(memory,states,x[:,None,:].expand(-1,ACTIONS,-1),actions[:,:,None,:])
        noise = torch.rand((len(worlds),ACTIONS),generator=rng)
        if policy=="curious":
            entropy = -(p*p.clamp_min(1e-9).log()).sum(-1)
            choice = (entropy+1e-5*noise).argmax(-1)
        elif policy=="random":
            choice = noise.argmax(-1)
        else:
            raise ValueError("Unknown exploration policy")
        prediction = p[batch,choice]
        destination = advance(worlds,choice)
        # Observation only after the choice. No resets or target hints.
        traces.append((current,choice,destination,prediction))
        memory = learn(writer,memory,bind(x,actions[batch,choice]),states[batch,destination])
        current = destination
        if t in BUDGETS:
            history[t] = memory
    return traces,history


def score(specs, states, actions, traces, memories):
    table = torch.tensor([World(f,s).signature() for f,s in specs])
    seen = torch.zeros_like(table,dtype=torch.bool)
    rows = torch.arange(len(states))
    scores = []
    for t in range(max(BUDGETS)+1):
        if t:
            current,action,destination,_ = traces[t-1]
            index = current*ACTIONS+action
            if not torch.equal(table[rows,index],destination):
                raise RuntimeError("Inconsistent live trajectory")
            seen[rows,index] = True
        if t not in BUDGETS:
            continue
        summary = [seen.sum(1).float()]
        for length in (3,4):
            start,path = queries(length,"cpu")
            _,pred,_ = imagine(memories[t],states,states[:,start],actions[:,path])
            target,covered = truth(table,seen,start,path)
            oracle = lookup(table,seen,start,path)
            summary.extend((hit(pred,target).mean(1),covered.float().mean(1),hit(oracle,target).mean(1)))
        scores.append(torch.stack(summary,1))
    values = torch.stack(scores,1)
    return torch.stack([values[:,:,0], (values[:,:,1]+values[:,:,4])/2,
                        (values[:,:,2]+values[:,:,5])/2,(values[:,:,3]+values[:,:,6])/2],2)


@torch.inference_mode()
def run(root):
    sensor = load_file(root/"sensor.safetensors")
    specs,states,actions,starts = scenarios(root,sensor)
    summaries,logs = {},{}
    for policy in ("random","curious"):
        results = []
        for seed in SEEDS:
            writer = transplant(root,seed,len(CYCLES),"cpu")
            worlds = [World(f,s) for f,s in specs]
            traces,memories = play(writer,worlds,states,actions,starts,policy)
            logs[policy+str(seed)] = torch.stack([torch.stack(row[:3],1) for row in traces],1).tolist()
            results.append(score(specs,states,actions,traces,memories))
        worlds = torch.stack(results).mean(0)
        summaries[policy] = dict(mean=worlds.mean(0).tolist(),by_world=worlds.tolist(),
                                 families={f:worlds[i::len(TEST_FAMILIES)].mean(0).tolist()
                                           for i,f in enumerate(TEST_FAMILIES)})
        print(policy,"observations / unique edges / accuracy / path coverage / lookup on same history")
        for n,row in zip(BUDGETS,worlds.mean(0)):
            print(n,*[round(float(x),4) for x in row])
    dump(root/"walk-log.json",dict(specs=specs,logs=logs))
    dump(root/"walk.json",dict(budgets=BUDGETS,results=summaries))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store",type=Path,required=True)
    torch.set_num_threads(3)
    run(parser.parse_args().store)
