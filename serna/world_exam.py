"""Fresh-world writer transplant. Predictions never receive the world table."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .latent_world import World, SIZE, ACTIONS, TEST_FAMILIES
from .world_experience import Stream
from .world_memory import Memory, PlasticWriter, imagine, learn
from .world_queries import queries, truth, lookup
from .world_sleep import BUDGETS, HOPS, SEEDS, CYCLES, LearnedGain
from .retention_probe import dump
from .learning_curve import save_new


PER_FAMILY = 48
EVAL_SEED = 175204


def transplant(root, seed, cycle, device, *, gain=False):
    writer,name = (LearnedGain(),"gain") if gain else (PlasticWriter(),"learned")
    writer.load_state_dict(load_file(root/f"{name}-{seed}-{cycle}.safetensors"))
    return writer.to(device).eval().requires_grad_(False)


def laboratory(root, sensors, device, *, source="native"):
    # No training experiences are handed to the reader. Their seeds are
    # reconstructed here only to reject duplicate transition tables.
    disallow = set()
    for path in [root/"guard-worlds.json"]+[root/f"train-worlds-{s}.json" for s in SEEDS]:
        disallow.update(World(f,s).signature() for f,s in json.loads(path.read_text()))
    stream = Stream(sensors,"test",EVAL_SEED,source=source,device=device,exclude=disallow)
    n = PER_FAMILY*len(TEST_FAMILIES)
    experience = stream.sample(n,TEST_FAMILIES)
    later = stream.sample(n,TEST_FAMILIES)
    # For interference, other worlds use state and action names disjoint
    # from the first world in that row. Reuse the same sampled names for
    # every reader, including the static embedding control.
    def other_names(pool, original, count):
        ids = []
        for row in original:
            candidates = [i for i in range(len(pool)) if i not in row]
            ids.append(stream.rng.sample(candidates,count))
        return pool[torch.tensor(ids,device=device)]
    later.states = other_names(stream.states,experience.state_ids,SIZE)
    later.actions = other_names(stream.actions,experience.action_ids,ACTIONS)
    return experience,later,stream.history


def hit(probs, target):
    # Fractional credit breaks exact ties uniformly, including empty memory.
    tied = probs==probs.amax(-1,keepdim=True)
    return tied.gather(2,target[...,None]).squeeze(-1).float()/tied.sum(-1)


def prepare_probes(ex):
    table = ex.recorded()
    device = table.device
    result = {}
    baseline = []
    for count in BUDGETS:
        seen = torch.zeros_like(table,dtype=torch.bool)
        seen.scatter_(1,ex.order[:,:count],True)
        hop_metrics = []
        for length in HOPS:
            start,actions = queries(length,device)
            target,covered = truth(table,seen,start,actions)
            result[count,length] = (start,actions,target,covered)
            hop_metrics.append(metrics(lookup(table,seen,start,actions),target,covered))
        baseline.append(torch.stack(hop_metrics,1))
    return result,torch.stack(baseline,1)


def metrics(prob,target,covered):
    correct = hit(prob,target)
    return torch.stack([correct.mean(1),(correct*covered).mean(1),covered.float().mean(1)],1)


def evaluate(writer, ex, probes, *, shuffle=False, recurrent=True, rounds=3, initial=None):
    # Each row holds the transplanted writer plus a new, zeroed memory.
    memory = Memory.empty(ex.states) if initial is None else initial
    observations = ex.stream(shuffle=shuffle)
    results = []
    previous = 0
    for count in BUDGETS:
        for _ in range(count-previous):
            key,observed = next(observations)
            memory = learn(writer,memory,key,observed)
        previous = count
        hops = []
        for length in HOPS:
            state,action,gold,covered = probes[count,length]
            # Only the starting state and proposed actions go into imagination.
            _,prob,_ = imagine(memory,ex.states,ex.states[:,state],ex.actions[:,action],
                               rounds=rounds,recurrent=recurrent)
            hops.append(metrics(prob,gold,covered))
        results.append(torch.stack(hops,1))
    return torch.stack(results,1),memory


def final_probe(ex,memory):
    table = ex.recorded()
    results = []
    for length in HOPS:
        state,action = queries(length,table.device)
        _,prob,_ = imagine(memory,ex.states,ex.states[:,state],ex.actions[:,action])
        target,_ = truth(table,torch.ones_like(table,dtype=torch.bool),state,action)
        results.append(hit(prob,target).mean(1))
    return torch.stack(results,1)


def retention(writer,ex,later,first):
    # Preserve the same fast weights across both histories. No task tag.
    memory = first
    for key,value in later.stream():
        memory = learn(writer,memory,key,value)
    return torch.stack((final_probe(ex,first),final_probe(ex,memory),final_probe(later,memory)),1)


def correction(writer,ex,memory):
    # One changed outcome. Compare old and new predictions on affected
    # two-step paths and retention on unaffected paths in each world.
    table = ex.recorded()
    rows = torch.arange(len(table),device=table.device)
    edge = ex.order[:,0]
    changed = table.clone()
    new = (table[rows,edge]+1)%SIZE
    changed[rows,edge] = new
    updated = learn(writer,memory,ex.keys()[rows,edge],ex.states[rows,new])
    start,action = queries(2,table.device)
    seen = torch.ones_like(table,dtype=torch.bool)
    old,_ = truth(table,seen,start,action)
    target,_ = truth(changed,seen,start,action)
    _,probs,_ = imagine(updated,ex.states,ex.states[:,start],ex.actions[:,action])
    scores = hit(probs,target)
    moved = target!=old
    return torch.stack(((scores*moved).sum(1),moved.sum(1),(scores*(~moved)).sum(1),
                        (~moved).sum(1)),1)


@torch.inference_mode()
def run(args):
    root = args.store
    device = args.device
    sensors = load_file(root/"sensor.safetensors")
    ex,later,history = laboratory(root,sensors,device)
    static,_,history2 = laboratory(root,sensors,device,source="embedding")
    if history2!=history or not torch.equal(ex.order,static.order):
        raise RuntimeError("Evidence mismatch")
    probes,table = prepare_probes(ex)
    results = {"lookup":table.cpu()}
    def assess(name, writer, *, episode=ex, retain=False, **kwargs):
        scores,memory = evaluate(writer,episode,probes,**kwargs)
        if not torch.isfinite(memory.weights).all() or not torch.isfinite(scores).all():
            raise RuntimeError("Invalid memory")
        results[name] = scores.cpu()
        if retain:
            results[name+"/retention"] = retention(writer,ex,later,memory).cpu()
            results[name+"/change"] = correction(writer,ex,memory).cpu()
        print("Tested",name,flush=True)
    for fixed in ("none","hebb","delta","ridge"):
        assess(fixed,fixed,retain=fixed in ("delta","ridge"))
    for seed in SEEDS:
        for cycle in range(len(CYCLES)+1):
            model = transplant(root,seed,cycle,device)
            assess(f"g{cycle}-{seed}",model,retain=cycle==len(CYCLES))
        last = len(CYCLES)
        assess(f"gain-{seed}",transplant(root,seed,last,device,gain=True),retain=True)
        assess(f"shuffle-{seed}",model,shuffle=True)
        assess(f"static-{seed}",model,episode=static)
        assess(f"reset-{seed}",model,recurrent=False)
        assess(f"single-{seed}",model,rounds=1)
    save_new(root,"evaluation",results)
    dump(root/"test-worlds.json",history)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    torch.set_num_threads(3)
    run(p.parse_args())
