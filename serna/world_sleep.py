"""Sleep-only training of a transferable fast-weight writer on regional observations."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import torch
from safetensors.torch import load_file

from .learning_curve import save_new
from .retention_probe import dump
from .world_experience import Stream
from .world_memory import Memory, PlasticWriter, imagine, learn, read, outer
from .world_queries import queries, truth


SEEDS = (7,19,41)
CYCLES = (8,16,32,48)
BATCH = 24
BUDGETS = (0,3,6,9,12,15,18)
HOPS = (1,2,3,4)


class LearnedGain(torch.nn.Module):
    """Matched-experience baseline. Tune one shared step size for delta writes."""
    def __init__(self):
        super().__init__()
        self.rate = torch.nn.Parameter(torch.tensor(.75))

    def forward(self,memory,key,observed):
        pred = read(memory,key[:,None]).squeeze(1)
        return Memory(memory.weights+self.rate*outer(key,observed-pred),memory.trace)


def replay_loss(writer, episode):
    # Rewind completed experiences with gradients through the online weights.
    # No labels, transition family or unvisited edge is used for this loss.
    states = episode.states
    rows = torch.arange(len(states),device=states.device)[:,None]
    memory = Memory.empty(states)
    keys = episode.keys()[rows,episode.order]
    targets = states[rows,episode.observed].detach()
    costs = []
    for t,(key,next_state) in enumerate(zip(keys.unbind(1),targets.unbind(1)),1):
        memory = learn(writer,memory,key,next_state)
        if t in (3,6,12,18):
            predicted = read(memory,keys[:,:t])
            costs.append((predicted-targets[:,:t]).square().sum(-1).mean())
    # Assemble two-action paths from observations already made. Longer
    # compositions are reserved for evaluation. No teacher-forced next state.
    start,actions = queries(2,states.device)
    recorded = episode.recorded()
    destination,_ = truth(recorded,torch.ones_like(recorded,dtype=torch.bool),start,actions)
    forecast,_,_ = imagine(memory,states,states[:,start],episode.actions[:,actions],rounds=1)
    future = states[rows,destination].detach()
    return .75*torch.stack(costs).mean()+.25*(forecast-future).square().sum(-1).mean()


def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def restore_if_worse(model, optimizer, before, previous_loss, candidate_loss):
    valid = candidate_loss < previous_loss and candidate_loss>=0
    if not valid:
        model.load_state_dict(before[0])
        optimizer.load_state_dict(before[1])
    return valid


def train(args):
    root = args.store
    sensors = load_file(root/"sensor.safetensors")
    # This process never samples the three test families. Only training
    # families enter the independent guard used for promoting updates.
    guard_stream = Stream(sensors,"guard",3631,device=args.device)
    guard = guard_stream.sample(72)
    logs = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        stream = Stream(sensors,"train",71437+seed,device=args.device,exclude=guard_stream.forbidden)
        writer = PlasticWriter().to(args.device)
        models = {"learned":writer, "gain":LearnedGain().to(args.device)}
        optim = {k:torch.optim.AdamW(v.parameters(),lr=.013 if k=="learned" else .025,
                                     weight_decay=.001) for k,v in models.items()}
        def validate():
            with torch.no_grad():
                return {name:replay_loss(model,guard).item() for name,model in models.items()}
        def store(cycle):
            for name,model in models.items():
                save_new(root,f"{name}-{seed}-{cycle}",snapshot(model))
        old = validate()
        store(0)
        print(seed,"generation 0 guard",old,flush=True)
        history = [{"cycle":0,"guard":old.copy()}]
        for cycle,steps in enumerate(CYCLES,1):
            initial = {k:(snapshot(v),deepcopy(optim[k].state_dict())) for k,v in models.items()}
            start = time.perf_counter()
            losses = {k:[] for k in models}
            for _ in range(steps):
                # Both learners replay exactly the same interventions.
                episode = stream.sample(BATCH)
                for name,model in models.items():
                    opt = optim[name]
                    opt.zero_grad(set_to_none=True)
                    cost = replay_loss(model,episode)
                    cost.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    losses[name].append(cost.detach())
            result = validate()
            accepted = {}
            for name,model in models.items():
                accepted[name] = restore_if_worse(model,optim[name],initial[name],old[name],result[name])
                if accepted[name]:
                    old[name] = result[name]
            store(cycle)
            event = dict(cycle=cycle, steps=steps, guard=old.copy(), candidate=result, accepted=accepted,
                         train={k:torch.stack(v).mean().item() for k,v in losses.items()},
                         seconds=time.perf_counter()-start)
            print(seed,"generation",cycle,event,flush=True)
            history.append(event)
        logs[str(seed)] = history
        dump(root/f"train-worlds-{seed}.json",stream.history)
    dump(root/"guard-worlds.json",guard_stream.history)
    dump(root/"training.json",logs)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    torch.set_num_threads(3)
    train(args)
