"""Paired interventions on new circuits. IDs and tables stay in the evaluator."""
from dataclasses import dataclass
import random

import torch

from .circuit_world import ACTIONS, BITS, FAMILIES, CircuitWorld


WORLDS = 24
MAX_TRAIN = 32
PAIRS = 64
PATHS = 96
HORIZONS = (1,3,10,20,30)
SEED = 74012612


def unpack(code):
    j = torch.arange(BITS,device=code.device)
    return ((code[...,None]>>j)&1).float()*2-1


def pack(x):
    return ((x>0).long() << torch.arange(BITS,device=x.device)).sum(-1)


@dataclass(frozen=True)
class Panel:
    x: torch.Tensor
    y: torch.Tensor
    noisy: torch.Tensor
    drift: torch.Tensor
    q: torch.Tensor
    truth: torch.Tensor
    routes: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor


def intervene(world, actions):
    observed = []
    for a,group in enumerate(actions):
        values = []
        for state in group:
            world.reset(state)
            values.append(world.step(a))
        observed.append(values)
    return torch.tensor(observed)


def make(number, *, variable=False):
    # Randomly select a bit. Partition all configurations into adjacent
    # pairs along that dimension, then split into support and exam FIRST.
    family = FAMILIES[number%len(FAMILIES)]
    world = CircuitWorld(family,SEED+number)
    old = CircuitWorld(family,SEED+number+100000)
    rng = random.Random(SEED*7+number)
    gen = torch.Generator().manual_seed(SEED*19+number)
    bit = 1<<rng.randrange(BITS)
    lower = torch.arange(1<<BITS)
    lower = lower[(lower & bit)==0][torch.randperm(1<<(BITS-1),generator=gen)]
    lower ^= torch.randint(2,lower.shape,generator=gen)*bit
    split = ACTIONS*PAIRS
    exam = lower[:split].view(ACTIONS,PAIRS)
    probe = torch.stack((exam,exam^bit),-1).flatten(1)
    rest = lower[split:]
    candidates = torch.cat((rest,rest^bit))
    support = candidates[torch.randperm(len(candidates),generator=gen)[:ACTIONS*MAX_TRAIN]]
    support = support.view(ACTIONS,MAX_TRAIN)
    observations = intervene(world,support.tolist())
    drift = observations[:,:16].clone()
    if variable:
        # A second study on new worlds. Each button independently changes
        # after 4..12 observations. Keep the original query RNG independent.
        clock = torch.Generator().manual_seed(SEED*23+number)
        cut = torch.randint(4,13,(ACTIONS,1),generator=clock)
        prior = intervene(old,support[:,:16].tolist())
        drift = torch.where(torch.arange(16) < cut,prior,drift)
    else:
        drift[:,:8] = intervene(old,support[:,:8].tolist())
    y = unpack(observations)
    noisy = torch.where(torch.rand(y.shape,generator=gen)<.05,-y,y)
    # Scoring data. Generate only after all transitions have been collected.
    table = world.table()
    future = table[probe,torch.arange(ACTIONS)[:,None]]
    starts = probe.flatten()[torch.randperm(probe.numel(),generator=gen)[:PATHS]]
    routes = torch.randint(ACTIONS,(PATHS,max(HORIZONS)),generator=gen)
    cursor = starts
    trajectory = []
    for step,operation in enumerate(routes.T,1):
        cursor = table[cursor,operation]
        if step in HORIZONS:
            trajectory.append(cursor)
    return (unpack(support),y,noisy,unpack(drift),unpack(probe),unpack(future),
            routes,unpack(starts),torch.stack(trajectory,1)), (world.signature(),old.signature())


def panels(device,worlds=WORLDS,*,offset=0,variable=False):
    count = worlds*len(FAMILIES)
    if offset%len(FAMILIES):
        raise ValueError("Preserve family order")
    data,specs = zip(*(make(offset+i,variable=variable) for i in range(count)))
    if len(set(s for pair in specs for s in pair))!=2*count:
        raise RuntimeError("Repeated circuit")
    return Panel(*(torch.stack(items).to(device) for items in zip(*data)))
