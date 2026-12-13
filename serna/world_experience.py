"""Interactive experience generation. Only names and observed consequences reach the writer."""
from dataclasses import dataclass
import random

import torch

from .latent_world import World, ACTIONS, SIZE, TRAIN_FAMILIES, TEST_FAMILIES
from .world_memory import bind


EDGES = SIZE*ACTIONS


@dataclass
class Experience:
    states: torch.Tensor
    actions: torch.Tensor
    order: torch.Tensor
    observed: torch.Tensor
    state_ids: list | None = None
    action_ids: list | None = None

    def keys(self):
        return bind(self.states[:,:,None],self.actions[:,None,:]).flatten(1,2)

    def stream(self, *, shuffle=False):
        rows = torch.arange(len(self.states),device=self.states.device)[:,None]
        keys = self.keys()[rows,self.order]
        values = self.states[rows,self.observed]
        if shuffle:
            values = values.roll(1,dims=0)
        return zip(keys.unbind(1),values.unbind(1))

    def recorded(self):
        # Only for replay of completed episodes and for external scoring.
        return torch.zeros_like(self.order).scatter_(1,self.order,self.observed)


def collect(world, order):
    # Random-access interventions. Reset is offered to every policy equally.
    result = []
    for index in order:
        state,action = divmod(index,ACTIONS)
        world.reset(state)
        result.append(world.step(action))
    return result


class Stream:
    def __init__(self, sensors, split, seed, *, source="native", device="cpu", exclude=()):
        self.states = sensors[f"{source}_{split}_state"].to(device)
        self.actions = sensors[f"{source}_{split}_action"].to(device)
        self.rng = random.Random(seed)
        self.forbidden = set(exclude)
        self.history = []
        self.split = split
        self.device = device

    def sample(self, n, families=TRAIN_FAMILIES):
        if isinstance(families,str):
            families = (families,)
        if self.split!="test" and set(families).intersection(TEST_FAMILIES):
            raise ValueError("Novel families are reserved for testing")
        s,a,order,observed = [],[],[],[]
        rng = self.rng
        for j in range(n):
            family = families[j%len(families)]
            for _ in range(10000):
                seed = rng.randrange(2**61)
                world = World(family,seed)
                if world.signature() not in self.forbidden:
                    break
            else:
                raise RuntimeError("Insufficient distinct worlds")
            self.forbidden.add(world.signature())
            self.history.append((family,seed))
            s.append(rng.sample(range(len(self.states)),SIZE))
            a.append(rng.sample(range(len(self.actions)),ACTIONS))
            order.append(rng.sample(range(EDGES),EDGES))
            observed.append(collect(world,order[-1]))
        def ids(values):
            return torch.tensor(values,device=self.device,dtype=torch.long)
        return Experience(self.states[ids(s)],self.actions[ids(a)],ids(order),ids(observed),s,a)
