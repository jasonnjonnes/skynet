"""Recurrent latent transitions with per-experience writes and no online optimizer."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Memory:
    weights: torch.Tensor
    trace: torch.Tensor

    @classmethod
    def empty(cls, states):
        b,_,d = states.shape
        return cls(states.new_zeros(b,d,d),states.new_zeros(b,d,d))


def bind(state, action):
    # The same distributed binding operation is used by all neural arms.
    return F.normalize(state*action,dim=-1)


def read(memory, keys):
    return keys @ memory.weights


def outer(a,b):
    return a.unsqueeze(-1)*b.unsqueeze(-2)


class PlasticWriter(nn.Module):
    """Generate both factors of a rank-one edit, shared across all coordinates.

    No gradients are needed to *apply* a write. A slow network learns from
    future latent prediction errors during separate replay periods.
    """
    def __init__(self, hidden=24):
        super().__init__()
        self.modulator = nn.Sequential(nn.Linear(7,hidden),nn.SiLU(),nn.Linear(hidden,hidden*2))
        self.key_basis = nn.Linear(4,hidden,bias=False)
        self.value_basis = nn.Linear(3,hidden,bias=False)
        self.key_out = nn.Linear(hidden,1,bias=False)
        self.value_out = nn.Linear(hidden,1,bias=False)

    def forward(self, memory, key, observed):
        w,trace = memory.weights,memory.trace
        scale = key.size(1)**.5
        prediction = (key[:,None] @ w).squeeze(1)
        overlap = (key[:,None] @ trace).squeeze(1)
        recalled = (w @ prediction[...,None]).squeeze(-1)
        matches = (w @ observed[...,None]).squeeze(-1)
        info = torch.stack(((key*overlap).sum(1),overlap.norm(dim=1),prediction.norm(dim=1),
                            (prediction*observed).sum(1),(observed-prediction).norm(dim=1),
                            matches.norm(dim=1),recalled.norm(dim=1)),dim=1)
        k_gate,v_gate = (1+self.modulator(info).tanh()).chunk(2,dim=-1)
        k = torch.stack((key,overlap,recalled,matches),dim=2)*scale
        v = torch.stack((observed,prediction,(observed*prediction)*scale),dim=2)*scale
        direction = self.key_out(self.key_basis(k).tanh()*k_gate[:,None]).squeeze(-1)
        content = self.value_out(self.value_basis(v).tanh()*v_gate[:,None]).squeeze(-1)
        # Bound only the edit magnitude. No programmed target-minus-prediction rule.
        direction = F.normalize(direction,dim=1,eps=1e-5)
        content = 2*torch.tanh(content/2)/scale
        return Memory(w+outer(direction,content),trace+outer(key,key))


def fixed_write(mode, memory, key, observed):
    w = memory.weights
    if mode=="none":
        return memory
    if mode=="hebb":
        edit = outer(key,observed)
    elif mode=="ridge":
        # Standard recursive least squares. The trace holds the reduction
        # from the initial inverse covariance, which is 10 times identity.
        direction = 10*key-(memory.trace @ key[...,None]).squeeze(-1)
        gain = direction/(1+(direction*key).sum(-1,keepdim=True))
        pred = (key[:,None] @ w).squeeze(1)
        return Memory(w+outer(gain,observed-pred),memory.trace+outer(gain,direction))
    elif mode=="delta":
        pred = (key[:,None] @ w).squeeze(1)
        edit = outer(key,observed-pred)
    else:
        raise ValueError(mode)
    return Memory(w+edit,memory.trace+outer(key,key))


def learn(writer, memory, key, observation):
    if isinstance(writer,str):
        return fixed_write(writer,memory,key,observation)
    return writer(memory,key,observation)


def assimilate(states, raw, rounds):
    """Settle a latent guess against the available sensory vocabulary.

    Anchor every revision in the unmodified evidence. Settled rows stop
    changing even when the rest of the batch takes additional rounds.
    """
    if rounds < 1:
        raise ValueError("A positive reasoning budget is required")
    evidence = raw @ states.mT
    logits = 9*evidence
    probabilities = logits.softmax(-1)
    active = (evidence.amax(-1,keepdim=True)-evidence.amin(-1,keepdim=True)) > 1e-7
    count = torch.ones_like(active,dtype=torch.long)
    for _ in range(1,rounds):
        active = active & (probabilities.amax(-1,keepdim=True)<.90)
        if not torch.is_grad_enabled() and raw.device.type=="cpu" and not active.any():
            break
        prior = probabilities @ states
        revised = (logits+2.5*(prior @ states.mT)).softmax(-1)
        changed = (revised-probabilities).abs().amax(-1,keepdim=True) > .001
        probabilities = torch.where(active,revised,probabilities)
        count = count+active
        active = active & changed
    return probabilities @ states,probabilities,count.squeeze(-1)


def imagine(memory, states, start, action_vectors, *, rounds=3, recurrent=True):
    """No observed intermediates. A predicted next state becomes the next key."""
    if action_vectors.size(2)==0:
        raise ValueError("At least one action is required")
    current = start
    work = 0
    for action in action_vectors.unbind(2):
        key = bind(current if recurrent else start,action)
        raw = read(memory,key)
        current,probabilities,count = assimilate(states,raw,rounds)
        work = work+count
    return raw,probabilities,work
