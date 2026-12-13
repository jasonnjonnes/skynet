"""Infer a relevant span of experience without a task ID or boundary signal."""
from dataclasses import dataclass, replace
import math

import torch

from .sensory_links import Recollection, SensoryLinks
from .subconscious import Synapses, effect


# Constant prior chance of a change before any individual reading.
HAZARD = .01


@torch.no_grad()
def infer(log_prob, history, new):
    """Bayesian online change detection on observable signed outcomes.

    Column j is log P(current span has j+1 observations). Independent
    Beta(1/2,1/2) priors predict each output's change frequency. Every
    possible span can regain probability after an ambiguous observation.
    """
    if (history.shape[:2]!=log_prob.shape or history.size(2)!=new.size(2)
            or new.size(0)!=len(history) or not new.size(1)):
        raise ValueError("Inconsistent context history")
    totals = history.flip(1).cumsum(1)
    lengths = []
    for obs in new.unbind(1):
        y = obs[:,None,:]
        n = totals.size(1)
        if n:
            size = torch.arange(1,n+1,device=new.device,dtype=new.dtype)[None,:,None]
            # P(next sign | past observations in each possible span).
            match = .5 * (size + totals*y)
            evidence = ((match+.5)/(size+1)).log().sum(-1)
            longer = log_prob + math.log1p(-HAZARD) + evidence
            fresh = log_prob.new_full((len(new),1),math.log(HAZARD)-new.size(-1)*math.log(2))
            log_prob = torch.cat((fresh,longer),1).log_softmax(1)
        else:
            log_prob = new.new_zeros(len(new),1)
        lengths.append(log_prob.argmax(1)+1)
        totals = torch.cat((y,totals+y),1)
    return log_prob, torch.stack(lengths,1)


@dataclass(frozen=True)
class ContextMemory:
    log_prob: torch.Tensor
    cues: torch.Tensor
    evidence: torch.Tensor
    count: torch.Tensor
    associations: SensoryLinks | None = None
    recalled: Recollection | None = None

    @classmethod
    def empty(cls, memory, *, associate=False):
        size = memory.fast
        return cls(size.new_zeros(len(size),0),size.new_zeros(len(size),0,size.size(-1)),
                   torch.zeros_like(size),torch.zeros_like(memory.count),
                   SensoryLinks.empty(size) if associate else None)

    def fork(self, rows):
        return ContextMemory(*(v.index_select(0,rows) for v in
                               (self.log_prob,self.cues,self.evidence,self.count)),
                             self.associations.fork(rows) if self.associations is not None else None,
                             self.recalled.fork(rows) if self.recalled is not None else None)

    def advance(self, experience, cues, outcomes):
        """Return a causal evidence view per observation. Keep cumulative memory intact."""
        old = effect(experience.x,experience.y)
        posterior, lengths = infer(self.log_prob,old,outcomes)
        all_cues = torch.cat((self.cues,cues),1)
        values = torch.cat((old,outcomes),1)
        # Each read only includes its own prefix, even in a simultaneous batch.
        position = torch.arange(values.size(1),device=values.device)
        end = position[-cues.size(1):]+1
        include = ((position<end[:,None]) &
                   (position>=end[:,None]-lengths[:,:,None]))
        support = torch.bmm((include[:,:,:,None]*values[:,None]).transpose(2,3).flatten(1,2),
                            all_cues).unflatten(1,(cues.size(1),values.size(2)))
        counts = lengths.to(cues.dtype)[:,:,None,None]
        return (ContextMemory(posterior,all_cues,support[:,-1],counts[:,-1],self.associations),
                list(zip(support.unbind(1),counts.unbind(1),strict=True)))

    def compose(self, net, memory, experience, table, context):
        """Feed the normal fitter only compatible observations, independently per lane."""
        batches = {}
        for row, n in enumerate(self.count.flatten().long().tolist()):
            if n>=8:  # Same minimum as SkillCircuits.compose.
                batches.setdefault(n,[]).append(row)
        if not batches:
            return memory
        rows, fast, slow = [],[],[]
        for n, indices in batches.items():
            ids = torch.tensor(indices,device=table.device)
            segment = replace(experience,x=experience.x[ids,-n:],y=experience.y[ids,-n:])
            local = Synapses(*(t.index_select(0,ids) for t in memory.tensors()))
            proposal = net.circuits.compose(net,local,segment,table,context[ids])
            rows.append(ids)
            fast.append(proposal.fast)
            slow.append(proposal.slow)
        selected = torch.cat(rows)
        return replace(memory,fast=memory.fast.index_copy(0,selected,torch.cat(fast)),
                       slow=memory.slow.index_copy(0,selected,torch.cat(slow)))
