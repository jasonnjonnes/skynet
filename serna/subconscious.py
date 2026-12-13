"""An opt-in neural optimizer shared by different sizes of plastic matrix.

A transition can be applied without autograd. Sleep differentiates through
the SAME updates, including their effect on delayed, independent queries.
"""
from dataclasses import dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Synapses:
    fast: torch.Tensor
    slow: torch.Tensor
    protection: torch.Tensor
    trace: torch.Tensor
    evidence: torch.Tensor
    strategy: torch.Tensor
    count: torch.Tensor

    def reset_to_slow(self):
        # No traces, episode history or short-term weights cross this boundary.
        return Synapses(self.slow.clone(),self.slow.clone(),*(torch.zeros_like(v) for v in self.tensors()[2:]))

    def tensors(self):
        return tuple(getattr(self,f.name) for f in fields(self))

    def detached(self):
        return Synapses(*(v.detach() for v in self.tensors()))


@dataclass(frozen=True)
class Decision:
    expected_gain: torch.Tensor
    strength: torch.Tensor
    protection: torch.Tensor
    priority: torch.Tensor


def features(x):
    """Public basis for binary observations. No action-specific rules or masks."""
    ij = torch.triu_indices(x.size(-1),x.size(-1),offset=1,device=x.device)
    return torch.cat((torch.ones_like(x[...,:1]),x,x[...,ij[0]]*x[...,ij[1]]),dim=-1)


def effect(x,y):
    """Positive means the state changed. Negative means it persisted."""
    return -x*y


def forecast(weights, cues):
    if weights.ndim!=3 or cues.ndim not in (2,3) or len(weights)!=len(cues):
        raise ValueError("Expected a batch of weights and one or more cues per row")
    if cues.ndim==2:
        return (weights @ cues[...,None]).squeeze(-1)
    return cues @ weights.mT


class Subconscious(nn.Module):
    """Local learned update with a recurrent strategy per output neuron.

    An output can be a real regional adapter coordinate or an environmental
    prediction. No action identifiers, anatomy-specific routing or test keys.
    """
    def __init__(self, width=32, context=16):
        super().__init__()
        self.context = context
        self.observer = nn.Sequential(nn.Linear(10,width),nn.SiLU(),nn.Linear(width,context))
        self.strategy = nn.GRUCell(context,context)
        self.critic = nn.Sequential(nn.Linear(context*2,width),nn.SiLU(),nn.Linear(width,2))
        self.local = nn.Linear(12,width)
        self.condition = nn.Linear(context*2,width)
        self.plasticity = nn.Sequential(nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,7))
        self.commit = nn.Sequential(nn.Linear(7,width),nn.SiLU(),nn.Linear(width,2))

    def empty(self, batch, outputs, inputs, device=None):
        z = next(self.parameters()).new_zeros(batch,outputs,inputs,device=device or next(self.parameters()).device)
        return Synapses(z,z.clone(),z.clone(),z.clone(),z.clone(),z.new_zeros(batch,outputs,self.context),z.new_zeros(batch,1,1))

    def forward(self, state, cue, outcome, *, ablate=None):
        if cue.ndim!=2 or outcome.ndim!=2 or len(cue)!=len(outcome) or state.fast.shape!=(len(cue),outcome.size(1),cue.size(1)):
            raise ValueError("One cue and one observed outcome per memory matrix")
        w,s = state.fast,state.slow
        obs = outcome.detach()
        pred = ((w @ cue[...,None]).squeeze(-1)*.5).tanh()
        old = ((s @ cue[...,None]).squeeze(-1)*.5).tanh()
        n = state.count+1.
        signal = cue[:,None,:]*obs[:,:,None]
        evidence = state.evidence + signal
        mean = evidence/n
        p = state.protection if ablate!="protect" else torch.zeros_like(w)
        obs_features = torch.stack((pred,old,obs,(pred-obs).abs(),(old-obs).abs(),
                                    (pred-old).abs(),w.abs().amax(-1),mean.abs().amax(-1),
                                    p.mean(-1),n.squeeze(-1).rsqrt().expand_as(obs)),dim=-1)
        encoding = self.observer(obs_features)
        adaptive = self.strategy(encoding.flatten(0,1),state.strategy.flatten(0,1)).reshape_as(encoding)
        if ablate=="strategy":
            adaptive = torch.zeros_like(adaptive)
        context = torch.cat((encoding,adaptive),dim=-1)
        value,confidence = self.critic(context).unbind(-1)
        # Signed forecast of improvement compared with keeping the old matrix.
        expected = value.tanh()
        willingness = (3*expected+confidence).sigmoid()
        if ablate=="critic":
            willingness = torch.ones_like(willingness)
        pre = cue[:,None,:].expand_as(w)
        local = torch.stack((w,s,w.abs(),s.abs(),p,signal,mean,mean.abs(),state.trace,
                             pre*pred[:,:,None],pre*old[:,:,None],(mean.abs()-mean.abs().amax(-1,keepdim=True))),-1)
        raw = self.plasticity(self.local(local)+self.condition(context)[:,:,None,:])
        keep,step,make,protect,salience,beta,direction = raw.unbind(-1)
        # Both the synaptic direction and magnitude are learned. The update
        # envelope and bounds are fixed. Existing protection also limits decay.
        strength = willingness[...,None]*step.sigmoid()*(1-p)
        candidate = 5*(make+direction.tanh()*mean).tanh()
        next_w = w + strength*(candidate-w) + (1-keep.sigmoid())*(1-p)*(s-w)*.15
        importance = protect.sigmoid()
        if ablate=="protect":
            importance = torch.zeros_like(importance)
        priority = salience.sigmoid()
        trace = torch.lerp(state.trace,signal,beta.sigmoid())
        result = Synapses(next_w,s,importance,trace,evidence,adaptive,n)
        return result,Decision(expected,strength,importance,priority)

    def consolidate(self, state, decision, *, ablate=None):
        # A durable matrix survives the next reset even when all local
        # strategy, evidence and transient weights are cleared.
        w,s = state.fast,state.slow
        since = state.evidence/state.count.clamp_min(1.)
        p = state.protection if ablate!="protect" else torch.zeros_like(w)
        decision_input = torch.stack((w,s,p,decision.priority,
                                      since.abs(),state.trace.abs(),(w-s).abs()),-1)
        promote,retain = self.commit(decision_input).unbind(-1)
        gain = promote.sigmoid()*decision.priority
        guard = retain.sigmoid()*p
        change = gain*(1-guard)
        if ablate=="commit":
            change = torch.full_like(change,.5)
        slow = torch.lerp(s,w,change)
        return Synapses(w,slow,p,state.trace,state.evidence,state.strategy,state.count)

    @torch.no_grad()
    def observe(self,state,cue,outcome,*,ablate=None):
        return self(state,cue,outcome,ablate=ablate)
