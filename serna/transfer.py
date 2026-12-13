"""Relational skill transfer across independently encoded binary observations.

A basis shared with Concepts is fitted to observations without a task key.
Rebinding marginalizes over input pairs, their order and the source outputs.
Only compressed weight patterns and the pathway traces reach another stream.
"""
from dataclasses import dataclass, fields, replace

import torch
from torch import nn
from torch.nn import functional as F

from .custom import REGIONS
from .subconscious import effect, features, forecast


@dataclass(frozen=True)
class Binding:
    roles: torch.Tensor
    links: torch.Tensor
    credit: torch.Tensor
    weights: torch.Tensor | None = None
    gain: torch.Tensor | None = None
    moments: torch.Tensor | None = None
    fit: torch.Tensor | None = None

    def fork(self, rows):
        return Binding(*(None if (v:=getattr(self,f.name)) is None else v[rows]
                         for f in fields(self)))


class RelationalTransfer(nn.Module):
    """A shared activity-dependent extension of the regional learner.

    Each role is a four-weight projection and its reliability. No permanent
    input or output assignment, task class, permutation or test answer.
    """
    capacity = 24

    def __init__(self, bits, groups):
        super().__init__()
        self.bits = bits
        size = len(REGIONS)*groups
        i,j = torch.triu_indices(bits,bits,1)
        self.register_buffer("columns",torch.stack((torch.zeros_like(i),i+1,j+1,
                             torch.arange(len(i))+1+bits),-1),persistent=False)
        self.register_buffer("roles",torch.zeros(self.capacity,bits,5))
        self.register_buffer("links",torch.zeros(self.capacity,size,size))
        self.register_buffer("count",torch.zeros((),dtype=torch.long))
        self.register_buffer("reviews",torch.zeros((),dtype=torch.long))
        self.admission = nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,16),
                                       nn.SiLU(),nn.Linear(16,2))
        self.sharpness = nn.Parameter(torch.tensor(0.))
        self.reuse = nn.Parameter(torch.tensor(0.))
        self.enabled = True
        self.curiosity = True

    @torch.no_grad()
    def encode(self, x, y):
        """Extract source operators by local error correction on observed pairs.

        Four channels (bias, u, v, uv) are deliberately supplied in the sensory
        basis. No lists of Boolean laws or source-to-target correspondences.
        """
        if (x.ndim!=3 or x.shape!=y.shape or x.size(-1)!=self.bits or not x.size(1)
                or not ((x.abs()==1)&(y.abs()==1)).all()):
            raise ValueError("Expected matching signed source observations")
        z = features(x)[:,:,self.columns].transpose(1,2)
        truth = effect(x,y).mT
        n = x.size(1)
        gram = (z.mT @ z)/n
        target = (truth[:,None] @ z)/n
        coeff = torch.zeros_like(target)
        rate = .98/gram.abs().sum(-1).amax(-1,keepdim=True).clamp_min(1.)[...,None]
        for _ in range(12):
            coeff = coeff + rate*(target - coeff @ gram)
        # Weight the competing alignments by explained variance. Constant
        # outputs can be learned locally but offer no evidence for binding.
        residual = ((coeff @ z.mT)-truth[:,None]).square().mean(-1)
        variance = 1.-truth.mean(-1).square()
        quality = (1.-residual/variance[:,None].clamp_min(.01)).clamp(0.,1.)
        score = ((quality-1.)*max(n,12)).softmax(1)
        # Canonicalize an unordered pair before pooling. Both orders will be
        # tried in the new context. Suppress sampling noise on similar weights.
        a,b,c,d = coeff.unbind(-1)
        coeff = torch.stack((a,torch.maximum(b,c),torch.minimum(b,c),d),-1)
        projected = (score[...,None]*coeff).sum(1)
        support = (score*quality).sum(1).pow(4) * (variance>0) * min(n/12.,1.)
        return torch.cat((projected,support[...,None]),-1)

    def start(self, roles, links=None):
        if roles.ndim!=3 or roles.size(-1)!=5 or not roles.size(1):
            raise ValueError("Expected a batch of role weights")
        if links is None:
            links = roles.new_zeros(len(roles),*self.links.shape[1:])
        if links.shape!=(len(roles),*self.links.shape[1:]):
            raise ValueError("Incompatible group layout")
        return Binding(roles.clone(),links.clone(),roles.new_zeros(len(roles),self.bits))

    def recall(self, batch):
        n = int(self.count)
        if not n or not self.enabled:
            return None
        # Prefer recent and well-supported components. Reuse still requires
        # an independent match on the currently observed outcomes.
        roles = self.roles[:n].flatten(0,1)
        quality = roles[:,4] * torch.linspace(1.,.5,n,device=roles.device).repeat_interleave(self.bits)
        ids = quality.topk(min(len(roles),2*self.bits)).indices
        return self.start(roles[ids][None].expand(batch,-1,-1),
                          self.links[ids//self.bits].mean(0)[None].expand(batch,-1,-1))

    @torch.no_grad()
    def remember(self, state):
        """Commit a compressed source after a successful real lesson."""
        roles = self.encode(state.experience.x,state.experience.y)
        links = getattr(state.native,"pathways",None)
        if links is None:
            links = roles.new_zeros(len(roles),*self.links.shape[1:])
        if (not roles.isfinite().all() or not links.isfinite().all()
                or links.shape!=(len(roles),*self.links.shape[1:])):
            raise ValueError("Nonfinite or incompatible transfer memory")
        keep = roles[...,4].amax(1)>.1
        roles,links = roles[keep],links[keep]
        if len(roles):
            for dest,source in ((self.roles,roles),(self.links,links)):
                dest.copy_(torch.cat([source.flip(0),dest])[:self.capacity])
            self.count.add_(len(roles)).clamp_max_(self.capacity)
        return len(roles)


    @staticmethod
    def blend(binding, local, x):
        if binding is None or binding.gain is None:
            return local
        pred = forecast(binding.weights,features(x))
        return torch.lerp(local,3.*pred,binding.gain[:,None])

    @torch.no_grad()
    def feedback(self, binding, local, x, y):
        """A local counterfactual on the next real readings only."""
        if binding is None or binding.gain is None:
            return binding
        actual = effect(x,y)
        assisted = self.blend(binding,local,x)
        improvement = (F.softplus(-actual*local)-F.softplus(-actual*assisted)).mean(1)
        return replace(binding,credit=(.85*binding.credit+improvement).clamp(-2.,2.))

    def bind(self, binding, x, y, memory, concepts=None, context=None):
        """Re-weight competing role assignments on visible support only."""
        if binding is None or not self.enabled:
            return None
        batch,n,_ = x.shape
        target = effect(x,y).mT
        z = features(x)[:,:,self.columns].transpose(1,2)
        # Evaluate both orders for each source relation on every target pair.
        src = binding.roles
        coeff = torch.cat((src[...,:4],src[...,[0,2,1,3]]),1)
        support = src[...,4].repeat(1,2)
        # Accumulate squared prediction errors without a B x O x P x K x T tensor.
        guesses = torch.einsum("bptf,bkf->bptk",z,coeff)
        error = (n+guesses.square().sum(2)[:,None]-
                 2.*torch.einsum("bot,bptk->bopk",target,guesses)).clamp_min(0.)
        logprior = (support[:,None,None,:].clamp_min(1e-9)).log()
        energy = logprior-(1.+1.75*self.sharpness.sigmoid())*error
        posterior = energy.flatten(2).softmax(-1).view_as(energy)
        local = torch.einsum("bopk,bkf->bopf",posterior,coeff)
        width = memory.fast.size(-1)
        index = self.columns.flatten().expand(batch,self.bits,-1)
        weights = local.new_zeros(batch,self.bits,width).scatter_add(-1,index,local.flatten(-2))
        with torch.no_grad():
            seconds = torch.einsum("bopk,bkj->bopj",posterior.detach(),
                                   (coeff[...,None]*coeff[...,None,:]).flatten(-2))
            moments = seconds.unflatten(-1,(4,4))
        best = error.amin((2,3))
        fit = torch.exp(-.65*best)
        quality = (posterior*support[:,None,None]).sum((2,3))
        agreement = (forecast(weights,features(x)).mT*target).mean(-1)
        reliability = (posterior*error).sum((2,3))/n
        spread = 1.-target.mean(-1).abs()
        strength = support.amax(1)[:,None].expand_as(best)
        alt = forecast(memory.fast,features(x)).mT
        stats = memory.strategy
        signals = torch.stack((fit,quality,agreement,reliability,spread,posterior.amax((2,3)),
                    binding.credit,memory.protection.mean(-1),stats[...,16],stats[...,18],
                    (alt.tanh()*target).mean(-1),weights.square().sum(-1),
                    torch.full_like(fit,min(1.,n/16)),strength,
                    concepts.mean(-1) if concepts is not None else torch.zeros_like(fit),
                    context[:,0:1].expand_as(fit) if context is not None else torch.zeros_like(fit)),-1)
        trust,importance = self.admission(signals).unbind(-1)
        # Only vary outputs for which both states have actually been seen.
        # An unsupported or contradicted mapping has little influence.
        gain = (trust + self.reuse + 1.8*binding.credit).sigmoid()*quality*fit*(spread>0)
        return replace(binding,weights=weights,gain=gain,moments=moments,
                       fit=importance.sigmoid()*gain)

    def pathways(self, native, binding):
        paths = getattr(native,"pathways",None)
        if binding is None or binding.fit is None or paths is None:
            return native
        confidence = binding.fit.mean(-1)[:,None,None]
        return replace(native,pathways=torch.lerp(paths,binding.links,confidence))

    def disagreement(self, binding, x):
        if binding is None or binding.moments is None or not self.curiosity:
            return None
        raw = features(x)
        z = raw[:,:,self.columns]
        expectation = forecast(binding.weights,raw)
        energy = torch.einsum("btpi,bopij,btpj->bto",z,binding.moments,z)
        variance = (energy-expectation.square()).clamp(0.,1.)
        return (variance*binding.fit[:,None]).sum(-1)/binding.gain.sum(-1,keepdim=True).clamp_min(1.)
