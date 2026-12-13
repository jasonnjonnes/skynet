"""Optional fast weights binding sensory patterns to active local connections."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .association_trial import delta_write
from .subconscious import features


@dataclass(frozen=True)
class Recollection:
    weights: torch.Tensor
    strength: torch.Tensor

    def fork(self, rows):
        return Recollection(self.weights[rows],self.strength[rows])


@dataclass(frozen=True)
class SensoryLinks:
    # A fixed random projection shared by lanes and an independent plastic
    # matrix per lane. No list of past events, assignments or labels here.
    projection: torch.Tensor
    links: torch.Tensor

    @classmethod
    def empty(cls, active, width=2048):
        batch, outputs, inputs = active.shape
        rng = torch.Generator(device="cpu").manual_seed(81539)
        projection = torch.randn(inputs-1,width,device="cpu",generator=rng).to(active)
        return cls(projection,active.new_zeros(batch,width,width+outputs*inputs))

    def fork(self, rows):
        return SensoryLinks(self.projection,self.links.index_select(0,rows))

    def code(self, sensory):
        # Zero denotes an absent feature. Products involving it vanish too.
        direction = F.normalize(features(sensory.float())[...,1:],dim=-1)
        firing = F.relu(direction @ self.projection - 1.5)
        return F.normalize(firing-firing.mean(-1,keepdim=True),dim=-1)

    @torch.no_grad()
    def bind(self, sensory, counts, active):
        """Associate coactive cues with the current unassisted neural draft.

        Revisit only the span inferred so far. Repeatedly coactive cues
        reinforce their projection by correcting the residual association.
        """
        lengths = counts.flatten().long()
        n = int(lengths.max())
        if not 1<=n<=sensory.size(1) or (lengths<1).any():
            raise ValueError("Invalid inferred span")
        keys = self.code(sensory[:,-n:])
        valid = torch.arange(n,0,-1,device=keys.device)[None,:]<=lengths[:,None]
        values = active.flatten(1)[:,None].expand(-1,n,-1)
        residual = torch.cat((keys,values),-1) - keys @ self.links
        correction = delta_write(keys,residual,.5*valid[...,None].to(keys))
        return SensoryLinks(self.projection,self.links+correction)

    @torch.no_grad()
    def patterns(self, sensory, *, complete=False):
        """Independent hypotheses. One internal reactivation retains the cue."""
        if (sensory.ndim!=3 or len(sensory)!=len(self.links) or sensory.size(1)<1
                or not ((sensory==0)|(sensory==1)|(sensory==-1)).all()):
            raise ValueError("Expected a batch of partially observed signed inputs")
        keys = self.code(sensory)
        width = keys.size(-1)
        read = keys @ self.links
        echo,weights = read[...,:width],read[...,width:]
        evidence = (echo*keys).sum(-1)
        if complete:
            # The echo activates other linked patterns. Anchor it to the actual
            # input and keep familiarity tied to the first, unassisted match.
            echoed = F.normalize(keys + echo, dim=-1)
            weights = echoed @ self.links[..., width:]
        # Same initial familiarity gate as SpanWriter.read.
        # This is a read strength, not a probability of being correct.
        confidence = (15*(evidence-.5)).sigmoid()*(evidence>0)
        return weights, confidence, evidence

    @torch.no_grad()
    def evoke(self, sensory, *, complete=False):
        """Content-only read. No outcomes, raw history, test inputs or task index."""
        weights, confidence, _ = self.patterns(sensory, complete=complete)
        total = confidence.sum(1,keepdim=True)
        mixture = confidence / total.clamp_min(1.e-8)
        recovered = (mixture[:,None] @ weights).squeeze(1)
        strength = (mixture*confidence).sum(1,keepdim=True)
        return Recollection(recovered.unflatten(1,(sensory.size(-1),-1)),strength)
