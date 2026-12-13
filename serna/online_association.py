"""Optional online report selection directly from a regional Serena speech event."""
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from .learned_scope import AssociationReader
from .scope_experience import index, observe_bank


class OnlineAssociation(nn.Module):
    """A learned association head with one local reliability weight per instance."""
    def __init__(self, center, reader):
        super().__init__()
        self.reader = reader
        self.register_buffer("center", center.clone())
        self.register_buffer("evidence", torch.zeros((),device=center.device))
        self.register_buffer("precision", torch.tensor(.01,device=center.device))
        self.eval().requires_grad_(False)

    @classmethod
    def from_run(cls, directory, seed=7):
        state = load_file(directory/"readers.safetensors")
        key = str(seed)+".native."
        center = state[key+"center"]
        reader = AssociationReader(center.numel())
        reader.load_state_dict({k[len(key):]:v for k,v in state.items()
                                if k.startswith(key) and k!=key+"center"})
        return cls(center,reader)

    @torch.inference_mode()
    def forward(self, hidden, valid, indices, *, muted=False):
        """One index triple per row selects question, first report, second report."""
        bank = F.normalize(hidden.float()-self.center,dim=-1)*valid[...,None]
        score = self.reader.difference(bank,valid,indices,muted=muted).tanh()
        if not score.isfinite().all():
            raise ArithmeticError("Nonfinite association")
        choice = ((self.evidence/self.precision)*score < 0).long()
        return choice,score

    @torch.inference_mode()
    def read(self, model, tokenizer, rows):
        """Read raw triples with a fresh regional state per distinct text."""
        texts,refs = index({"input":rows})
        bank = observe_bank(model,tokenizer,texts)
        dev = self.center.device
        return self(bank["native"].to(dev),bank["mask"].to(dev),refs["input"].to(dev))

    @torch.no_grad()
    def feedback(self, score, choice, reward):
        """Update from one returned score, the selected side and its scalar reward."""
        if choice not in (0,1) or not 0 <= reward <= 1:
            raise ValueError("Expected one binary choice and a reward in [0,1]")
        x = torch.as_tensor(score,device=self.center.device).detach().reshape(())
        if not torch.isfinite(x):
            raise ValueError("Invalid association score")
        self.evidence.add_(x*(1-2*choice)*(2*reward-1))
        self.precision.add_(x.square())
