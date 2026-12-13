"""Estimate the gain from choosing a reading before seeing its outcome."""
import torch
from torch import nn
from torch.nn import functional as F

from .subconscious import Synapses, forecast
from .world_drive import DEFAULT_COST, _features
from .world_learner import Stream


def fork(state, rows):
    """Independent forks, including the recurrent verifier and regional traces."""
    if rows.ndim != 1 or rows.dtype != torch.long:
        raise ValueError("Select rows with a one-dimensional LongTensor")
    native = type(state.native)(**{
        k:v.index_select(int(k=="recurrence"),rows)
        for k,v in vars(state.native).items() if v is not None})
    mem = Synapses(*(v.index_select(0,rows) for v in state.memory.tensors()))
    monitor = state.monitor.fork(rows)
    experience = state.experience.fork(rows) if state.experience is not None else None
    retrieval = state.retrieval.fork(rows) if state.retrieval is not None else None
    return Stream(mem, native, monitor, state.context[rows], state.relation[rows],
                  state.concepts[rows], state.depth[rows], state.events, experience, retrieval,
                  state.binding.fork(rows) if state.binding is not None else None,
                  state.working.fork(rows) if state.working is not None else None)


@torch.no_grad()
def beliefs(net, state, candidates, table):
    """Use all device predictions, including the regional concept correction."""
    cues = net.cues(candidates,table,state.context)
    fast = net._read(state,candidates,cues)
    slow = net._read(state,candidates,cues,True)
    disagreement = net.disagreement(state,candidates,table)
    return prediction_features(state,cues,fast,slow,disagreement)


@torch.no_grad()
def prediction_features(state, cues, fast, slow, disagreement=None):
    """Also usable for incomplete sensory hypotheses without a table lookup."""
    raw = _features(state.memory,cues)
    # Symmetric statistics over devices. No hidden laws, button IDs or answers.
    margin = fast.abs()
    conflict = (fast-slow).abs().mean(-1)
    if disagreement is not None:
        conflict = conflict + disagreement
    signals = torch.stack([
        margin.mean(-1), margin.amin(-1), margin.amax(-1),
        margin.std(-1,unbiased=False), slow.abs().mean(-1),
        conflict, (fast>0).float().mean(-1),
        F.logsigmoid(margin).sum(-1), F.logsigmoid(slow.abs()).sum(-1),
        forecast(state.relation,cues).abs().mean(-1),
    ],-1)
    return torch.cat([raw,signals],-1)


class ReadingValue(nn.Module):
    """Candidate score in expected exact-answer probability, relative to stop."""
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(31))
        self.register_buffer("scale",torch.ones(31))
        self.value = nn.Sequential(nn.Linear(31,48),nn.SiLU(),nn.Linear(48,24),
                                   nn.SiLU(),nn.Linear(24,1))

    @torch.no_grad()
    def normalize(self, inputs):
        self.center.copy_(inputs.mean((0,1)))
        self.scale.copy_(inputs.std((0,1),unbiased=False).clamp_min(1e-3))

    def forward(self, inputs):
        z = ((inputs-self.center)/self.scale).clamp(-6,6)
        return self.value(z).squeeze(-1)*.1

    def options(self, net, state, candidates, table, cost=DEFAULT_COST):
        gain = self(beliefs(net,state,candidates,table))-cost
        return F.pad(gain/.01,(0,1)), gain


def objective(pred, truth, ranked):
    """Fit the absolute scale for stopping and compare alternatives within a row."""
    if pred.ndim != 2 or pred.shape != truth.shape or pred.size(1)<2:
        raise ValueError("Expected at least two aligned choices per starting state")
    truth = truth.detach()
    absolute = ((pred-truth)/.1).square().mean()
    if not ranked:
        return absolute
    gap = truth.unsqueeze(2)-truth.unsqueeze(1)
    difference = pred.unsqueeze(2)-pred.unsqueeze(1)
    # Weight a reversal by how much it costs. Equal outcomes are uninformative.
    weight = gap.abs()
    loss = F.softplus(-gap.sign()*difference/.05)
    return absolute + (weight*loss).sum()/weight.sum().clamp_min(1.e-8)
