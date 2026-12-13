"""Reference learners for a fresh task. Only observed states may teach them."""
import torch

from .circuit_baselines import fit
from .relay_tables import predictions
from .subconscious import effect, features, forecast


# Fixed before the benchmark, from the earlier hybrid comparison's practice run.
SGD_RATE = .01


@torch.no_grad()
def predict(x, y, q, budgets=(1, 2, 4, 8, 16)):
    """Return signed change scores [world, budget, query, output] on CPU.

    x and y are signed before/after sensor readings. Each independent world
    gets zero initial weights. No query feedback or cross-world state is used.
    """
    budgets = tuple(budgets)
    if (x.ndim != 3 or x.shape != y.shape or not budgets
            or any(type(n) is not int or not 0 <= n <= x.size(1) for n in budgets)
            or any(b <= a for a,b in zip(budgets,budgets[1:]))):
        raise ValueError("Expected increasing observation budgets within the visible history")
    curves = {}
    previous = 0
    for stop in budgets:
        a,b = x[:,:stop],y[:,:stop]
        scores = predictions(a,b,q)
        if not curves:
            query = features(q.float())
            weights = query.new_zeros(len(q),q.size(-1),query.size(-1))
        if stop:
            scores["ridge"] = effect(q.float(),fit("ridge",a.float(),b.float())(q))
        else:
            scores["ridge"] = -torch.ones_like(q,dtype=torch.float32)

        # Analytic logistic SGD, identical objective to hybrid_comparison._sgd.
        # This works inside inference_mode and updates once per reading, even
        # when the requested checkpoints skip intermediate observations.
        cues = features(a[:,previous:].float())
        targets = effect(a[:,previous:].float(),b[:,previous:].float())
        for cue,target in zip(cues.unbind(1),targets.unbind(1),strict=True):
            step = target * torch.sigmoid(-forecast(weights,cue)*target)
            weights.add_(step[...,None] * cue[:,None,:],alpha=SGD_RATE)
        scores["sgd"] = forecast(weights,query)
        previous = stop
        for name,value in scores.items():
            curves.setdefault(name,[]).append(value)
    return {name:torch.stack(values,1) for name,values in curves.items()}
