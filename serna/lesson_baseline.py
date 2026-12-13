"""Read-only per-output correlation control with a fresh fit each lesson."""
import torch

from .subconscious import effect, features


@torch.no_grad()
def correlation(w):
    """Use only visible examples and probe inputs, for every output equally.

    For each budget, choose the signed sensor or pair product with the
    largest absolute dot product against that output's observed change.
    Ties go to the first feature. Zero means no evidence. This simple
    control gets the lesson boundary and stores no earlier lessons.
    """
    study = features(w.x.cpu())[..., 1:]
    probe = features(w.q.cpu())[..., 1:]
    observed = effect(w.x.cpu(), w.y.cpu())
    predictions = []
    for n in (0, 1, 2, 4, 8, 16):
        correlations = observed[:, :n].transpose(1, 2) @ study[:, :n]
        selected = correlations.abs().argmax(-1)
        sign = correlations.gather(-1, selected[..., None]).squeeze(-1).sign()
        call = probe.gather(-1, selected[:, None].expand(-1, probe.size(1), -1))
        predictions.append(call * sign[:, None])
    return torch.stack(predictions, 1)
