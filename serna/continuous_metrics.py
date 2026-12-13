"""Grade read-only probes in a continuous sequence of simulated worlds."""
import torch


BUDGETS = (0, 1, 2, 4, 8, 16)


@torch.no_grad()
def grade(scores, truth, active):
    """Score focal, side and whole-state predictions across parallel streams.

    Each lane has one focal output in active[:, 0]. A score above zero
    predicts a toggle. Threshold time is the first measured budget from
    which at least 75% accuracy holds through the final probe. Misses count
    as 17 in the restricted mean. The below-75 subgroup excludes lanes
    already above or at threshold on arrival.
    """
    if not all(isinstance(x, torch.Tensor) and x.device.type == "cpu"
               for x in (scores, truth, active)):
        raise ValueError("Expected CPU tensors")
    if (scores.ndim != 4 or not len(scores) or scores.shape[1:] != (len(BUDGETS), 32, 12)
            or not scores.is_floating_point() or not scores.isfinite().all()):
        raise ValueError("Expected finite floating-point scores for all probe budgets")
    lanes = len(scores)
    if (truth.shape != (lanes, 32, 12) or truth.is_complex()
            or truth.dtype in (torch.bool, torch.uint8)
            or not ((truth == 1) | (truth == -1)).all()):
        raise ValueError("Expected signed change keys for all probes")
    if (active.shape != (lanes, 3) or active.dtype != torch.long
            or not ((active >= 0) & (active < 12)).all()
            or (active.sort().values.diff() == 0).any()):
        raise ValueError("Expected three distinct output indices per lane")

    correct = (scores > 0) == (truth[:, None] > 0)
    selected = correct.gather(-1, active[:, None, None].expand(-1, len(BUDGETS), 32, -1))
    focal = selected[..., 0].double().mean(2)
    curve = focal.mean(0)
    early = float(curve[1:5].mean())

    # A temporary dip invalidates every earlier threshold crossing.
    censor = BUDGETS[-1] + 1
    times = focal.new_full((lanes,), censor)
    sustained = torch.ones_like(times, dtype=torch.bool)
    for j in reversed(range(len(BUDGETS))):
        sustained &= focal[:, j] >= .75
        times[sustained] = BUDGETS[j]
    below = times[focal[:, 0] < .75]
    return dict(
        curve=curve.tolist(),
        early=early,
        lift=early - float(curve[0]),
        learn=float(curve[2:5].mean() - curve[1]),
        side=selected[..., 1:].double().mean((0, 2, 3)).tolist(),
        exact=correct.all(-1).double().mean((0, 2)).tolist(),
        reached75=float((times < censor).double().mean()),
        examples75=float(times.mean()),
        below75_count=len(below),
        below75_examples75=float(below.mean()) if len(below) else None,
        below75_reached75=float((below < censor).double().mean()) if len(below) else None,
    )
