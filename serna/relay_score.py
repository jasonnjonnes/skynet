"""Grade sealed forecasts. Variants and probes share a world and stay paired."""
import torch


@torch.no_grad()
def grade(scores, truth, active):
    """Scores above zero predict a toggle. All returned accuracies are fractions."""
    if (scores.ndim != 4 or scores.shape[1:] != (2,32,12) or not len(scores)
            or truth.shape != scores.shape or active.shape != (len(scores),)
            or any(t.device.type != "cpu" for t in (scores,truth,active))
            or active.dtype != torch.long or not ((active >= 0) & (active < 12)).all()
            or not scores.isfinite().all() or not ((truth == 1) | (truth == -1)).all()):
        raise ValueError("Expected finite CPU scores, signed keys and one output per world")
    world = torch.arange(len(scores))
    key = truth[world,:,:,active] > 0
    if ((key[:,0,:16] == key[:,1,:16]).any() or (key[:,0,16:] != key[:,1,16:]).any()
            or (key[:,:,::2] == key[:,:,1::2]).any()):
        raise ValueError("Mismatched counterfactual or adjacent probe pairs")
    pred = scores > 0
    answer = pred[world,:,:,active]
    correct = answer == key
    primary = correct[:,:,:16]
    per_world = primary.double().mean((1,2))
    return dict(primary=per_world.mean().item(), per_world=per_world.tolist(),
                control=correct[:,:,16:].double().mean().item(),
                exact=(pred == (truth > 0)).all(-1).double().mean().item(),
                both=primary.all(1).double().mean().item(),
                changed=(answer[:,0,:16] != answer[:,1,:16]).double().mean().item(),
                adjacent=primary.reshape(-1,2).all(-1).double().mean().item())


def delta(a, b):
    """Paired difference a minus b with 95% percentile bounds over whole worlds."""
    left, right = (torch.tensor(r["per_world"],dtype=torch.double) for r in (a,b))
    if left.ndim != 1 or left.shape != right.shape or not left.numel():
        raise ValueError("Expected aligned nonempty per-world scores")
    diff = left - right
    rng = torch.Generator().manual_seed(823721)
    index = torch.randint(len(diff),(10000,len(diff)),generator=rng)
    samples = diff[index].mean(1)
    low, high = samples.quantile(diff.new_tensor([.025,.975])).tolist()
    return dict(mean=diff.mean().item(),low=low,high=high)
