"""Score fresh writers on balanced tasks, with training seeds as replicates."""
import torch

from .learner_worlds import NOVEL, PRACTICE


BUDGETS = (1, 2, 4, 8, 16)


@torch.no_grad()
def grade(outputs, panel):
    """Positive scores predict a change. Average indicators within each world first.

    At least 75% must hold at every measured budget from the first qualifying
    budget through 16. A failure is right-censored and assigned 17 in the
    restricted mean. This does not estimate how many examples it really needs.
    """
    n = len(panel.families)
    active = panel.active.cpu()
    truth = panel.truth.cpu()
    if (not n or active.shape != (n, 3) or active.dtype != torch.long
            or not ((active >= 0) & (active < 12)).all()
            or (active.sort().values.diff() == 0).any()
            or truth.shape != (n, 32, 12) or not (truth.abs() == 1).all()
            or not set(panel.families).issubset(NOVEL + PRACTICE)):
        raise ValueError("Expected signed probe keys and three distinct active outputs per world")

    def correct(key, steps):
        logits = outputs[key].cpu()
        if steps == 1:
            logits = logits.unsqueeze(1)
        if logits.shape != (n, steps, 32, 12) or not logits.isfinite().all():
            raise ValueError(f"Invalid {key} forecasts")
        hits = (logits > 0) == (truth[:, None] > 0)
        chosen = hits.gather(-1, active[:, None, None].expand(-1, steps, 32, -1))
        return chosen.double().mean((2, 3)), hits.all(-1).double().mean(2)

    curve, exact = correct("scores", len(BUDGETS))
    early = curve[:, :-1].mean(1)
    retention = {key: correct(key, 1)[0][:, 0] for key in ("slow", "interference")
                 if key in outputs}
    # Walking backwards replaces the candidate time with every earlier
    # qualifying budget until the first failure ends the sustained streak.
    censor = BUDGETS[-1] + 1
    examples = torch.full((n,), censor, dtype=torch.float64, device="cpu")
    streak = torch.ones(n, dtype=torch.bool, device="cpu")
    for j in reversed(range(len(BUDGETS))):
        streak &= curve[:, j] >= .75
        examples[streak] = BUDGETS[j]

    groups = {"novel": NOVEL, "familiar": PRACTICE}
    groups.update({k: (k,) for k in NOVEL + PRACTICE})
    result = {}
    for name, kinds in groups.items():
        rows = [i for i, k in enumerate(panel.families) if k in kinds]
        if rows:
            result[name] = dict(
                early=early[rows].mean().item(), per_world=early[rows].tolist(),
                curve=curve[rows].mean(0).tolist(), exact=exact[rows].mean(0).tolist(),
                reached75=(examples[rows] < censor).double().mean().item(),
                examples75=examples[rows].mean().item(),
                **{key: values[rows].mean().item() for key, values in retention.items()})
    return result


def contrast(a, b):
    """Paired seed means, a minus b. Few seeds give descriptive bounds only.

    Resample whole matched training runs. A single run yields identical endpoints,
    since resampling one seed cannot estimate variation between training runs.
    """
    left, right = (torch.tensor(s, dtype=torch.float64, device="cpu") for s in (a, b))
    if (left.ndim != 1 or not left.numel() or left.shape != right.shape
            or not left.isfinite().all() or not right.isfinite().all()):
        raise ValueError("Expected nonempty aligned lists of finite training-seed scores")
    diff = left - right
    rng = torch.Generator(device="cpu").manual_seed(1095381)
    draws = torch.randint(len(diff), (10000, len(diff)), generator=rng, device="cpu")
    means = diff[draws].mean(1)
    low, high = means.quantile(diff.new_tensor([.025, .975])).tolist()
    return dict(mean=diff.mean().item(), by_seed=diff.tolist(), low=low, high=high)
