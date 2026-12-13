"""Lock sequential exploration choices and predictions before grading."""
from copy import deepcopy

import torch

from .circuit_panels import pack
from .circuit_world import BITS


@torch.no_grad()
def inquire(net, table, x, y, q, seed=76243):
    """Run one batch of independent buttons with four shared initial readings.

    Each fixed-budget policy chooses four further experiments from the same
    pool of sixteen, without replacement. The elective policy follows the
    learned policy up to its first stop. The matched control uses the same
    number of random moves per row. Neither can see post-stop information.
    Choice indices refer to columns of x, including the initial offset.
    """
    if (x.ndim != 3 or x.shape != y.shape or x.shape[1:] != (20, BITS)
            or q.ndim != 3 or len(q) != len(x) or q.size(-1) != BITS or not q.size(1)
            or not len(x) or x.device != y.device or x.device != q.device):
        raise ValueError("Expected aligned 20-step histories and queries")
    rows = torch.arange(len(x), device=x.device)
    random = torch.Generator(device="cpu").manual_seed(seed)
    priorities = torch.rand((len(x), 16), generator=random).to(x.device)
    finite = []

    def answer(state):
        scores = net.predict(state, q, table)
        finite.append(scores.isfinite().all())
        return pack(torch.where(scores > 0, -q, q)).short()

    base, _ = net.observe(net.empty(len(x)), x[:, :4], y[:, :4], table)
    result = {"initial": answer(base)}
    gains, proceed = [], []
    for policy in ("learned", "random", "uncertainty"):
        # The monitor updates its calibration counts in place during observe.
        state = deepcopy(base)
        remaining = torch.arange(4, 20, device=x.device).expand(len(x), -1)
        choices, prefixes = [], [result["initial"]]
        for _ in range(4):
            candidates = x[rows[:, None], remaining]
            if policy == "learned":
                logits, estimated = net.options(state, candidates, table)
                finite.extend((logits.isfinite().all(), estimated.isfinite().all()))
                pick = logits[:, :-1].argmax(1)
                proceed.append(logits.argmax(1) != remaining.size(1))
                gains.append(estimated[rows, pick])
            elif policy == "random":
                pick = priorities.gather(1, remaining - 4).argmax(1)
            else:
                pred = net.predict(state, candidates, table)
                finite.append(pred.isfinite().all())
                pick = pred.abs().mean(-1).argmin(1)
            selected = remaining[rows, pick]
            choices.append(selected)
            # Only the chosen outcome is revealed. Preserve original order
            # for all remaining options, including ties.
            state, _ = net.observe(state, x[rows, selected][:, None],
                                   y[rows, selected][:, None], table)
            j = torch.arange(remaining.size(1)-1, device=x.device)
            remaining = remaining.gather(1, j + (j >= pick[:, None]).long())
            prefixes.append(answer(state))
        result[policy] = prefixes[-1]
        result[policy+"_choices"] = torch.stack(choices, 1)
        if policy == "learned":
            result["steps"] = torch.stack(proceed, 1).cumprod(1).sum(1)
            result["gains"] = torch.stack(gains, 1)
            result["elective"] = torch.stack(prefixes, 1)[rows, result["steps"]]
        if policy == "random":
            result["matched"] = torch.stack(prefixes, 1)[rows, result["steps"]]
    if not torch.stack(finite).all():
        raise FloatingPointError("Nonfinite inquiry prediction or action score")
    return {name: tensor.contiguous().cpu() for name, tensor in result.items()}
