"""Test a lasting world prior after a reset and without any skill library.

One stationary law per seed makes a zero-observation prediction meaningful.
Study, its promotion checks, transfer support and all exam questions occupy
disjoint positions of one input permutation. The trainer receives only study().
All prior and subsequent checkpoints take the same exam, without feedback.
"""
from hashlib import sha256

import torch
from torch.nn import functional as F

from .circuit_panels import unpack
from .skill_progress import _frozen


GROUPS = ("repeat", "related", "recombined", "extension", "novel")
BUDGETS = (0, 4, 8, 12, 16)
_CYCLES, _BATCH, _STREAMS = 4, 12, 8
_READINGS, _CHECKS, _QUESTIONS = 32, 16, 24
_STUDY = _CYCLES * _BATCH * (_READINGS + _CHECKS)


def _domain(seed):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Use a nonnegative 63-bit integer seed")
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(12, generator=g)
    signs = torch.randint(2, (5,), generator=g).float() * 2 - 1
    return order, signs, torch.randperm(4096, generator=g)


def _outcome(x, sources, signs, destinations, *, selector=False):
    """Return the observed next state. Only the examiner sees the wiring."""
    signals = x.gather(-1, sources[:, None].expand(-1, x.size(1), -1))
    a,b,c,d,e = (signals * signs[:, None]).unbind(-1)
    last = (d > 0) & (e > 0)
    if selector:
        last = torch.where(a > 0, b > 0, d > 0)
    flip = torch.stack((a > 0, b*c > 0, last), -1)
    dest = destinations[:, None].expand_as(flip)
    old = x.gather(-1, dest)
    return x.scatter(-1, dest, torch.where(flip, -old, old))


def study(*, seed, cycle, batch=12, device="cpu"):
    """Return (x, y, q, truth) with 32 readings and 16 fresh checks per row.

    Cycles 1..4 each draw from a dedicated block of 12 rows. A smaller
    batch does not move any subsequent block or exam into the study pool.
    All study rows and cycles use the same signed switch, parity and AND.
    """
    if (type(cycle) is not int or not 1 <= cycle <= _CYCLES
            or type(batch) is not int or not 1 <= batch <= _BATCH):
        raise ValueError("Use cycles 1..4 and a study batch of 1..12")
    order, signs, codes = _domain(seed)
    pool = codes[:_STUDY].view(_CYCLES, _BATCH, _READINGS + _CHECKS)
    x = unpack(pool[cycle-1, :batch])
    y = _outcome(x, order[:5].expand(batch, -1), signs.expand(batch, -1),
                 order[9:].expand(batch, -1))
    return tuple(t.clone().to(device) for t in (
        x[:, :_READINGS], y[:, :_READINGS], x[:, _READINGS:], y[:, _READINGS:]))


def _exam(seed, n):
    if type(n) is not int or not 1 <= n <= _STREAMS:
        raise ValueError("Use 1..8 streams per panel")
    order, signs, codes = _domain(seed)
    g = torch.Generator().manual_seed(seed ^ 0x3571A11)
    width = BUDGETS[-1] + _QUESTIONS
    total = len(GROUPS) * _STREAMS * width
    panel = codes[_STUDY:_STUDY+total].view(len(GROUPS), _STREAMS, width)
    x = unpack(panel[:, :n])
    fresh = order[5:9][torch.rand(_STREAMS, 4, generator=g).argsort(-1)[:n]]
    polarities = torch.randint(2, (_STREAMS, 5), generator=g)[:n].float()*2-1
    src = order[:5].expand(n, -1)
    dest = order[9:].expand(n, -1)
    base = signs.expand(n, -1)
    # The replacement AND uses two previously unused sensors. The selector
    # introduces a three-input relation built from previously seen inputs.
    # Recombination relocates all three functions to new output positions.
    # Novel keeps the original destinations but changes every dependency.
    layouts = (
        (src, base, dest),
        (torch.cat((src[:,:3], fresh[:,:2]), 1),
         torch.cat((base[:,:3], polarities[:,3:]), 1), dest),
        (src, base, fresh[:,:3]),
        (src, base, dest),
        (torch.cat((fresh, src[:,:1]), 1), polarities, dest),
    )
    outcomes, focus = [], []
    for name, inputs, (sensors, odds, targets) in zip(GROUPS, x, layouts, strict=True):
        outcomes.append(_outcome(inputs, sensors, odds, targets, selector=name=="extension"))
        # Grade the newly introduced rule separately. A known pair of rules
        # can raise whole-state accuracy without learning the new one faster.
        focus.append(targets[:,2:] if name in ("related","extension") else targets)
    states, responses = x.flatten(0,1), torch.cat(outcomes)
    k = BUDGETS[-1]
    return states[:,:k].clone(), responses[:,:k].clone(), states[:,k:].clone(), responses[:,k:].clone(), focus


def _identity(*panels):
    digest = sha256()
    for t in panels:
        digest.update(t.contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def evaluate(net, table, *, seed, n=8):
    """Take one fixed, library-free exam. No prior stream or teacher input.

    Each independent stream starts empty and predicts at budget zero before
    any observations. Subsequent readings follow a fixed random order. The
    model sees only those labeled readings and unlabeled query states.
    Hidden answers and row indices used for
    grading never enter the model. Scores are exact 12-bit accuracy, mean
    per-bit log probability, and accuracy on the focal output(s) alone.
    """
    x, y, q, truth, focus = _exam(seed, n)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed ^ 0x5126AB))
    readings, observed, questions = (t[order].to(table.device) for t in (x,y,q))
    forecasts = []
    with _frozen(net, allow_unbound=True):
        net.skills = None
        state = net.empty(len(x))
        previous = 0
        for k in BUDGETS:
            if k:
                state,_ = net.observe(state, readings[:,previous:k], observed[:,previous:k], table)
            forecasts.append(net.predict(state, questions, table).clone())
            previous = k
    scores = torch.stack(forecasts, 1).float().cpu()[order.argsort()]
    if scores.shape != (len(x), len(BUDGETS), _QUESTIONS, 12) or not scores.isfinite().all():
        raise FloatingPointError("Expected finite logits for every question and output")
    results = dict(seed=seed, n=n, questions=_QUESTIONS, budgets=list(BUDGETS),
                   panel_sha256=_identity(x, y, q, truth, *focus))
    effects = (-q * truth)[:, None]
    correct = (scores > 0) == (effects > 0)
    exact = correct.all(-1)
    logscore = F.logsigmoid(effects * scores).double()
    for j,name in enumerate(GROUPS):
        ix = slice(j*n,(j+1)*n)
        masks = (exact[ix].long() << torch.arange(_QUESTIONS)).sum(-1).T
        target = focus[j][:,None,None].expand(-1,len(BUDGETS),_QUESTIONS,-1)
        right = correct[ix].gather(-1,target)
        active = effects[ix].expand_as(correct[ix]).gather(-1,target) > 0
        accuracy = exact[ix].double().mean((0,2))
        target_accuracy = right.double().mean((0,2,3))
        results[name] = dict(
            accuracy=accuracy.tolist(), auc=accuracy[1:].mean().item(),
            logscore=logscore[ix].mean((0,2,3)).tolist(),
            target_accuracy=target_accuracy.tolist(), target_auc=target_accuracy[1:].mean().item(),
            target_logscore=logscore[ix].gather(-1,target).mean((0,2,3)).tolist(),
            target_no_change=(~active[:,0]).double().mean().item(),
            no_change=(q[ix] == truth[ix]).all(-1).double().mean().item(),
            correct=masks.tolist())
    return results


def compare(before, after):
    """Paired changes in fractions and nats. AUC excludes the zero-shot point."""
    for key in ("seed","n","questions","budgets","panel_sha256"):
        if before[key] != after[key]:
            raise ValueError("Use identical transfer panels and observation budgets")
    deltas = {}
    for name in GROUPS:
        a,b = before[name],after[name]
        entry = {key:[new-old for old,new in zip(a[key],b[key],strict=True)]
                 for key in ("accuracy","target_accuracy","logscore","target_logscore")}
        entry.update(auc=b["auc"]-a["auc"],target_auc=b["target_auc"]-a["target_auc"])
        entry["wins"],entry["losses"] = [],[]
        for old,new in zip(a["correct"],b["correct"],strict=True):
            entry["wins"].append(sum((y & ~x).bit_count() for x,y in zip(old,new,strict=True)))
            entry["losses"].append(sum((x & ~y).bit_count() for x,y in zip(old,new,strict=True)))
        deltas[name] = entry
    return deltas
