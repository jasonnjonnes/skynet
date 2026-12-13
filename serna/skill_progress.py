"""Small fixed exams around independently scheduled sleep generations.

Use prime(net, table, phase="A"), then evaluate(net, table) at each checkpoint.
Prime B to introduce conflict, and A2 to revisit A with fresh examples. Pass
ordered exam records to summarize(). Never feed exam scores into sleep, model
selection or promotion. The exam is repeated for pairing across checkpoints.
"""

from contextlib import contextmanager

import torch

from .circuit_baselines import predict
from .circuit_exam import local_table
from .circuit_panels import unpack
from .world_skills import WorldSkills


GROUPS = ("familiar", "conflict", "compound")
BUDGETS = (4, 5, 6, 7, 8)
WRITER_GROUPS = ("switch", "parity", "conjunction", "compound")


def _laws(seed, n):
    if type(n) is not int or not 1 <= n <= 12 or type(seed) is not int:
        raise ValueError("Use an integer seed and 1 to 12 tasks per group")
    g = torch.Generator().manual_seed(seed)
    # A separate permutation for every task. Disjoint inputs, selectors and
    # destinations within each task ensure all three changes are observable.
    indices = torch.rand(2, n, 12, generator=g).argsort(-1)
    signs = torch.randint(2, (2, n, 1, 3), generator=g).float() * 2 - 1
    return indices, signs, torch.randperm(4096, generator=g)


def _outcome(x, indices, signs, group):
    c = int(group == "compound")
    order = indices[c, :, None].expand_as(x)
    a, b, selector, dest = order.split(3, -1)
    u, v = x.gather(-1, a), x.gather(-1, b)
    if c:
        # Each output toggles on one of two signed sources selected by a
        # third input. This requires the four terms u + v + s*u - s*v.
        # No single public feature or two-input table can express the rule.
        signal = torch.where(x.gather(-1, selector) > 0, u, v)
    else:
        parity = (torch.arange(len(x))[:, None, None] + torch.arange(3)) % 2
        signal = torch.where(parity.bool(), u * v, u)
        if group == "conflict":
            # B reverses one rule under the same inputs. Two are preserved.
            signal[..., 0].neg_()
    return x.scatter(-1, dest, -signal * signs[c] * x.gather(-1, dest))


def study(seed=3217, n=12, phase="A"):
    """CPU study (x, y, q, truth). 32 readings and 16 promotion probes.

    All three phases and every exam support and query draw from nonoverlapping
    slices of one permutation. No compound examples are part of study.
    """
    if phase not in ("A", "B", "A2"):
        raise ValueError("Study phase must be A, B or A2")
    indices, signs, codes = _laws(seed, n)
    start = ("A", "B", "A2").index(phase) * n * 48
    x = unpack(codes[start:start+n*48].view(n, 48))
    y = _outcome(x, indices, signs, "conflict" if phase == "B" else "familiar")
    return x[:, :32], y[:, :32], x[:, 32:], y[:, 32:]


def _exam(seed, n):
    indices, signs, codes = _laws(seed, n)
    x = unpack(codes[3*n*48:3*n*(48+52)].view(3*n, 52))
    y = torch.cat([_outcome(part, indices, signs, group)
                   for part, group in zip(x.split(n), GROUPS, strict=True)])
    return x[:, :20], y[:, :20], x[:, 20:], y[:, 20:]


@contextmanager
def _frozen(net, *, allow_unbound=False):
    if net.skills is None and not allow_unbound:
        raise ValueError("Bind a skill library before the experiment")
    bank = net.skills
    # A trainer may keep some modules frozen in eval mode during sleep.
    modes = [(m, m.training) for m in net.modules()]
    try:
        net.eval()
        yield bank
    finally:
        net.skills = bank
        for module, mode in modes:
            module.training = mode


def _writer_exam(seed, n):
    if type(n) is not int or not 1 <= n <= 12 or type(seed) is not int:
        raise ValueError("Use an integer seed and 1 to 12 tasks per family")
    # Independent of both study and the recurring A-B-A panel. Draw fresh
    # signed laws with disjoint inputs across every support and query row.
    g = torch.Generator().manual_seed(seed ^ 0x71726974)
    size = len(WRITER_GROUPS) * n
    x = unpack(torch.randperm(4096, generator=g)[:size*48].view(size, 48))
    order = torch.rand(size, 1, 12, generator=g).argsort(-1).expand_as(x)
    signs = torch.randint(2, (size, 1, 9), generator=g).float() * 2 - 1
    visible = x.gather(-1, order[..., :9]) * signs > 0
    a, b, c = visible.view(4, n, 48, 9).split(3, -1)
    change = torch.cat((a[0], a[1] ^ b[1], a[2] & b[2], torch.where(c[3], a[3], b[3])))
    dest = order[..., 9:]
    old = x.gather(-1, dest)
    y = x.scatter(-1, dest, torch.where(change, -old, old))
    return x[:, :16], y[:, :16], x[:, 16:], y[:, 16:]


@torch.no_grad()
def writer_curve(net, table, *, seed, n=12, compose=True):
    """Probe a frozen writer on fresh laws, with optional composition and no recall.

    Reuse the same independent seed across checkpoints. Every arm observes
    four identical blocks of four readings. Logscore is the mean per-bit
    log probability of the true effect in nats (higher is better). Accuracy
    requires all twelve output bits to match. No exam outcomes reach observe.
    """
    x, y, q, truth = _writer_exam(seed, n)
    x, y, queries = (t.to(table.device) for t in (x, y, q))
    forecasts = []
    with _frozen(net, allow_unbound=True) as bank:
        net.skills = WorldSkills(bank.space if bank is not None else "writer-curve", compose=compose)
        state = net.empty(len(x))
        for a, b in zip(x.split(4, 1), y.split(4, 1), strict=True):
            state, _ = net.observe(state, a, b, table)
            forecasts.append(net.predict(state, queries, table))
    scores = torch.stack(forecasts, 1).float().cpu()
    if not scores.isfinite().all():
        raise FloatingPointError("Nonfinite writer prediction")
    target = (-q * truth)[:, None]
    exact = ((scores > 0) == (target > 0)).all(-1).double()
    logscore = torch.nn.functional.logsigmoid(scores * target).double()
    result = dict(seed=seed, n=n, budgets=[4, 8, 12, 16])
    for j, name in enumerate(WRITER_GROUPS):
        part = slice(j*n, (j+1)*n)
        result[name] = dict(accuracy=exact[part].mean((0, 2)).tolist(),
                            logscore=logscore[part].mean((0, 2, 3)).tolist())
    return result


@torch.no_grad()
def prime(net, table, *, seed=3217, n=12, phase="A"):
    """Apply one deliberate study via the normal writer and bank promotion.

    This is the only mutating call. No optimization, exam or test labels.
    """
    x, y, q, truth = (t.to(table.device) for t in study(seed, n, phase))
    with _frozen(net):
        state = net.empty(n)
        for a, b in zip(x.split(4, 1), y.split(4, 1), strict=True):
            state, _ = net.observe(state, a, b, table)
        return net.promote(state, table, q, truth)


def _run(net, table, x, y, q, choices=None):
    """Choose only from unobserved inputs or replay a previous trajectory."""
    rows = torch.arange(len(x), device=x.device)
    remaining = torch.arange(4, x.size(1), device=x.device).expand(len(x), -1)
    state, _ = net.observe(net.empty(len(x)), x[:, :4], y[:, :4], table)
    taken, answers, valid = [], [], []
    for step in range(5):
        scores = net.predict(state, q, table)
        valid.append(scores.isfinite().all())
        answers.append(torch.where(scores > 0, -q, q))
        if step == 4:
            break
        if choices is None:
            logits, gains = net.options(state, x[rows[:, None], remaining], table)
            valid.extend((logits.isfinite().all(), gains.isfinite().all()))
            # All arms pay for four new observations. Stop competes only
            # in elective inquiry studies, not in this equal-budget test.
            pick = logits[:, :-1].argmax(1)
            selected = remaining[rows, pick]
            j = torch.arange(remaining.size(1)-1, device=x.device)
            remaining = remaining.gather(1, j + (j >= pick[:, None]).long())
        else:
            selected = choices[:, step]
        taken.append(selected)
        state, _ = net.observe(state, x[rows, selected, None], y[rows, selected, None], table)
    if not torch.stack(valid).all():
        raise FloatingPointError("Nonfinite exam prediction or inquiry value")
    return torch.stack(answers, 1).cpu(), torch.stack(taken, 1)


@torch.no_grad()
def evaluate(net, table, *, seed=3217, n=12):
    """Return JSON-compatible exact whole-state accuracies at 4..8 readings.

    Each arm starts with a fresh stream. Active and random pay equal costs.
    Both empty-bank controls replay exactly their corresponding trajectory
    with normal hooks. The local two-input table gets the active observations.
    Random observations stay constant across generations, so use that arm
    for fixed-support retention. Active measures end-to-end performance.
    """
    x, y, q, truth = _exam(seed, n)
    g = torch.Generator().manual_seed(seed ^ 0x5123F4)
    random = 4 + torch.rand(len(x), 16, generator=g).argsort(1)[:, :4]
    args = [a.to(table.device) for a in (x, y, q)]
    random = random.to(table.device)
    answers = {}
    with _frozen(net) as bank:
        answers["active"], chosen = _run(net, table, *args)
        answers["random"], _ = _run(net, table, *args, random)
        net.skills = WorldSkills(bank.space, minimum=bank.minimum,
                                 memory=bank.memory, skills=bank.skills, compose=bank.compose)
        answers["empty"], _ = _run(net, table, *args, chosen)
        answers["random_empty"], _ = _run(net, table, *args, random)
    support = torch.cat((torch.arange(4).expand(len(x), -1), chosen.cpu()), 1)
    i = torch.arange(len(x))[:, None]
    a, b = x[i, support], y[i, support]
    answers["local"] = torch.stack([predict(local_table(a[:, :k], b[:, :k]), q)
                                    for k in BUDGETS], 1)
    result = dict(seed=seed, n=n, budgets=list(BUDGETS))
    # Grading begins after every prediction is fixed. One 32-bit mask per
    # task keeps paired wins, losses and recoveries available for audit.
    for j, name in enumerate(GROUPS):
        subset = slice(j*n, (j+1)*n)
        entry = result[name] = {"correct": {}}
        for arm, predictions in answers.items():
            exact = (predictions[subset] == truth[subset, None]).all(-1)
            entry[arm] = exact.double().mean((0, 2)).tolist()
            entry["correct"][arm] = (exact[:, -1].long() << torch.arange(32)).sum(1).tolist()
    return result


def _retention(entries, reference, arm):
    values = [e[arm][-1] for e in entries]
    masks = [e["correct"][arm] for e in entries]
    base = masks[reference]
    lost = [0] * len(base)
    trajectory = []
    for mask in masks[reference:]:
        missing = [a & ~b for a, b in zip(base, mask, strict=True)]
        lost = [l | m for l, m in zip(lost, missing, strict=True)]
        trajectory.append(dict(
            losses=sum(m.bit_count() for m in missing),
            wins=sum((b & ~a).bit_count() for a, b in zip(base, mask, strict=True)),
            regained=sum((l & b).bit_count() for l, b in zip(lost, mask, strict=True))))
    trough = min(range(reference, len(values)), key=values.__getitem__)
    dip = values[reference] - values[trough]
    recovered = next((k for k in range(trough+1, len(values))
                      if values[k] >= values[reference]), None) if dip else None
    return dict(reference=reference, trough=trough, dip=dip, recovered=recovered,
                residual_loss=values[reference]-values[-1], paired=trajectory)


def summarize(records, reference=0):
    """Compare ordered evaluate() records. Reference is the post-A index.

    Dip is an absolute accuracy fraction at eight readings. Recovered is the
    first checkpoint back to reference after the deepest drop, or None if
    no drop or no recovery. Paired counts start at reference. Regained counts
    previously lost reference answers now correct, not replacement wins.
    """
    if not 0 <= reference < len(records):
        raise ValueError("A recorded reference checkpoint is required")
    for rec in records:
        if any(rec[k] != records[0][k] for k in ("seed", "n", "budgets")):
            raise ValueError("Only identical exams can be paired")
    result = {}
    for name in GROUPS:
        entries = [r[name] for r in records]
        auc = {arm: [sum(e[arm])/len(BUDGETS) for e in entries]
               for arm in ("active", "empty", "random", "random_empty", "local")}
        comparisons = {f"{a}_minus_{b}": [v-w for v, w in zip(auc[a], auc[b], strict=True)]
                       for a, b in (("active", "empty"), ("active", "random"),
                                    ("active", "local"), ("random", "random_empty"))}
        result[name] = dict(auc=auc, auc_deltas=comparisons,
                            retention={arm: _retention(entries, reference, arm)
                                       for arm in ("active", "random", "random_empty")})
    return result
