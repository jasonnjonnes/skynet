"""Fit disjoint groups inside each region of a frozen regional bridge."""

from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save
import torch
from torch.nn import functional as F


_NAMES = ("input_basis", "output_basis")


def _cluster(points, count, rng):
    """Spherical k-means with opposite profiles sharing a signed coordinate."""
    # Seed from a real neuron and add the least represented direction each time.
    first = int(torch.randint(len(points), (), generator=rng))
    selected = [first]
    covered = torch.zeros(len(points))
    for _ in range(1, count):
        covered = torch.maximum(covered, (points @ points[selected[-1]]).abs())
        covered[selected] = 2
        selected.append(int(covered.argmin()))
    centers = points[selected]
    previous = None
    for _ in range(20):
        scores = points @ centers.T
        fit, ids = scores.abs().max(1)
        sizes = ids.bincount(minlength=count)
        # Coincident or silent profiles can create empty clusters. Reassign
        # the weakest member of a nonsingleton cluster deterministically.
        for empty in (sizes == 0).nonzero().flatten().tolist():
            donor = fit.masked_fill(sizes[ids] <= 1, torch.inf).argmin()
            sizes[ids[donor]] -= 1
            ids[donor] = empty
            sizes[empty] = 1
        signs = torch.where(scores.gather(1, ids[:, None]) < 0, -1., 1.)
        membership = F.one_hot(ids, count).float() * signs
        centers = F.normalize(membership.T @ points, dim=1)
        if previous is not None and torch.equal(membership, previous):
            break
        previous = membership

    # Orient each axis so its closest member has positive weight.
    scores = points @ centers.T
    members = membership.ne(0)
    reps = scores.abs().masked_fill(~members, -1).argmax(0)
    cols = torch.arange(count)
    signed = torch.where(scores < 0, -1., 1.) * members
    signed = signed * signed[reps, cols]
    return F.normalize(signed, dim=0), reps


def _validate(system, tensors):
    if set(tensors) != set(_NAMES):
        raise ValueError("Expected both regional bases")
    for name, basis in tensors.items():
        if (basis.shape != getattr(system.bridge, name).shape or basis.dtype != torch.float32
                or not torch.isfinite(basis).all()):
            raise ValueError("Incompatible regional basis")
        membership = basis.ne(0)
        sizes = membership.sum(1)
        if (not (membership.sum(-1).eq(1).all() or sizes.eq(1).all())
                or membership.sum(-1).gt(1).any() or sizes.eq(0).any()
                or not torch.allclose(basis.abs(), F.normalize(membership.float(), dim=1))):
            raise ValueError("Expected disjoint, normalized, nonempty groups")


@torch.no_grad()
def _install(system, tensors):
    _validate(system, tensors)
    for name, value in tensors.items():
        getattr(system.bridge, name).copy_(value)


@torch.no_grad()
def fit_groups(system, activity, errors, *, mode="functional", seed=831):
    """Fit on correction observations only. The caller supplies no evaluation data."""
    if mode not in ("functional", "random", "single"):
        raise ValueError("Unknown grouping mode")
    bridge = system.bridge
    if (activity.ndim != 2 or not len(activity) or activity.size(1) != bridge.width
            or errors.shape != activity.shape):
        raise ValueError("Expected matched [examples, width] activity and error tensors")
    matrix = system.model.blocks[system.layer].output.weight
    if matrix.shape != (bridge.width, bridge.width):
        raise ValueError("Unexpected regional connectivity shape")
    activity, errors, matrix = (t.detach().to(device="cpu", dtype=torch.float32)
                                for t in (activity, errors, matrix))
    if not all(torch.isfinite(t).all() for t in (activity, errors, matrix)):
        raise ValueError("Nonfinite fitting data")
    rng = torch.Generator().manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed + 1)
    tensors = {}
    report = dict(mode=mode, seed=seed, examples=len(activity))
    for name, samples in zip(_NAMES, (activity, errors)):
        regions, width, rank = getattr(bridge, name).shape
        bases, alignment = [], []
        for region in range(regions):
            span = slice(region * width, (region + 1) * width)
            connection = matrix[span, span]
            if name == "input_basis":
                connection = connection.T
            profiles = F.normalize(samples[:, span].T, dim=1)
            links = F.normalize(connection, dim=1)
            points = F.normalize(torch.cat((profiles, links), dim=1), dim=1)
            basis, reps = _cluster(points, rank, rng)
            if mode == "random":
                basis = basis[torch.randperm(width, generator=shuffle)]
            elif mode == "single":
                basis = F.one_hot(reps, width).T.float()
            bases.append(basis)
            # Signed cosine against each installed group's own center.
            centers = F.normalize(basis.T @ points, dim=1)
            similarity = ((points @ centers.T) * basis.sign()).sum()
            alignment.append(float(similarity / basis.count_nonzero()))
        tensors[name] = torch.stack(bases)
        report[name] = dict(sizes=tensors[name].ne(0).sum(1).tolist(), alignment=alignment)
    _install(system, tensors)
    return report


def _metadata(system):
    return {"format": "serna-groups-1", "layer": str(system.layer)}


def save_groups(system, path):
    tensors = {k: getattr(system.bridge, k).detach().float().cpu().contiguous() for k in _NAMES}
    _validate(system, tensors)
    data = save(tensors, metadata=_metadata(system))
    with Path(path).open("xb") as file:
        file.write(data)


def load_groups(system, path):
    with safe_open(path, framework="pt", device="cpu") as file:
        if file.metadata() != _metadata(system):
            raise ValueError("Incompatible group layer or format")
        _install(system, {k: file.get_tensor(k) for k in file.keys()})
