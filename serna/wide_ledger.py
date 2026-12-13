"""Count overlapping GLU edits and restore a dedicated trial model exactly."""
import torch

from .custom import REGIONS
from .wide_plasticity import WidePatch, _layout, _rows


def _same(a, b):
    # Preserve the stored dtype and even the sign of zero across restoration.
    return (a.dtype == b.dtype and a.shape == b.shape and
            torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


class PatchLedger:
    """One branch, from an unmodified model through the last applied patch.

    Call add immediately after each successful WidePatch.apply. Reports refer
    to the final experimental state even after restore closes the ledger.
    """
    def __init__(self):
        self._patches = []
        self._paths = {}  # (layer, group, neuron) -> first before, latest after
        self._writes = 0
        self._closed = False

    def add(self, patch: WidePatch):
        if self._closed:
            raise RuntimeError("This trial has already been restored")
        if self._patches:
            first = self._patches[0]
            if patch.layout != first.layout or patch.before.dtype != first.before.dtype:
                raise ValueError("Inconsistent GLU layout or dtype")
        # Frozen dataclasses still expose mutable tensors. Own the history and
        # revalidate each per-step bound before updating any ledger entry.
        patch = WidePatch(tuple(patch.layout), patch.indices.clone(),
                          patch.before.detach().clone(), patch.after.detach().clone(),
                          patch.max_change)
        updates = {}
        for path, before, after in zip(patch.indices.tolist(), patch.before, patch.after, strict=True):
            key = tuple(path)
            original, current = self._paths.get(key, (before, before))
            if not _same(before, current):
                raise ValueError("Discontinuous history for a previously edited GLU path")
            updates[key] = original, after
        self._paths.update(updates)
        self._patches.append(patch)
        self._writes += patch.size

    def report(self):
        depth = self._patches[0].layout[0] if self._patches else 0
        layers = {str(i): 0 for i in range(depth)}
        regions = dict.fromkeys(REGIONS, 0)
        maximum = 0.
        if self._paths:
            groups = self._patches[0].layout[2]
            before, after = map(torch.stack, zip(*self._paths.values()))
            counts = (before != after).sum((1, 2))
            maximum = float((before.double() - after.double()).abs().max())
            for (layer, group, _), n in zip(self._paths, counts.tolist(), strict=True):
                layers[str(layer)] += n
                regions[REGIONS[group // groups]] += n
        return dict(total_writes=self._writes, unique_paths=len(self._paths),
                    net_weights=sum(layers.values()), by_layer=layers, by_region=regions,
                    max_net_change=maximum)

    @torch.no_grad()
    def verify(self, model):
        """Check all touched paths, including paths that canceled out."""
        if self._patches and _layout(model) != self._patches[0].layout:
            raise ValueError("Wrong regional model layout")
        if self._paths:
            _, d, _, h = self._patches[0].layout
            indices = torch.tensor(list(self._paths), dtype=torch.long, device="cpu")
            rows = tuple(_rows(model, indices, d, h))
            expected = torch.stack([old if self._closed else new for old, new in self._paths.values()])
            if (any(r.dtype != expected.dtype or r.device != rows[0].device for r in rows)
                    or not _same(torch.stack(rows).view_as(expected).cpu(), expected)):
                raise ValueError("Stale ledger: materialized GLU weights differ")
        return True

    def restore(self, model):
        # Preflight before touching the first row. Reverse the original bounded
        # transactions, since the cumulative change may exceed one step's limit.
        self.verify(model)
        if self._closed:
            return
        undone = []
        try:
            for patch in reversed(self._patches):
                patch.undo(model)
                undone.append(patch)
            self._closed = True
            self.verify(model)
        except BaseException:
            self._closed = False
            for patch in reversed(undone):
                patch.apply(model)
            raise
