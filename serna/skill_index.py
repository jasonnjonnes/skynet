"""Group active retrieval candidates by observable behavior on the world alphabet."""
import hashlib

import numpy as np
import torch

from .subconscious import features


def fingerprints(values, table):
    """Compare signs at both extremes of the bounded sensory gate.

    Identical endpoint predictions imply identical decisions throughout
    the interval only if neither response changes sign between endpoints.
    Retain gate-sensitive variants independently. Never use outcome labels.
    """
    if not values:
        return []
    bits = len(table).bit_length()-1
    if (1<<bits)!=len(table) or values[0].size(-1)!=table.size(-1):
        raise ValueError("Wrong skill weight layout")
    codes = torch.arange(len(table),device=table.device)
    x = 2*((codes[:,None] >> torch.arange(bits,device=table.device))&1).float()-1
    public = features(x)
    bounds = torch.cat([public,public+.5*(table.detach()-public).tanh()])
    result = []
    for group in torch.stack(values).split(64):
        projected = group.to(bounds) @ bounds.T
        lower,upper = (projected>0).chunk(2,-1)
        unstable = (lower!=upper).flatten(1).any(1).tolist()
        # Prefer a representative that is far from a sign reversal.
        norm = group.to(bounds).norm(dim=-1,keepdim=True).clamp_min(1e-6)
        margins = (projected.abs()/norm).amin(-1).mean(-1).tolist()
        packed = np.packbits(lower.cpu().numpy(),axis=-1)
        for row,mask,flip,margin in zip(group,packed,unstable,margins,strict=True):
            data = row.numpy().tobytes() if flip else mask.tobytes()
            key = ("vary." if flip else "fixed.") + hashlib.sha256(data).hexdigest()
            result.append((key,margin))
    return result


class BehaviorIndex:
    """Lazily group even legacy archives without deleting any original slot."""
    def __init__(self):
        self.cache = {}

    @torch.no_grad()
    def groups(self, library, kind, table):
        entry = self.cache.get(kind)
        version = None if table.is_inference() else table._version
        if entry is not None and entry[0]==library.revision and entry[1] is table and entry[2]==version:
            return entry[3]
        items = library.entries(kind)
        values = [r.weights[0,:1] if kind=="skill" else r.weights[0] for r in items]
        groups = {}
        for item,(key,margin) in zip(items,fingerprints(values,table),strict=True):
            if key not in groups or margin>groups[key][0]:
                groups[key] = (margin,item.name,item.weights[0])
        self.cache[kind] = (library.revision,table,version,groups)
        return groups

    def candidates(self, library,kind,table):
        groups = self.groups(library,kind,table)
        if not groups:
            return None
        return torch.stack([a[2] if kind=="memory" else a[2][0] for a in groups.values()]).to(table)

    @torch.no_grad()
    def add(self, library, kind, matrices, table, totals):
        if not matrices:
            return
        groups = self.groups(library,kind,table).copy()
        outputs = [w[:1] if kind=="skill" else w for w in matrices]
        for w,(signature,margin) in zip(matrices,fingerprints(outputs,table),strict=True):
            old = groups.get(signature)
            if old is not None and margin<=old[0]+.05:
                totals[kind+"_redundant"] += 1
                continue
            if old is not None:
                name = old[1]
                totals[kind+"_revised"] += 1
            else:
                # A previous signature can move under a new sensory encoding.
                name = hashlib.sha256(w.contiguous().numpy().tobytes()).hexdigest()
                totals[kind+"_new"] += 1
            library.store(kind,name,w.flatten(),w[None])
            groups[signature] = (margin,name,w)
        self.cache[kind] = (library.revision,table,None if table.is_inference() else table._version,groups)
