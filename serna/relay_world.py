"""Two-input devices with a mode switch. Only this simulator knows the wiring.

A circuit energizes a relay and a valve manifold advances a flow indicator.
One mode requires both paths, the other accepts either. Two possible devices
have opposite mode conventions but agree whenever their inputs agree.
"""
from dataclasses import dataclass

import torch

LAYOUTS = ("aligned", "new_inlets", "all_moved")
SEEDS = (636701, 636703, 636707, 636719)
BUDGETS = (0, 1, 2, 4, 8, 16)


@dataclass(frozen=True)
class Panel:
    source: dict
    target_x: torch.Tensor
    target_y: torch.Tensor
    queries: torch.Tensor
    truth: torch.Tensor
    active: torch.Tensor
    roles: dict


def _changes(x, roles):
    """Both machines receive the exact same readings. Score signed *changes*."""
    a,b,s,out = roles
    answer = -torch.ones(2,len(x),x.size(-1))
    both = torch.minimum(x[:,a],x[:,b])
    either = torch.maximum(x[:,a],x[:,b])
    switch = x[:,s].unsqueeze(0)*torch.tensor([[1.],[-1.]])
    answer[:,:,out] = torch.where(switch>0,either,both)
    return answer


def _scene(rng, bits):
    slots = torch.randperm(bits,generator=rng).tolist()
    a,b,s,out,c,d,m,v = slots[:8]
    roles = dict(aligned=[a,b,s,out], new_inlets=[c,d,s,out], all_moved=[c,d,m,v])
    used = set()

    def draw(fields, opposite=None):
        # Reserve full sensor vectors, including the paired perturbation.
        # Background readings supply no task ID, answer or selector labels.
        for _ in range(1024):
            state = torch.randint(2,(bits,),generator=rng).float()*2-1
            for idx,value in fields.items():
                state[idx] = value
            rows = [state]
            if opposite:
                other = state.clone()
                other[opposite] *= -1
                rows.append(other)
            keys = {tuple(row.tolist()) for row in rows}
            if not keys.intersection(used):
                used.update(keys)
                return rows
        raise RuntimeError("Could not sample a disjoint state")

    def coin():
        return int(torch.randint(2,(),generator=rng))*2-1

    # Changing the selector alone reverses a mixed-input decision. Controls
    # keep the same selector and reverse the two agreeing inlet readings.
    query = []
    for mixed in (True,False):
        for i in range(8):
            first = 1 if i%2 else -1
            pair = draw({a:first,b:-first if mixed else first,s:coin()},
                        [s] if mixed else [a,b])
            query.extend(pair[::coin()])
    q = torch.stack(query)
    target = []
    for mixed in (False,True):
        rows = [draw({a:t,b:-t if mixed else t,s:mode})[0]
                for t in (-1,1) for mode in (-1,1) for _ in range(2)]
        target.append(torch.stack(rows)[torch.randperm(8,generator=rng)])
    x = torch.cat(target)
    source = {}
    for layout,indices in roles.items():
        u,w,k,_ = indices
        chunks = []
        for _ in range(3):
            rows = [draw({u:t,w:r,k:z})[0] for t in (-1,1)
                    for r in (-1,1) for z in (-1,1)]
            chunks.append(torch.stack(rows)[torch.randperm(8,generator=rng)])
        src = torch.cat(chunks)
        source[layout] = (src,-src*_changes(src,indices))
    return source,x,-x*_changes(x,roles["aligned"]),q,_changes(q,roles["aligned"]),out,roles


def panel(seed, n, bits=12):
    if bits!=12 or n<1:
        raise ValueError("Use at least one 12-sensor layout")
    rng = torch.Generator().manual_seed(seed)
    src,x,y,q,key,out,roles = zip(*[_scene(rng,bits) for _ in range(n)],strict=True)
    readers = {k:tuple(torch.stack(v) for v in zip(*(row[k] for row in src),strict=True))
               for k in LAYOUTS}
    return Panel(readers,torch.stack(x),torch.stack(y),torch.stack(q),torch.stack(key),
                 torch.tensor(out),{k:torch.tensor([v[k] for v in roles]) for k in LAYOUTS})
