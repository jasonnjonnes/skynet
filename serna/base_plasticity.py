"""Edit any materialized floating parameter of regional Serena in place.

Sparse proposals only copy the selected coordinates. Autograd is optional
and needs enough memory for the requested training scope. These operations
belong at experience boundaries, outside live backward graphs.
"""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save

from .custom import CustomSerena, REGIONS
from .wide_plasticity import _layout, _weights


def _parameters(core):
    # A device or dtype conversion after packing can sever the parameter
    # views. Fail loudly instead of changing weights unused by inference.
    _, width, _, hidden = _layout(core)
    for block in core.blocks:
        if block.batched:
            for index in range(len(block.skills)):
                _weights(block, index, width, hidden)
    return {k:p for k,p in core.named_parameters() if p.is_floating_point() and not p.is_meta}


def _bound(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Use a finite positive step limit")


def _coordinates(param, ids):
    """Address logical flat indices without flattening a possibly strided weight."""
    ids = ids.to(param.device, copy=True)
    if param.is_contiguous():
        return param.view(-1), ids
    return param, torch.unravel_index(ids, param.shape)


@dataclass(frozen=True)
class _Change:
    name: str
    shape: tuple
    indices: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor

    def validate(self, limit):
        i, a, b = self.indices, self.before, self.after
        if (not isinstance(self.name,str) or not self.name or
                any(type(d) is not int or d<1 for d in self.shape)
                or i.dtype!=torch.long or i.ndim!=1 or not len(i)
                or any(t.device.type!="cpu" or t.shape!=i.shape for t in (i,a,b))
                or not a.is_floating_point() or a.dtype!=b.dtype
                or i.min()<0 or i.max()>=math.prod(self.shape) or i.unique().numel()!=len(i)):
            raise ValueError("Invalid sparse parameter coordinates")
        delta = (b.double()-a.double()).abs()
        if not ((delta>0)&(delta<=limit)).all():
            raise ValueError("Invalid or out-of-bounds parameter change")


@dataclass(frozen=True)
class SparseCoreEdit:
    """Exact before/after values, including native BF16 rounding."""
    changes: tuple[_Change,...]
    max_change: float

    def __post_init__(self):
        _bound(self.max_change)
        for row in self.changes:
            row.validate(self.max_change)
        if len({row.name for row in self.changes})!=len(self.changes):
            raise ValueError("Repeated parameter in sparse edit")

    @property
    def size(self):
        return sum(len(row.indices) for row in self.changes)

    @contextmanager
    def _transaction(self, core, *, reverse=False, preview=False):
        self.__post_init__()
        params = _parameters(core)
        prepared = []
        with torch.no_grad():
            for row in self.changes:
                p = params.get(row.name)
                if p is None or tuple(p.shape)!=row.shape or p.dtype!=row.before.dtype:
                    raise ValueError(f"Incompatible parameter {row.name}")
                expected,desired = (row.after,row.before) if reverse else (row.before,row.after)
                tensor,index = _coordinates(p,row.indices)
                original = tensor[index]
                if not torch.equal(original.cpu().view(torch.uint8),expected.contiguous().view(torch.uint8)):
                    raise ValueError(f"Stale edit for {row.name}")
                prepared.append((tensor,index,original,desired.to(p.device)))
        restore = True
        try:
            with torch.no_grad():
                for tensor,index,_,desired in prepared:
                    tensor[index] = desired
            yield core
            restore = preview
        finally:
            if restore:
                with torch.no_grad():
                    for tensor,index,original,_ in prepared:
                        tensor[index] = original

    def apply(self,core):
        with self._transaction(core):
            pass

    def undo(self,core):
        with self._transaction(core,reverse=True):
            pass

    def preview(self,core):
        return self._transaction(core,preview=True)

    def save(self,path):
        self.__post_init__()
        info = dict(version=1,limit=self.max_change,rows=[(x.name,x.shape) for x in self.changes])
        tensors = {f"{i}.{field}":getattr(x,field).contiguous()
                   for i,x in enumerate(self.changes) for field in ("indices","before","after")}
        blob = save(tensors,metadata={"serena_sparse":json.dumps(info,allow_nan=False)})
        with Path(path).open("xb") as out:
            out.write(blob)

    @classmethod
    def load(cls,path):
        with safe_open(path,framework="pt",device="cpu") as source:
            info = json.loads((source.metadata() or {}).get("serena_sparse","{}"))
            fields = ("indices","before","after")
            if (info.get("version")!=1 or not isinstance(info.get("rows"),list)
                    or set(source.keys())!={f"{i}.{k}" for i in range(len(info["rows"])) for k in fields}):
                raise ValueError("Unrecognized sparse edit")
            rows = tuple(_Change(name, tuple(shape), *(source.get_tensor(f"{i}.{k}") for k in fields))
                         for i,(name,shape) in enumerate(info["rows"]))
            return cls(rows,info.get("limit"))


class FullCoreEditor:
    """Full addressability, independent of which weights currently carry gradients."""
    def __init__(self,core:CustomSerena):
        if not isinstance(core,CustomSerena):
            raise ValueError("Expected regional Serena")
        self.core = core

    def coverage(self):
        params = _parameters(self.core)
        regions = dict.fromkeys((*REGIONS,"shared"),0)
        components = Counter()
        for name,p in params.items():
            parts = name.split(".")
            # Only the GLUs are disjoint named banks. Other matrices can
            # span several regions. Do not count shared or tied storage twice.
            region = "shared"
            if parts[0]=="blocks" and parts[2]=="skills":
                region = REGIONS[int(parts[3])//self.core.config.skills]
            regions[region] += p.numel()
            components[parts[0]] += p.numel()
        return dict(total=sum(p.numel() for p in self.core.parameters()),
                    editable=sum(regions.values()),tensors=len(params),
                    trainable=sum(p.numel() for p in params.values() if p.requires_grad),
                    packed_blocks=sum(b.batched for b in self.core.blocks),
                    by_region=regions,by_component=dict(components))

    @contextmanager
    def gradients(self,names=None):
        """Temporarily enable gradients for all or selected parameter names.

        Parameters, optimizer identities and accumulated gradients survive.
        The caller owns optimizer steps and clearing gradients. A tensor
        still needs to participate in the loss to receive a gradient.
        """
        params = _parameters(self.core)
        active = set(params) if names is None else set(names)
        if not active or active-params.keys() or torch.is_inference_mode_enabled():
            raise ValueError("Expected valid floating parameter names outside inference mode")
        flags = [(p,p.requires_grad) for p in params.values()]
        previous = [(b,b.plastic_indices) for b in self.core.blocks]
        modes = [(module,module.training) for module in self.core.modules()]
        try:
            self.core.train()
            for name,p in params.items():
                p.requires_grad_(name in active)
            for block,_ in previous:
                if block.batched:
                    block.plastic_indices = tuple(i for i,unit in enumerate(block.skills)
                                                  if any(p.requires_grad for p in unit.parameters()))
            with torch.enable_grad():
                yield self.core
        finally:
            for block,indices in previous:
                block.plastic_indices = indices
            for p,flag in flags:
                p.requires_grad_(flag)
            for module,flag in modes:
                module.training = flag

    @torch.no_grad()
    def propose(self,updates,*,max_change=.002):
        """Map names to (unique flat indices, signed deltas), clipping before rounding."""
        _bound(max_change)
        params = _parameters(self.core)
        changes = []
        for name,(indices,deltas) in updates.items():
            p = params.get(name)
            if p is None:
                raise ValueError(f"Unknown or unavailable core weight {name}")
            ids = torch.as_tensor(indices,device="cpu").detach()
            delta = torch.as_tensor(deltas,device="cpu",dtype=torch.float64).detach()
            if (ids.dtype not in (torch.int32,torch.int64) or ids.ndim!=1 or not len(ids)
                    or ids.min()<0 or ids.max()>=p.numel() or ids.unique().numel()!=len(ids)
                    or (delta.ndim!=0 and delta.shape!=ids.shape) or not delta.isfinite().all()):
                raise ValueError(f"Invalid indices or deltas for {name}")
            ids = ids.long()
            tensor,index = _coordinates(p,ids)
            before = tensor[index].cpu()
            if not before.isfinite().all():
                raise ValueError("Nonfinite source weights")
            after = (before.double()+delta.clamp(-max_change,max_change)).to(before.dtype)
            # BF16 may round beyond the requested bound. Move back one
            # representable step and omit updates that rounded to zero.
            outside = (after.double()-before.double()).abs()>max_change
            after[outside] = torch.nextafter(after[outside],before[outside])
            live = after!=before
            if live.any():
                changes.append(_Change(name,tuple(p.shape),ids[live],before[live],after[live]))
        return SparseCoreEdit(tuple(changes),max_change)

    @torch.no_grad()
    def propose_from_gradients(self,*,budget,lr,max_change=.002):
        """Rank available dense gradients globally in bounded-size chunks.

        Call after backward and before an optimizer step. Gradients are never
        allocated here. Selected coordinates can still round away in BF16.
        """
        _bound(lr)
        _bound(max_change)
        if type(budget) is not int or budget<1:
            raise ValueError("Expected a positive coordinate budget")
        best = torch.empty(0,3,dtype=torch.float64)
        names = []
        for name,p in _parameters(self.core).items():
            if p.grad is None:
                continue
            if p.grad.layout!=torch.strided:
                raise ValueError("Expected dense gradients")
            grad = p.grad.detach()
            names.append(name)
            for offset in range(0,p.numel(),1<<20):
                size = min(1<<20,p.numel()-offset)
                if grad.is_contiguous():
                    part = grad.view(-1).narrow(0,offset,size)
                else:
                    ids = torch.arange(offset,offset+size,device=grad.device)
                    part = grad[torch.unravel_index(ids,grad.shape)]
                ids = part.abs().topk(min(budget,size)).indices
                candidates = torch.stack((torch.full_like(ids,len(names)-1,dtype=torch.float64),
                                          ids+offset,part[ids].double()),dim=1).cpu()
                if not candidates.isfinite().all():
                    raise ValueError("Nonfinite gradients")
                combined = torch.cat((best,candidates))
                best = combined[combined[:,2].abs().topk(min(budget,len(combined))).indices]
        if not names:
            raise ValueError("No gradients available")
        updates = {}
        for i in best[:,0].long().unique().tolist():
            rows = best[best[:,0]==i]
            updates[names[i]] = rows[:,1].long(),-lr*rows[:,2]
        return self.propose(updates,max_change=max_change)
