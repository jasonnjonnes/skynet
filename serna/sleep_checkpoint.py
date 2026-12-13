"""Resume sleep at a generation boundary. No executable checkpoint payloads."""
from dataclasses import fields
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save
import torch

from .development import Evidence
from .subconscious import Synapses
from .world_development import Checks, Review
from .writer_replay import ReplayBatch


_FORMAT = "serna-sleep-1"
_RECORDS = {cls.__name__:cls for cls in (Checks,Evidence,Synapses,ReplayBatch)}


def _pack(value, tensors):
    """JSON tree with tensor leaves. Retain integer optimizer keys and tuples."""
    if isinstance(value, torch.Tensor):
        key = str(len(tensors))
        tensors[key] = value.detach().to(device="cpu",copy=True).contiguous()
        return ["tensor",key]
    if isinstance(value, dict):
        return ["dict",[[k,_pack(v,tensors)] for k,v in value.items()]]
    if isinstance(value,(list,tuple)):
        return [type(value).__name__,[_pack(v,tensors) for v in value]]
    if type(value) in _RECORDS.values():
        return [type(value).__name__,[_pack(getattr(value,f.name),tensors) for f in fields(value)]]
    if value is None or isinstance(value,(str,bool,int,float)):
        return value
    raise TypeError(f"Unknown sleep checkpoint value {type(value)}")


def _unpack(value, archive, device):
    if not isinstance(value,list):
        return value
    tag, data = value
    if tag=="tensor":
        return archive.get_tensor(data).to(device)
    if tag=="dict":
        return {k:_unpack(v,archive,device) for k,v in data}
    values = [_unpack(v,archive,device) for v in data]
    if tag=="tuple":
        return tuple(values)
    if tag=="list":
        return values
    if tag not in _RECORDS:
        raise ValueError("Unknown sleep record")
    return _RECORDS[tag](*values)


def save_sleep(path, review, inquiry, opt, *, space, cycle):
    """Save after review.update, alongside learner, library and core edits."""
    if (not space or type(cycle) is not int or cycle<1 or inquiry.pending
            or len(review.history)!=cycle or len(review.writer_history)!=cycle):
        raise ValueError("Finish one review per cycle before saving sleep")
    tensors = {}
    metadata = dict(format=_FORMAT,space=space,cycle=cycle,
                    deploy=inquiry.deploy,options=inquiry.options)
    parts = dict(review=vars(review), replay=list(inquiry.replay), history=list(inquiry.history),
                 shadow=inquiry.shadow.state_dict(),policy=inquiry.opt.state_dict(),
                 learner=opt.state_dict())
    metadata["parts"] = {k:_pack(v,tensors) for k,v in parts.items()}
    encoded = json.dumps(metadata,allow_nan=False,separators=(",",":"))
    blob = save(tensors,metadata={"sleep":encoded})
    with Path(path).open("xb") as handle:
        handle.write(blob)


def load_sleep(path, inquiry, opt, *, space):
    """Load into fresh prepare() objects paired with an already loaded learner."""
    with safe_open(path,framework="pt",device="cpu") as archive:
        metadata = json.loads((archive.metadata() or {}).get("sleep","{}"))
        if (not space or metadata.get("format")!=_FORMAT or metadata.get("space")!=space
                or metadata["deploy"]!=inquiry.deploy or metadata["options"]!=inquiry.options
                or inquiry.pending):
            raise ValueError("Incompatible sleep checkpoint or unfinished inquiry")
        device = next(inquiry.active.parameters()).device
        # Optimizers perform their own device and scalar-step conversions.
        data = {k:_unpack(v,archive,device if k in ("review","history","replay") else "cpu")
                for k,v in metadata["parts"].items()}
    state = data["review"]
    cycle = metadata["cycle"]
    review = Review(state["initial"])
    if (type(cycle) is not int or cycle<1 or set(state)!=set(vars(review))
            or len(state["history"])!=cycle or len(state["writer_history"])!=cycle
            or len(data["history"])>inquiry.history.maxlen
            or len(data["replay"])>inquiry.replay.maxlen):
        raise ValueError("Incomplete sleep history")
    vars(review).update(state)
    inquiry.shadow.load_state_dict(data["shadow"],strict=True)
    inquiry.opt.load_state_dict(data["policy"])
    opt.load_state_dict(data["learner"])
    inquiry.history.clear()
    inquiry.history.extend(data["history"])
    inquiry.replay.clear()
    inquiry.replay.extend(data["replay"])
    return review,cycle
