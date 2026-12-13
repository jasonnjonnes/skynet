"""Matched reruns from a clean metaplastic generation. No active-base change."""
from argparse import ArgumentParser
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json

import torch

from .base import load_base
from .custom import METAPLASTIC
from .group_study import _fit


def fingerprint(writer):
    h = sha256()
    for name,value in writer.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def pristine(base):
    """Use private writer, profiles and optimizer parameter list for each trial."""
    base._check()
    parent = base.net.writer
    if (base.core.group_paths or parent.uncapped or base.net.transfer is not None
            or base.metadata.get("writer_architecture")!=METAPLASTIC):
        raise ValueError("Expected the untouched capped metaplastic parent")
    metadata = base.metadata
    prior = base.opt.param_groups[0]["params"]
    original = fingerprint(parent)
    try:
        copy = deepcopy(parent)
        base.metadata = deepcopy(metadata)
        base.net.writer = base.system.optimizer = base.core.native_writer = copy
        base.opt.param_groups[0]["params"] = list(copy.parameters())
        base._check()
        if fingerprint(copy)!=original:
            raise RuntimeError("Writer reset failed")
        yield original
    finally:
        base.metadata = metadata
        base.net.writer = base.system.optimizer = base.core.native_writer = parent
        base.opt.param_groups[0]["params"] = prior
        base.core.group_paths = False
        base._check()
        if fingerprint(parent)!=original:
            raise RuntimeError("Changed the pristine writer")


def save(path,data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)


def fit_arm(base,output,name,signal,epochs,seed):
    with pristine(base) as original:
        torch.manual_seed(seed)
        writer = base.remove_plasticity_ceiling()
        if name=="connected":
            control = base.enable_group_writer()
            if any(p.count_nonzero() for p in control.parameters()):
                raise RuntimeError("Connections must start at zero")
        if base.table.is_cuda:
            torch.cuda.reset_peak_memory_stats()
        readings = []
        def capture(value):
            # Count each observation once, during differentiable replay only.
            if torch.is_grad_enabled():
                readings.append(value)
        writer.plasticity_recorder = capture
        start = fingerprint(writer)
        print("Starting",signal,name,"parent",original,"initial",start,flush=True)
        try:
            report = _fit(base,output,name,epochs,seed,signal=signal,initial_hash=start)
        finally:
            writer.plasticity_recorder = None
        if len(readings)!=sum(t["tokens"] for t in report["history"]):
            raise RuntimeError("Replay observation count mismatch")
        values = torch.stack(readings)
        stats = dict(parent_hash=original,initial_hash=start,observations=len(readings),
                     elements=values.numel(),above_one=int((values>1.).sum()),
                     minimum=float(values.min()),maximum=float(values.max()),mean=float(values.mean()))
        if name=="connected":
            stats.update(changed_by_channel=(control.modulation.detach()!=0).sum((0,1,2,3)).tolist())
        save(output/(name+"-multipliers.json"),stats)
        print("Completed",signal,name,stats,flush=True)
        return report


def compare(base,folder,reference,*,epochs=3,seed=51981):
    base._check()
    refs = {}
    for name in ("base","connected"):
        refs[name] = json.loads((reference/(name+".json")).read_text())
        if (refs[name]["parent"]!=base.identity or refs[name]["epochs"]!=epochs
                or refs[name]["seed"]!=seed or refs[name].get("uncapped")):
            raise ValueError("Different control trial")
    folder.mkdir(exist_ok=False,parents=True)
    fixed = [(p,p._version) for m in (base.core,base.net)
             for p in (*m.parameters(),*m.buffers())]
    starts = {}
    for signal in ("token","paired"):
        output = folder/signal
        output.mkdir()
        for name in ("base","connected"):
            result = fit_arm(base,output,name,signal,epochs,seed)
            if (result["initial_hash"]!=starts.setdefault(name,result["initial_hash"])
                    or [(r["lesson"],r["tokens"],r["queries"]) for r in result["history"]]!=
                    [(r["lesson"],r["tokens"],r["queries"]) for r in refs[name]["history"]]):
                raise RuntimeError("Different initialization or practice schedule")
            if any(t._version!=v for t,v in fixed):
                raise RuntimeError("Parent tensor changed")
        from .uncapped_grading import score_stage
        score_stage(base,output)
    from .uncapped_grading import audit
    audit(base,folder,reference)
    if any(t._version!=v for t,v in fixed):
        raise RuntimeError("Changed the parent during evaluation")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--reference",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True,warn_only=True)
    compare(load_base(args.base),args.output,args.reference)


if __name__=="__main__":
    main()
