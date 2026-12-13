"""Extend a verified metaplastic generation without changing the parent."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import torch

from .base import load_base
from .transfer_sleep import paired_loss


def fit(base, *, steps=48, seed=928141, n=5):
    """Initial paired practice trains only the new network for a clean comparison."""
    module = base.net.transfer
    if module is None or steps<1 or n<1 or any(p.requires_grad for p in base.net.writer.parameters()):
        raise ValueError("Expected a frozen parent writer and active transfer extension")
    prior = {k:v.clone() for k,v in module.named_parameters()}
    start = perf_counter()
    module.train().requires_grad_(True)
    opt = torch.optim.AdamW(module.parameters(),lr=.004,weight_decay=.0001)
    trajectory = []
    try:
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = paired_loss(module,base.net.writer,seed+step,n)
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite practice objective")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(module.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            trajectory.append([loss.item(),float(norm)])
            if step%12==0:
                print("Practice",step+1,trajectory[-1],flush=True)
    finally:
        module.eval().requires_grad_(False)
        opt.zero_grad(set_to_none=True)
    changed = sum(int((v!=prior[k]).sum()) for k,v in module.named_parameters())
    if not changed or module.count.item():
        raise ValueError("Invalid initial practice state")
    base.metadata["transfer_practice"] = dict(seed=seed,steps=steps,targets_per_step=n,
                      conditions_per_target=5,changed=changed,seconds=perf_counter()-start,
                      loss_and_grad_norm=trajectory)
    return changed


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=48)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(3)
    base = load_base(args.parent)
    print("Parent",base.identity,base.table.device,flush=True)
    base.enable_transfer()
    changed = fit(base,steps=args.steps)
    print("Trained",changed,"extension parameters",flush=True)
    identity = base.save(args.output)
    print(json.dumps(dict(saved=identity,status=base.status()),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
