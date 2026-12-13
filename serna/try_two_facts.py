"""Write independent facts and combine previously saved weights on a later question."""
import argparse
import hashlib
from pathlib import Path
import re

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .adaptive_facts import HaltAdapter, run_batch
from .two_fact import ROW, encode, from_file
from .two_fact_loop import frozen_parts


def store(net, tok, path, facts, digest):
    if path.exists():
        raise FileExistsError("Choose a new path for these observations")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", facts) if s.strip()]
    if not sentences:
        raise ValueError("Empty observation")
    weights = net.write(encode(tok, sentences, "cpu")[None])
    save_file({"weights":weights},path,metadata={"writer":digest})


def recall(paths, digest):
    states = []
    for path in paths:
        with safe_open(path,framework="pt",device="cpu") as f:
            if f.metadata() != {"writer":digest}:
                raise ValueError("Use the writer that learned these observations")
            m = f.get_tensor("weights")
            if m.ndim!=3 or m.shape[0]!=1 or not m.size(1) or m.size(2)!=ROW or not torch.isfinite(m).all():
                raise ValueError("Invalid weights")
            states.append(m)
    return torch.cat(states,dim=1)


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    args.device = "cpu"
    args.drafts = args.run_dir / "drafts.safetensors"
    parts = frozen_parts(args)
    cache,tok,index = parts[:3]
    root = args.run_dir / "adaptive"
    model = root / "mixed-7.safetensors"
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    net = from_file(cache,tok,model,args.device)
    if args.write:
        store(net,tok,args.output,args.write,digest)
        print("Saved",args.output)
        return
    if any(q not in index for q in args.ask):
        raise ValueError("This CPU demo replays cached regional question states. "
                         "Use a question such as 'Where is the red car?'")
    bank = recall(args.memory,digest)
    from safetensors.torch import load_file
    if args.check_incomplete:
        from .two_fact_address import AddressGate
        head = AddressGate()
        head.load_state_dict(load_file(args.run_dir/"address-gate"/"address-7.safetensors"))
    else:
        head = HaltAdapter()
        head.load_state_dict(load_file(root/"gate-7.safetensors"))
    _, predicted, _, depth = run_batch(parts,net,bank,args.ask,head.eval())
    for question, answer, step in zip(args.ask,predicted,depth.tolist(),strict=True):
        print(question, answer, f"(revision fraction {step:.2f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("cache","run-dir","bridge"):
        p.add_argument("--"+field,type=Path,required=True)
    cmd = p.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--write")
    cmd.add_argument("--ask",nargs="+")
    p.add_argument("--check-incomplete", action="store_true", help="Use the gate trained on missing observations")
    p.add_argument("--memory",type=Path,nargs="+")
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    if args.write and (not args.output or args.memory):
        p.error("Write new facts with a fresh --output file")
    if args.ask and (args.output or not args.memory):
        p.error("Supply one or more --memory files and no --output")
    run(args)
