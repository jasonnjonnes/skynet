"""Write or query one small location memory. Each update produces a new file."""
import argparse
import hashlib
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .span_audit import load_writer
from .span_memory import decode, load_source, questions


def restore(path, digest):
    with safe_open(path, framework="pt") as f:
        if (f.metadata() or {}).get("writer") != digest:
            raise ValueError("Use the same writer file as the previous session")
        matrix = f.get_tensor("matrix")
    if matrix.shape != (1, 8, 128, 128) or not torch.isfinite(matrix).all():
        raise ValueError("Invalid memory")
    return matrix


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    cache, tok = load_source(args.cache, "cpu")
    writer = load_writer(cache, tok, torch.device("cpu"), args.writer.parent, args.writer.stem)
    digest = hashlib.sha256(args.writer.read_bytes()).hexdigest()
    matrix = restore(args.memory, digest) if args.memory else None
    if args.write:
        from .span_memory import passages
        events = passages(tok, [args.write], "cpu")
        matrix = writer.write(events, matrix)
        if args.output.exists():
            raise FileExistsError("Choose a new memory file to retain the old state")
        save_file({"matrix": matrix}, args.output, metadata={"writer": digest})
        print("Saved", args.output)
    else:
        logits, _ = writer.read(matrix, questions(tok, args.ask, "cpu"))
        for answer in decode(tok, logits):
            print(answer)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--writer", type=Path, required=True)
    p.add_argument("--memory", type=Path)
    p.add_argument("--output", type=Path)
    cmd = p.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--write", help="One or more completed sentences")
    cmd.add_argument("--ask", nargs="+", help="One or more questions")
    args = p.parse_args()
    if args.write and not args.output:
        p.error("A write needs a fresh --output file")
    if args.ask and (not args.memory or args.output):
        p.error("Questions require --memory and no --output")
    run(args)
