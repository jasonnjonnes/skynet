"""Export one new checkpoint without modifying Serena's existing artifacts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from .custom_io import save_verified_checkpoint
from .subconscious_sleep import writer
from .verification_speech import with_overlay
from .verification_cases import load_verifier


def include_tokenizer(path, tokenizer):
    """Make the checkpoint usable without the original language feature cache."""
    content = tokenizer.to_str().encode("utf-8")
    with (path / "tokenizer.json").open("xb") as out:
        out.write(content)
    with (path / "tokenizer.sha256").open("x") as out:
        out.write(sha256(content).hexdigest()+"\n")


def package(args):
    torch.cuda.set_per_process_memory_fraction(.8)
    model, metadata, tok = with_overlay(args, "cuda")
    model.attach_verifier()
    model.native_writer.load_state_dict(writer(args.source, 7, 1000, "cpu").state_dict())
    model.verifier.load_state_dict(load_verifier(args.store, "cpu").state_dict())
    metadata.update(writer_seed=7, writer_steps=1000, active_tokens=tok.get_vocab_size(),
                    language_digest=json.loads(args.cache.with_suffix(".json").read_text())["source_digest"],
                    verification_protocol="four-observation-v1", verification_experimental=True)
    print("Saving integrated checkpoint", flush=True)
    result = save_verified_checkpoint(model, args.store/"regional-verified", metadata)
    include_tokenizer(args.store/"regional-verified", tok)
    print("Saved", result["parameters"], "parameters", result["weight_shards"], "shards", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    torch.set_num_threads(3)
    package(p.parse_args())
