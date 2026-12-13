"""Frozen word forms and sensory signatures. No lesson or lexicon is read here."""
from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import random

import torch
from safetensors.torch import save_file

from .base import load_base
from .custom import Event
from .language import _precision
from .lesson_study import checksum, set_writer
from .uncapped_study import pristine, save


def vocabulary():
    syllables = [a+b for a,b in product("bdfghjklmnprstvz", "aeiou")]
    return random.Random(261703).sample([a+b for a,b in product(syllables, repeat=2)], 200)


@torch.no_grad()
def speech(base, words):
    """Use only native SPEECH states. Never encode the answers or the exam sentences."""
    core, tokenizer = base.core, base.tokenizer
    ids = tokenizer.encode_batch([" " + w for w in words], add_special_tokens=False)
    pad, bos = (tokenizer.token_to_id(k) for k in ("<pad>", "<bos>"))
    unk = tokenizer.token_to_id("<unk>")
    if (len({tuple(e.ids) for e in ids}) != len(words)
            or any(not e.ids or unk in e.ids or pad in e.ids for e in ids)):
        raise ValueError("Two invented forms collapse in the language tokenizer")
    tokens = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor([bos, *e.ids]) for e in ids], batch_first=True, padding_value=pad)
    rows = []
    for block in tokens.split(16):
        x = block.to(base.table.device)
        event = torch.full((len(x),), Event.SPEECH, device=x.device)
        valid = x.ne(pad)
        with _precision(x.device):
            step = core.observe(x, event, core.initial_state(len(x)), valid=valid,
                                handoff="direct", update_memory=False)
        # Equal-length representations for different numbers of subwords.
        h = step.hidden[:, 1:].float()
        mask = valid[:, 1:, None]
        rows.append(((h*mask).sum(1) / mask.sum(1)).cpu())
    return torch.cat(rows)


def signs(values, size, generator):
    # Partially whiten the public sound/spelling inventory to reduce the
    # dominance of common components, then project into bipolar features.
    a = values.double() - values.double().mean(0)
    u, s, v = torch.linalg.svd(a, full_matrices=False)
    z = (u * (s / (s + .1*s.mean()))) @ v
    projection = torch.randn(z.size(1), size, generator=generator, dtype=z.dtype)
    keys = torch.where(z @ projection > 0, 1., -1.)
    if len(keys.unique(dim=0)) != len(keys) or not a.isfinite().all():
        raise ValueError("Collapsed or invalid speech features")
    return keys


@dataclass(frozen=True)
class Codes:
    words: torch.Tensor
    entities: torch.Tensor

    @staticmethod
    def _pattern(items, bank):
        # Single exposures have no grammatical role. For sequences, share
        # identity across positions as well as retaining the observed order.
        present = items >= 0
        values = bank[items.clamp_min(0)] * present[..., None]
        size = present.sum(-1, keepdim=True)
        shared = values.sum(-2) / size.clamp_min(1)
        separate = values.flatten(-2) * (size > 1)
        return torch.cat((shared, separate), -1)

    def text(self, ids):
        return self._pattern(ids, self.words)

    def event(self, items):
        # Sensor channels represent the source, action and destination.
        # Their relationship to the unknown word order is never supplied.
        symbols = items.clone()
        symbols[..., 1] += 80 * (symbols[..., 1] >= 0).long()
        return self._pattern(symbols, self.entities)


def prepare(root, archive):
    root.mkdir(exist_ok=False, parents=True)
    base = load_base()
    print("Verified parent", base.identity, flush=True)
    words = vocabulary()
    rng = torch.Generator().manual_seed(541227)
    keys = signs(speech(base, words), 192, rng)
    sensory = (2*torch.randint(2, (100, 32), generator=rng)-1).float()
    if len(sensory.unique(dim=0)) != 100:
        raise RuntimeError("Sensory collision")
    files = {}
    with pristine(base):
        lineage = set_writer(base, archive)
        for name, data in (("codes", dict(words=keys,entities=sensory)),
                           ("writer", base.net.writer.state_dict()),
                           ("verifier", base.net.verifier.state_dict())):
            path = root / (name+".safetensors")
            save_file({k:v.detach().contiguous().cpu() for k,v in data.items()}, path)
            files[name] = checksum(path)
        count = sum(v.numel() for v in base.net.writer.parameters())
        save(root / "origin.json", dict(parent=base.identity, lineage=lineage, files=files,
             words=words, parameters=count, verifier_width=base.net.verifier.width))
        print("Prepared", count, "writer parameters and", len(keys), "distinct words")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(3)
    prepare(args.root, args.archive)
