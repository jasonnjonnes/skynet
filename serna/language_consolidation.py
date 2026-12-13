"""Small, reversible language consolidation experiment on Serena's actual core.

Use a private frozen regional checkpoint. The trained writer and verifier see
only the study tokens. Sleep can additionally backpropagate the observed token
errors locally through the last block. All exams are ordinary core predictions
from fresh state without an adapter, skill library or writer. No winner is
chosen from exam scores.
"""
import argparse
from copy import copy, deepcopy
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .continual_language import SOURCES, _calibration_exclusions, _fingerprint, _panel, _write
from .core_consolidation import ALLOWED_REGIONS, MAX_CHANGE, CorePatch, _sparse_values, propose_core
from .custom import REGIONS
from .language import _logits, _precision


def _digest(tensor):
    return sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


@torch.no_grad()
def _cache(system, rows, batch):
    """Cache only the unchanged earlier blocks of each independent prefix."""
    model = system.model
    inputs = []
    def capture(_, args):
        inputs.append(args[0].detach())
    handle = model.blocks[-1].register_forward_pre_hook(capture)
    try:
        for group in rows.split(batch):
            with _precision(rows.device):
                _logits(model, group[:, :-1], system.vocabulary)
    finally:
        handle.remove()
    if len(inputs) != len(rows.split(batch)):
        raise RuntimeError("Missing final-block input")
    return inputs


def _tail(system, inputs):
    model = system.model
    state = model.initial_state(len(inputs))
    with _precision(inputs.device):
        x, *_ = model.blocks[-1](inputs, state.recurrence[-1], state.plasticity,
                                 None, None, True, None)
        x, _ = model.reasoner(model.final_norm(x))
        return model.speech_logits(x, system.vocabulary).float()


@torch.enable_grad()
def _directions(system, inputs, rows, batch):
    """Gradient of observed next-token loss on the local projection blocks.

    Stop differentiation at the output of the regional projection. Its
    weight gradient is the outer product with its input. This avoids a full
    parameter gradient and leaves the original trainability flags untouched.
    """
    projection = system.model.blocks[-1].output
    total = magnitude = None
    for hidden, data in zip(inputs, rows.split(batch), strict=True):
        captured = []
        def leaf(_, args, result):
            endpoint = result.detach().requires_grad_()
            captured.append((args[0].detach(), endpoint))
            return endpoint
        handle = projection.register_forward_hook(leaf)
        try:
            logits = _tail(system, hidden)
        finally:
            handle.remove()
        (signal, endpoint), = captured
        loss = F.cross_entropy(logits.flatten(0, 1), data[:, 1:].flatten(), reduction="sum")
        error, = torch.autograd.grad(loss, endpoint)
        def regional(t):
            return t.float().unflatten(-1, (len(REGIONS), -1))
        updates = -torch.einsum("btro,btri->broi", regional(error), regional(signal))
        if total is None:
            total = torch.zeros_like(updates[0])
            magnitude = torch.zeros_like(total)
        total.add_(updates.sum(0))
        magnitude.add_(updates.abs().sum(0))
    if not total.isfinite().all():
        raise FloatingPointError("Nonfinite token feedback")
    # Reward directions shared across documents, with conflicts downweighted.
    return total * (.5 + .5 * total.abs()/magnitude.clamp_min(1e-12))


@torch.no_grad()
def _patch(system, direction, per_region, writer_prior=None):
    """Same coordinate cap for both sleep arms, including rounding to BF16."""
    weight = system.model.blocks[-1].output.weight
    d = weight.size(0)//len(REGIONS)
    parts = []
    for name in ALLOWED_REGIONS:
        i = REGIONS.index(name)
        start = i*d
        block = weight[start:start+d, start:start+d]
        proposal = direction[i]
        if writer_prior is not None:
            # A programmed agreement bias. The learned slow proposal raises
            # or lowers the priority of an output neuron's input connections.
            # It cannot reverse the observed token-error direction.
            alignment = F.cosine_similarity(proposal, writer_prior[i], dim=-1)
            proposal = proposal * (1 + .5 * alignment[:, None])
        delta = proposal * (MAX_CHANGE/proposal.abs().amax().clamp_min(1e-12))
        ids, before, after = _sparse_values(block, delta, per_region, MAX_CHANGE)
        parts.append((start + ids//d, start + ids%d, before, after))
    return CorePatch(system.layer, len(weight), *(torch.cat(part) for part in zip(*parts)), MAX_CHANGE)


@torch.no_grad()
def _learn(system, writer, verifier, rows, batch, per_region):
    local = copy(system)
    def frozen(module):
        return deepcopy(module).to(device=rows.device, dtype=torch.float32).eval().requires_grad_(False)
    local.optimizer = frozen(writer)
    _, slow, metrics = _write(local, rows, frozen(verifier))
    memory = replace(local.empty(1), slow=slow)
    direct = propose_core(local, memory, ALLOWED_REGIONS, per_region=per_region)
    # Reconstruct the last-block writer residual before quantization.
    adapter, scale = local.edits(memory.reset_to_slow())[system.layer]
    d = local.bridge.width // len(REGIONS)
    identity = torch.eye(d, device=rows.device).repeat(1, len(REGIONS))
    prior = (adapter(identity[None])[0]*scale[0]).reshape(d, len(REGIONS), d).permute(1,2,0)
    signal = _directions(system, _cache(system, rows, batch), rows, batch)
    return dict(writer=direct, replay=_patch(system, signal, per_region),
                guided=_patch(system, signal, per_region, prior)), metrics


@torch.no_grad()
def _examine(system, rows, sources, batch, patches):
    inputs = _cache(system, rows, batch)
    def predict():
        nll, hit = [], []
        for hidden, data in zip(inputs, rows.split(batch), strict=True):
            logits = _tail(system, hidden)
            target = data[:, 1:]
            losses = F.cross_entropy(logits.flatten(0,1), target.flatten(), reduction="none")
            nll.append(losses.view_as(target).double().mean(1))
            hit.append((logits.argmax(-1)==target).sum(1))
        return torch.cat(nll).cpu(), torch.cat(hit).cpu()
    values = {"base":predict()}
    for name, patch in patches.items():
        with patch.preview(system.model):
            values[name] = predict()
    def summarize(loss, hits):
        tokens = len(hits)*(rows.size(1)-1)
        return dict(nll=float(loss.mean()), correct=int(hits.sum()), tokens=tokens,
                    accuracy=int(hits.sum())/tokens)
    arms = {}
    for name, (loss, hits) in values.items():
        arms[name] = summarize(loss, hits)
        arms[name]["by_source"] = {
            src:summarize(loss[idx], hits[idx])
            for src in sorted(set(sources))
            for idx in [torch.tensor([s==src for s in sources])]}
        gain = values["base"][0] - loss
        arms[name].update(nll_gain=float(gain.mean()), improved_documents=int((gain>0).sum()))
    return dict(documents=len(rows), sha256=_fingerprint(rows), arms=arms,
                guided_over_replay=arms["replay"]["nll"]-arms["guided"]["nll"])


@torch.no_grad()
def study(system, tok, writer, verifier, root, *, calibration_manifest, data=Path(".serna"),
          steps=8, length=16, documents=16, batch=4, per_region=4096, skip=32, space=None):
    """Persist three alternate core patches for one parent. Never stack arms.

    The data split protects this benchmark and earlier verifier calibration.
    It does not establish absence from the model's original pretraining set.
    """
    model = system.model
    if (torch.is_inference_mode_enabled() or model.training or any(p.requires_grad for p in model.parameters())
            or system.layer != len(model.blocks)-1 or system.vocabulary != tok.get_vocab_size()
            or verifier is None or calibration_manifest is None):
        raise ValueError("Use a frozen last-block learner, matching tokenizer and calibrated verifier")
    if (any(type(v) is not int or v<1 for v in (steps, length, documents, batch, per_region))
            or min(steps, documents, length)<2 or type(skip) is not int or skip<0):
        raise ValueError("Expected positive budgets with at least two windows per panel and two tokens")
    destination = Path(root)
    destination.mkdir(parents=True, exist_ok=False)
    reserved, used = _calibration_exclusions(calibration_manifest, data, tok, length)
    train, suffix, observed, sources, used = _panel(
        data, tok, "train", steps+skip, length, reserved, used, distinct_prompts=True)
    device = model.tokens.weight.device
    train = train[skip:].to(device)
    projection = model.blocks[-1].output.weight
    before = _digest(projection)
    proposals, metrics = _learn(system, writer, verifier, train, batch, per_region)
    paths = {}
    for name, patch in proposals.items():
        path = destination/f"{name}.safetensors"
        patch.save(path)
        paths[name] = dict(file=path.name, weights=patch.size, sha256=sha256(path.read_bytes()).hexdigest())
    # Fix and reload proposals before opening the exam. Never pass exam labels
    # or the online memory to a training routine.
    loaded = {name:CorePatch.load(destination/info["file"]) for name,info in paths.items()}
    test, _, unseen, held_sources, _ = _panel(
        data, tok, "validation", documents+skip, length, set(observed)|reserved,
        used, distinct_prompts=True)
    heldout = _examine(system, test[skip:].to(device), held_sources[skip:], batch, loaded)
    continuation = _examine(system, suffix[skip:].to(device), sources[skip:], batch, loaded)
    if before != _digest(projection):
        raise RuntimeError("Failed to restore original regional weights")
    report = dict(space=space, parent_projection=before, layer=system.layer, restored=True,
                  steps=steps, length=length, batch=batch, skip=skip, per_region=per_region,
                  regions=list(ALLOWED_REGIONS), sources=list(SOURCES), calibration_excluded=len(reserved),
                  support_tokens=steps*length, support_sha256=_fingerprint(train),
                  support_documents=observed[skip:], heldout_documents=unseen[skip:],
                  verifier=metrics, patches=paths, heldout=heldout, continuation=continuation)
    with (destination/"results.json").open("x",encoding="utf-8") as out:
        json.dump(report, out, allow_nan=False, indent=2)
    return report


@contextmanager
def language_overlay(system,folder,space,mode="guided"):
    """Apply one previously saved edit to ordinary speech and regional processing."""
    folder = Path(folder)
    report = json.loads((folder/"results.json").read_text())
    if (mode not in ("guided","replay","writer") or not report["restored"]
            or report["space"]!=space or report["layer"]!=system.layer
            or report["parent_projection"]!=_digest(system.model.blocks[system.layer].output.weight)):
        raise ValueError("Incompatible parent or unrecognized language edit")
    path = folder/f"{mode}.safetensors"
    if sha256(path.read_bytes()).hexdigest()!=report["patches"][mode]["sha256"]:
        raise ValueError("Language projection changed")
    edit = CorePatch.load(path)
    if edit.layer!=system.layer:
        raise ValueError("Wrong language projection")
    with edit.preview(system.model):
        yield system.model


def main():
    from .skill_checkpoint import open_learner
    from .verified_regional import checkpoint_tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("root",type=Path)
    for arg,default in (("steps",8),("length",16),("documents",16),("batch",4),
                        ("per-region",4096),("skip",32)):
        parser.add_argument("--"+arg, type=int, default=default)
    args = vars(parser.parse_args())
    archive, root = args.pop("archive"), args.pop("root")
    source = archive
    for _ in range(2):
        source = Path(json.loads((source/"plan.json").read_text())["source"])
    tok = checkpoint_tokenizer(Path(json.loads((source/"plan.json").read_text())["checkpoint"]))
    torch.set_num_threads(3)
    with open_learner(archive) as (net,_,space):
        results = study(net.encoder.system, tok, net.writer, net.verifier, root, space=space,
                        calibration_manifest=archive/"speech.json", **args)
        print("Core language trial",results["heldout"])


if __name__=="__main__":
    main()
