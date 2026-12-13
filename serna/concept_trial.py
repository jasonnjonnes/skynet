"""Controlled, library-free transfer exam after native concept consolidation."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file, save

from .concept_learning import PredictionEdit
from .core_transfer import study, evaluate, compare
from .skill_checkpoint import open_learner
from .skill_study import _save
from .world_skills import WorldSkills


def _identity(space,axes,weight):
    digest = sha256(space.encode())
    for value in (axes,weight):
        digest.update(value.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def _save_practice(path,coach):
    # The policy uses SGD without momentum. All continuing state is here.
    data = {"stability":coach.stability,"count":torch.tensor(len(coach.replay))}
    data.update({"policy."+k:v for k,v in coach.policy.state_dict().items()})
    for i,episode in enumerate(coach.replay):
        for k,v in episode.items():
            data[f"episode.{i}.{k}"] = v if torch.is_tensor(v) else torch.tensor(v)
    with path.open("xb") as stream:
        stream.write(save({k:t.detach().cpu().contiguous() for k,t in data.items()}))


def _load_practice(path,coach):
    data = load_file(path)
    coach.policy.load_state_dict({k[7:]:v for k,v in data.items() if k.startswith("policy.")})
    if data["stability"].shape!=coach.stability.shape or not 0<=int(data["count"])<=3:
        raise ValueError("Invalid practice history")
    coach.stability.copy_(data["stability"])
    for i in range(int(data["count"])):
        prefix = f"episode.{i}."
        episode = {key[len(prefix):]:value.to(coach.device)
                   for key,value in data.items() if key.startswith(prefix)}
        episode["borrowed"] = int(episode["borrowed"])
        coach.replay.append(episode)


def save_consolidated(net,directory):
    """Save further experience as an independent branch of the original core."""
    coach = net.foundation
    if coach is None or not coach.parent or net.skills is None:
        raise ValueError("A training session and its parent are required")
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    patch = PredictionEdit(coach.source,coach.weights())
    identity = _identity(coach.parent,coach.axes,patch.after)
    patch.save(directory/"prediction.safetensors")
    with (directory/"decoder.safetensors").open("xb") as handle:
        handle.write(save(dict(axes=coach.axes.cpu().contiguous())))
    net.skills.rebind(identity).save(directory/"skills.safetensors")
    _save_practice(directory/"practice.safetensors",coach)
    _save(directory/"results.json",dict(parent=coach.parent,identity=identity,mode="continued",
          memory=net.skills.memory,skills=net.skills.skills,scale_by_margin=coach.scale_by_margin,
          weights=patch.size,practice_sha256=sha256((directory/"practice.safetensors").read_bytes()).hexdigest()))
    return identity


@contextmanager
def use_branch(net,space,directory,*,resume=False):
    """Reopen an endpoint on its exact original parent. Default is inference
    with no access to training data, a saved policy or a task library.
    """
    directory = Path(directory)
    result = json.loads((directory/"results.json").read_text())
    if result["parent"]!=space:
        raise ValueError("Wrong core parent")
    prior,bank = net.foundation,net.skills
    flags = getattr(net.encoder,"capture_reflection",False)
    edit = PredictionEdit.load(directory/"prediction.safetensors")
    try:
        net.foundation = net.skills = None
        learner = net.enable_core_learning()
        learner.parent = space
        learner.scale_by_margin = result.get("scale_by_margin",False)
        decoder = directory/"decoder.safetensors"
        if not decoder.exists():
            decoder = directory.parent/"decoder.safetensors"
        axes = load_file(decoder)["axes"].to(learner.device)
        if (axes.shape!=learner.axes.shape or not torch.isfinite(axes).all()
                or _identity(space,axes,edit.after)!=result["identity"]):
            raise ValueError("Inconsistent core or sensory projection")
        learner.axes = axes
        if not resume:
            with edit.preview(net.encoder.system.model):
                yield learner
            return
        practice = directory/"practice.safetensors"
        if ("practice_sha256" in result and
                sha256(practice.read_bytes()).hexdigest()!=result["practice_sha256"]):
            raise ValueError("Mismatched training history")
        access = result["mode"]=="guided"
        net.skills = WorldSkills.load(directory/"skills.safetensors",result["identity"],
                    memory=result.get("memory",access),skills=result.get("skills",access))
        _load_practice(practice,learner)
        edit.apply(net.encoder.system.model)
        try:
            yield learner
        finally:
            # A resumed training session may now contain additional commits.
            # Always return the shared model to the actual starting weights.
            with torch.no_grad():
                learner.head.weight.copy_(learner.source)
    finally:
        net.foundation,net.skills = prior,bank
        net.encoder.capture_reflection = flags


@contextmanager
def open_consolidated(archive,branch,*,continuation=None,device=None,resume=False,language=None):
    """Rebuild the regional parent and apply only the selected native edit."""
    with open_learner(archive,continuation=continuation,device=device,attach_library=False) as (net,table,space):
        with use_branch(net,space,branch,resume=resume):
            if language is None:
                yield net,table
            else:
                from .language_consolidation import language_overlay
                with language_overlay(net.encoder.system,language,space):
                    # The language edit is upstream of the native predictor.
                    # Refresh input features under both edits before scoring.
                    yield net,net.encoder.refresh().cues


@torch.no_grad()
def trial(net,table,space,root,*,seed=361921,cycles=4,batch=12,n=8):
    """Pair three policies with identical input draws and starting parameters."""
    if not 1<=cycles<=4 or not 1<=batch<=12 or not 1<=n<=8:
        raise ValueError("Expected up to four cycles, twelve practice streams and eight exam streams")
    if net.foundation is not None or net.skills is None:
        raise ValueError("Use a fresh parent with an empty or existing bank")
    root = Path(root)
    root.mkdir(parents=True,exist_ok=False)
    initial = net.skills
    flags = getattr(net.encoder,"capture_reflection",False)
    coach = net.enable_core_learning()
    parent = coach.weights()
    axes = coach.axes.clone()
    summary = {}
    plan = dict(seed=seed,cycles=cycles,batch=batch,n=n,parent=space,initial_slots=len(initial.library),
                arms=["replay","unassisted","guided"],frozen_decoder=True)
    try:
        _save(root/"plan.json",plan)
        with (root/"decoder.safetensors").open("xb") as stream:
            stream.write(save(dict(axes=axes.cpu().contiguous())))
        coach.enabled = False
        local = evaluate(net,table,seed=seed,n=n)
        coach.enabled = True
        before = evaluate(net,table,seed=seed,n=n)
        _save(root/"baseline.json",dict(local=local,untrained=before))
        for mode in plan["arms"]:
            folder = root/mode
            folder.mkdir()
            net.foundation = None
            coach = net.enable_core_learning()
            coach.axes = axes.clone()
            net.skills = initial.rebind(space) if mode=="guided" else WorldSkills(space)
            # Keep a full promotion audit under each condition. Disable reads
            # in both controls, even after new entries have been accepted.
            if mode!="guided":
                net.skills.memory = net.skills.skills = False
            reports = []
            for cycle in range(1,cycles+1):
                readings = study(seed=seed,cycle=cycle,batch=batch,device=table.device)
                report = net.learn_experience(table,*readings,guided=mode!="replay")
                report.update(cycle=cycle,slots=len(net.skills.library))
                reports.append(report)
                _save(folder/f"cycle-{cycle}.json",report)
                print(mode,cycle,"live",round(report["live_gain"],5),
                      "sleep",round(report["sleep_gain"],5),"borrowed",report["borrowed"],flush=True)
            patch = PredictionEdit(parent,coach.weights())
            patch.save(folder/"prediction.safetensors")
            identity = _identity(space,axes,patch.after)
            _save_practice(folder/"practice.safetensors",coach)
            net.skills.rebind(identity).save(folder/"skills.safetensors")
            # Freeze all endpoints before grading. Load the weight edit from
            # disk on an empty learner. No learned gate or history is read.
            _save(folder/"results.json",dict(parent=space,identity=identity,mode=mode,
                                             scale_by_margin=coach.scale_by_margin,
                                             practice_sha256=sha256((folder/"practice.safetensors").read_bytes()).hexdigest(),
                                             weights=patch.size,training=reports))
            patch.undo(net.encoder.system.model)
            with use_branch(net,space,folder):
                after = evaluate(net,table,seed=seed,n=n)
            summary[mode] = dict(exam=after,vs_parent=compare(before,after),vs_local=compare(local,after))
            _save(folder/"exam.json",summary[mode])
            print(mode,"repeat",after["repeat"]["accuracy"],"new component",
                  after["related"]["target_auc"],flush=True)
        _save(root/"comparison.json",summary)
    finally:
        coach.head.weight.copy_(parent)
        net.foundation,net.skills = None,initial
        net.encoder.capture_reflection = flags
    if not torch.equal(coach.weights(),parent):
        raise RuntimeError("Native forecast did not restore")
    _save(root/"complete.json",dict(restored=True))
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("root",type=Path)
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--continuation",type=Path)
    origin.add_argument("--library",type=Path)
    parser.add_argument("--seed",type=int,default=361921)
    parser.add_argument("--cycles",type=int,default=4)
    parser.add_argument("--batch",type=int,default=12)
    parser.add_argument("--streams",type=int,default=8)
    parser.add_argument("--language",action="store_true")
    args = parser.parse_args()
    start = monotonic()
    torch.set_num_threads(3)
    args.root.mkdir(parents=True,exist_ok=False)
    with open_learner(args.archive,continuation=args.continuation,library=args.library) as (net,table,space):
        net.encoder.capture_reflection = True
        if not torch.equal(net.encoder.refresh().cues,table):
            raise RuntimeError("Inconsistent core encoding")
        if args.language:
            from .language_consolidation import study as language_study
            from .verified_regional import checkpoint_tokenizer
            source = args.archive
            for _ in range(2):
                source = Path(json.loads((source/"plan.json").read_text())["source"])
            tok = checkpoint_tokenizer(Path(json.loads((source/"plan.json").read_text())["checkpoint"]))
            language_study(net.encoder.system,tok,net.writer,net.verifier,args.root/"language-core",
                           calibration_manifest=args.archive/"speech.json",steps=12,length=32,
                           documents=32,batch=4,per_region=4096,space=space)
        trial(net,table,space,args.root/"world",seed=args.seed,cycles=args.cycles,
              batch=args.batch,n=args.streams)
    _save(args.root/"complete.json",dict(restored=True,seconds=monotonic()-start))


if __name__=="__main__":
    main()
