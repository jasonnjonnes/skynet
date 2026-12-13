"""Grade the original learned response and retrieval on identical private inputs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from .continuous_worlds import curriculum, SEEDS
from .cue_pilot import LANES, REPEATS, MODES, reminders
from .uncapped_study import save


def _load(folder,i):
    p = folder/f"{i}.safetensors"
    log = json.loads((folder/f"{i}.json").read_text())
    if (log["checksum"]!=sha256(p.read_bytes()).hexdigest() or log["initial"]==log["final"]
            or len(log["history"])!=18 or any((r["readings"],r["events"],r["adam_step"])!=
               (16*j,5*j,j) for j,r in enumerate(log["history"],1))):
        raise ValueError("Changed or incomplete study")
    tensors = load_file(p)
    dims = (15,len(MODES),LANES)
    shapes = dict(original=(18,LANES,32,12),scores=(*dims,32,12),strength=dims)
    if any(tensors[k].shape!=shape or not tensors[k].isfinite().all() for k,shape in shapes.items()):
        raise ValueError("Invalid forecast")
    return tensors


def collate(preds,original,truth,active,strength):
    # [seed, world, mode, lane, input, output]. All models issued predictions
    # for every output. Only the grader selects the old focal channel.
    cols = active[:,:,None,:,None,:].expand(*preds.shape[:-1],3)
    decisions = preds.gather(-1,cols)>0
    previous = original[:,:,None].expand_as(preds).gather(-1,cols)>0
    targets = truth[:,:,None].expand_as(preds).gather(-1,cols)>0
    correct = decisions.eq(targets)
    focal = correct[...,0].double().mean(-1)
    by_seed = focal.mean((1,3))
    original_correct = previous.eq(targets)[...,0]
    changed = decisions[...,0]!=decisions[:,:,:1,...,0]
    def summarize(v):
        return v.transpose(0,2).flatten(1).double().mean(1)
    metrics = dict(accuracy=summarize(focal),side_accuracy=summarize(correct[...,1:]),
                   original=summarize(original_correct),
                   agreement=summarize(decisions[...,0]==previous[...,0]),
                   changed=summarize(changed),strength=summarize(strength),
                   over_half=summarize(strength>.5))
    return {mode:dict(**{k:float(v[j]) for k,v in metrics.items()},
                      paired=(by_seed[:,j]-by_seed[:,0]).tolist(),
                      by_seed=by_seed[:,j].tolist()) for j,mode in enumerate(MODES)}


def report(folder):
    plan = json.loads((folder/"plan.json").read_text())
    sealed = json.loads((folder/"sealed.json").read_text())
    if (sealed["parent"]!=plan["parent"] or plan["seeds"]!=list(SEEDS[:REPEATS])
            or plan["lanes"]!=LANES or plan["modes"]!=list(MODES)):
        raise ValueError("Incompatible cue study")
    runs = [_load(folder,i) for i in range(REPEATS)]
    worlds = [curriculum(i,lanes=LANES) for i in range(REPEATS)]
    names = [w.stage for w in worlds[0][:15]]
    def stack(field):
        return torch.stack([row[field][:15] for row in runs])
    def private(field):
        return torch.stack([torch.stack([getattr(w,field) for w in data[:15]]) for data in worlds])
    calls,original,strengths = stack("scores"),stack("original"),stack("strength")
    truth,active = private("truth"),private("active")
    result = {}
    for name in ("all","source","analog","challenge"):
        indices = [i for i,n in enumerate(names) if n==name or name=="all"]
        result[name] = collate(calls[:,indices],original[:,indices],truth[:,indices],
                               active[:,indices],strengths[:,indices])
    # Masking can make an unseen setting indistinguishable from a previous
    # one. Count collisions rather than choosing more favorable distractors.
    shared,distinct = {},{}
    for label in ("partial","unseen","sparse"):
        matches = []
        for i,data in enumerate(worlds):
            masks = reminders(data,i)[label].squeeze(2)
            old = torch.cat([w.x for w in data],1)
            same = (masks[:,:,None]==0)|(masks[:,:,None]==old[None])
            matches.append(same.all(-1).sum(-1))
        counts = torch.stack(matches)
        shared[label] = counts.flatten().bincount().tolist()
        if label=="partial":
            # Exploratory split of the very same probes. Count sensory
            # collisions entirely outside training and cue selection.
            cols = active[:,:,:,None,:1].expand(-1,-1,-1,32,-1)
            answers = truth.gather(-1,cols)>0
            for name,mask in (("unique",counts==1),("shared",counts>1)):
                row = dict(n=int(mask.sum()))
                for condition in ("none","partial","full","wrong"):
                    signs = calls[:,:,MODES.index(condition)].gather(-1,cols)>0
                    row[condition] = float((signs==answers)[mask].double().mean()) if mask.any() else None
                distinct[name] = row
    return dict(plan=plan,seconds=sealed["seconds"],scores=result,matching_inputs=shared,
                exploratory=distinct)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    root = cli.parse_args().folder
    torch.set_num_threads(2)
    summary = report(root)
    save(root/"results.json",summary)
    for mode,row in summary["scores"]["all"].items():
        print(mode,round(100*row["accuracy"],2),round(100*row["strength"],2))
