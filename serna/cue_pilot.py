"""Study whether input-only reminders restore learned world behavior."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from safetensors.torch import save_file
import torch

from .circuit_panels import unpack
from .base import load_base
from .continuous_run import experience
from .continuous_worlds import curriculum, SEEDS
from .learner_generations import branch, Config, _versions, _verify
from .memory_pilot import LANES, REPEATS
from .pathway_exam import _arm
from .uncapped_study import fingerprint, pristine, save


MODES = ("none","partial","partial_four","full","full_four","wrong","unseen","sparse")


def reminders(worlds,index):
    """Only old input vectors. Never select by the response or probe performance."""
    rng = torch.Generator().manual_seed(50731+index)
    old = torch.stack([w.x for w in worlds[:-3]])
    n,b,t,d = old.shape
    pick = torch.rand(n,b,t,generator=rng).argsort(-1)[...,:4]
    familiar = old.gather(2,pick[...,None].expand(-1,-1,-1,d))
    hide = torch.rand(n,b,4,d,generator=rng).argsort(-1)
    partial = familiar.scatter(-1,hide[...,:2],0.)
    sparse = familiar.scatter(-1,hide[...,:d//2],0.)
    # Draw unfamiliar settings from the public pool, never from a private probe.
    public = torch.randperm(1<<d,generator=torch.Generator().manual_seed(325979)).chunk(2)[0]
    used = torch.cat([w.x for w in worlds])
    used = ((used>0).long()<<torch.arange(d)).sum(-1)
    unused = public[~torch.isin(public,used.flatten())]
    unseen = unpack(unused[torch.randperm(len(unused),generator=rng)[:n*b]]).reshape(n,b,1,d)
    return dict(partial=partial[:,:,:1],partial_four=partial,full=familiar[:,:,:1],
                full_four=familiar,wrong=partial[:,:,:1].roll(3,0),
                unseen=unseen.scatter(-1,hide[:,:,:1,:2],0.),sparse=sparse[:,:,:1])


@torch.no_grad()
def read(net,table,state,cues,queries):
    """Each sensory event starts from the same immutable endpoint."""
    outputs, strengths = [], []
    for j,q in enumerate(queries):
        trial, levels = [], []
        for mode in MODES:
            presented = state
            strength = state.context.new_zeros(len(state.context),1)
            if mode!="none":
                presented,strength = net.observe(state,cues[mode][j].to(table.device),None,table)
            # The association is fixed before the private questions enter predict.
            trial.append(net.predict(presented,q.to(table.device),table))
            levels.append(strength[:,0])
        outputs.append(torch.stack(trial))
        strengths.append(torch.stack(levels))
    return torch.stack(outputs).cpu(),torch.stack(strengths).cpu()


def follow(base,folder,index):
    worlds = curriculum(index,lanes=LANES)
    writer = branch(base,2048,Config(),index)
    writer.requires_grad_(True)
    initial = fingerprint(writer)
    opt = torch.optim.AdamW(writer.parameters(),lr=.0007,weight_decay=0.)
    originals,history = [],[]
    with _arm(base,False,False):
        net,table = base.net,base.table
        state = net.empty(LANES,infer_context=True,associate=True)
        for i,w in enumerate(worlds,1):
            state,out,record = experience(net,table,state,w.x,w.y,w.q,opt)
            if (record["readings"],record["events"],record["adam_step"])!=(16*i,5*i,i):
                raise RuntimeError("Lost continuous state")
            originals.append(out[:,-1])
            history.append(record)
        final = fingerprint(writer)
        links = state.working.associations.links
        version = links._version
        scores,levels = read(net,table,state,reminders(worlds,index),[w.q for w in worlds[:-3]])
        if (version!=links._version or final!=fingerprint(writer) or final==initial or
                not scores.isfinite().all() or not levels.isfinite().all()):
            raise RuntimeError("Invalid cue-only assessment")
    path = folder/f"{index}.safetensors"
    save_file(dict(scores=scores,strength=levels,original=torch.stack(originals)),path)
    save(folder/f"{index}.json",dict(history=history,initial=initial,final=final,
         links_per_lane=links[0].numel(),checksum=sha256(path.read_bytes()).hexdigest()))


def run(base,folder):
    base._check()
    if base.net.bits!=12 or base.net.writer.expansion is not None:
        raise ValueError("Use the clean regional parent")
    folder.mkdir(exist_ok=False,parents=True)
    save(folder/"plan.json",dict(parent=base.identity,lanes=LANES,modes=MODES,seeds=SEEDS[:REPEATS],
         primary="one input with two missing sensors vs no reminder, first 15 worlds, focal accuracy",
         secondary="other cues, other outputs, agreement with original decisions and familiarity"))
    locked = _versions(base)
    start = perf_counter()
    for i in range(REPEATS):
        with pristine(base):
            follow(base,folder,i)
        _verify(base,locked)
        print("Completed cue run",i,round(perf_counter()-start,1),"s",flush=True)
    save(folder/"sealed.json",dict(parent=base.identity,seconds=perf_counter()-start))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base",required=True,type=Path)
    cli.add_argument("--output",required=True,type=Path)
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(51981)
    torch.use_deterministic_algorithms(True,warn_only=True)
    run(load_base(args.base),args.output)
