"""Replay saved joint checkpoints. Seal the world answers before grading."""
import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from .circuit_exam import local_table
from .circuit_baselines import predict as vote
from .circuit_panels import pack, panels, unpack
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious import features
from .teacher_exam import load
from .verifier_checkpoint import load_learner
from .wide_ledger import PatchLedger
from .wide_plasticity import WidePatch
from .wide_tables import tables
from .wide_world_core import CircuitEncoder
from .wide_world_exam import histories, predict
from .world_generations import learner
from .world_inquiry import inquire


def load_generation(net, root, seed, arm, cycles, ledger):
    """Rebuild an experimental branch on an unedited model. Caller owns undo."""
    encoder = net.encoder
    if arm == "initial":
        filename = f"initial-{seed}"
        cues = encoder.base.cues
    else:
        core = encoder.system.model
        for cycle in range(1,cycles+1):
            patch = WidePatch.load(root/f"patch-{seed}-{arm}-{cycle}.safetensors")
            patch.apply(core)
            ledger.add(patch)
        ledger.verify(core)
        cues = encoder.refresh().cues
        filename = f"net-{seed}-{arm}-{cycles}"
    load_learner(net, root/f"{filename}.safetensors")
    net.eval().requires_grad_(False)
    return cues


@torch.no_grad()
def forecast_cases(net, table, x, y, q, budgets):
    """Only observed pairs can change the learner's internal state."""
    result = {}
    state = net.empty(len(x))
    for n in budgets:
        state,_ = net.observe(state,x[:,n-4:n],y[:,n-4:n],table)
        logits = net.predict(state,q,table)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Invalid regional prediction")
        result[str(n)] = pack(torch.where(logits>0,-q,q)).short().cpu()
    return result


def batches(method, x, y, q, batch):
    responses = [method(i, x[i:i+batch], y[i:i+batch], q[i:i+batch])
                 for i in range(0,len(x),batch)]
    return {key:torch.cat([v[key] for v in responses]) for key in responses[0]}


@torch.no_grad()
def lock(root, batch, *, encoder=None):
    start = monotonic()
    if not (root/"complete.json").exists() or batch < 1:
        raise ValueError("Need a completed practice run and a positive batch size")
    plan = json.loads((root/"plan.json").read_text())
    if plan["offset"] + 3*plan["worlds"] > plan["inquiry_offset"]:
        raise ValueError("Overlapping inquiry and prediction panels")
    if encoder is None:
        core,tok = load(SimpleNamespace(checkpoint=Path(plan["checkpoint"])))
        encoder = CircuitEncoder(core.verified_learner(tok.get_vocab_size()))
    core = encoder.system.model
    device = core.tokens.weight.device
    initial = load_file(root/"baseline.safetensors")
    if not torch.equal(encoder.base.cues.cpu(),initial["cues"]):
        raise RuntimeError("Initial sensor codes differ from training")
    data = panels(device,worlds=plan["worlds"],offset=plan["offset"],variable=True)
    x,q = data.x.flatten(0,1),data.q.flatten(0,1)
    seen = histories(data,plan["noise_seed"])
    del data
    active = panels(device,worlds=plan["worlds"],offset=plan["inquiry_offset"])
    ax,ay,aq = [v.flatten(0,1) for v in (active.x[:,:,:20],active.y[:,:,:20],active.q)]
    del active
    direct = features(unpack(torch.arange(4096,device=device)))
    budgets = plan["budgets"]
    controls = {}
    for condition,y in seen.items():
        for arm, stages in tables(x,y,q,budgets).items():
            for n in budgets:
                controls[f"{condition}/{arm}/{n}"] = stages[str(n)]
        for n in budgets:
            latest = slice(max(0,n-8),n)
            recent = vote(local_table(x[:,latest],y[:,latest]),q)
            controls[f"{condition}/recent/{n}"] = pack(recent).short().cpu()
    save_new(root,"controls",controls)
    for seed in plan["seeds"]:
        net = learner(encoder,Path(plan["source"]),seed)
        # The historical direct writer starts at step 1000 with no new practice.
        old = {}
        for condition,y in seen.items():
            preds,_,_ = predict(net.writer.eval(),direct,x[:,:16],y[:,:16],q,budgets)
            old.update({f"{condition}/{n}":preds[str(n)] for n in budgets})
        save_new(root,f"direct-{seed}",old)
        for arm in ("initial",*plan["arms"]):
            ledger = PatchLedger()
            try:
                table = load_generation(net,root,seed,arm,plan["cycles"],ledger)
                stored = {}
                for condition,y in seen.items():
                    def make(_,a,b,c):
                        return forecast_cases(net,table,a,b,c,budgets)
                    values = batches(make,x,y,q,batch)
                    stored.update({f"{condition}/{k}":v for k,v in values.items()})
                def explore(i,a,b,c):
                    return inquire(net,table,a,b,c,seed=63198+i)
                policy = batches(explore,ax,ay,aq,batch)
                stored.update({f"inquiry/{k}":v for k,v in policy.items()})
                save_new(root,f"exam-{seed}-{arm}",stored)
                print(seed, arm, "locked",round(monotonic()-start,1),flush=True)
            finally:
                ledger.restore(core)
    dump(root/"locked.json",dict(seconds=monotonic()-start, batch=batch))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--batch",type=int,default=144)
    torch.set_num_threads(3)
    args = p.parse_args()
    lock(args.store,args.batch)
