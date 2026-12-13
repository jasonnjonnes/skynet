"""Single-condition continuous study with live regional and learner updates."""
from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import asdict
import gc
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from .base import load_base
from . import continuous_banks as banks
from .continuous_run import BUDGETS, detach
from .continuous_worlds import curriculum, LANES, SEEDS
from .custom import Action, Event, REGIONS
from .language import _precision
from .learner_generations import branch, Config
from .pathway_exam import _arm
from .sleep_checkpoint import _pack
from .subconscious import effect
from .uncapped_study import fingerprint, save
from .verifier_targets import targets
from .world_development import slow_predictions


RATES = dict(writer=.0007, learner=.0007, verifier=.0007, core=.00002, banks=.002)


def _release(device):
    # A graph, a bank update and an encoder refresh have different allocation
    # patterns. Release unused blocks before WDDM starts paging to system RAM.
    if device.type=="cuda":
        torch.cuda.empty_cache()


def _groups(base):
    """Each trainable matrix occurs once. Both the writer and edit judge are shared."""
    groups = {key: {} for key in RATES}
    seen = set()
    for label, module in (("writer",base.net.writer), ("verifier",base.net.verifier),
                          ("learner",base.net), ("core",base.core)):
        for name, p in module.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            group = "banks" if label=="core" and ".skills." in name else label
            groups[group][name] = p
    return groups


@contextmanager
def unlocked(base):
    """Use on a disposable parent. Restore flags but retain all learned values."""
    flags = [(p,p.requires_grad) for p in base.net.parameters()]
    try:
        with base.editor.gradients(), _arm(base,False,False):
            base.core.eval()
            base.net.requires_grad_(True)
            groups = _groups(base)
            if not all(p.requires_grad for g in groups.values() for p in g.values()):
                raise RuntimeError("Frozen model parameter")
            yield JointUpdate(groups)
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)


class JointUpdate:
    def __init__(self, groups):
        self.sizes = {k:sum(p.numel() for p in g.values()) for k,g in groups.items()}
        self.dense = {k:g for k,g in groups.items() if k!="banks"}
        self.opt = torch.optim.AdamW([dict(params=list(g.values()),lr=RATES[k])
                                      for k,g in self.dense.items()],weight_decay=0.)
        self.moments = {}
        self.touched = set()
        self.step = 0

    @torch.no_grad()
    def apply(self, core, records):
        self.step += 1
        counts = banks.update(core,records,self.moments,self.step,RATES["banks"])
        _release(counts.device)
        live = {}
        for key, group in self.dense.items():
            torch.nn.utils.clip_grad_norm_(list(group.values()),1.,error_if_nonfinite=True)
            live[key] = [(name,p,p.detach().clone()) for name,p in group.items() if p.grad is not None]
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        changed = {}
        for key, rows in live.items():
            sizes = torch.stack([(p!=old).sum() for _,p,old in rows]).tolist()
            self.touched.update((key,n) for (n,_,_),size in zip(rows,sizes,strict=True) if size)
            changed[key] = sum(sizes)
            if not torch.stack([p.isfinite().all() for _,p,_ in rows]).all():
                raise FloatingPointError("Invalid persistent update")
        head = core.native_writer.expansion.layers[-1].weight
        if int(self.opt.state[head]["step"])!=self.step:
            raise RuntimeError("Lost AdamW history")
        return dict(adam_step=self.step,changed=changed,regional=counts.tolist())


@contextmanager
def _sensory(base, visible):
    """Recompute the same calibrated features with gradients on lesson inputs.

    Input-only, independent one-token events. No target, probe, or state from
    another sample enters the encoding. Other entries use the current cache.
    """
    net, core = base.net, base.core
    enc = net.encoder
    ids = ((visible>0).long()<<torch.arange(net.bits,device=visible.device)).sum(-1).unique()
    event = torch.full_like(ids,Event.OUTCOME)
    with _precision(ids.device):
        step = core.observe_inputs(enc.inputs[ids], event, core.initial_state(len(ids)),
                                   update_memory=False, handoff="direct")
        h = step.hidden[:,0]
        signal = torch.cat((h,core.action_embedding.weight[Action.REFLECT].expand(len(h),-1)),-1)
        reflect = core.predictor[1](core.predictor[0](signal)).float()
    old = enc.reflection
    try:
        enc.reflection = old.index_copy(0,ids,reflect)
        yield base.table.index_copy(0,ids,h.float() @ enc.readout)
    finally:
        enc.reflection = old


def _delayed(net, table, old, state, prior_batch, x, signed, logits):
    # The next public batch also provides a delayed target for the verifier.
    # Nothing from the held-out probes ever enters its sleep loss.
    with torch.no_grad():
        labels = targets(net.predict(old,x,table),logits,slow_predictions(net,old,x,table),
                         slow_predictions(net,state,x,table),signed,prior_batch,old.experience.x,x)
    return state.monitor.last.sleep_loss(*labels)


def experience(base, state, x, y, q, learner):
    """Keep the old measurement budgets and take one persistent step per world."""
    x,y,q = (v.to(base.table.device) for v in (x,y,q))
    net = base.net
    learner.opt.zero_grad(set_to_none=True)
    probes,losses,advice = [],[],[]
    last = 0
    with banks.capture(base.core) as records, _sensory(base,x) as table:
        for stop in BUDGETS:
            if stop:
                batch,obs = x[:,last:stop],y[:,last:stop]
                if last:
                    logits = net.predict(state,batch,table)
                    signed = effect(batch,obs)
                    losses.append(F.softplus(-logits*signed).mean())
                    advice.append(_delayed(net,table,old,state,previous,batch,signed,logits))
                old,previous = state,batch
                # There is no later visible forecast to backpropagate through
                # the final observation. Still make and retain its local writes.
                with torch.set_grad_enabled(stop!=BUDGETS[-1]):
                    state,_ = net.observe(state,batch,obs,table,train_core=True)
            with torch.no_grad():
                probes.append(net.predict(state,q,table))
            last = stop
        result = torch.stack(probes,1).cpu()
        loss, verifier = torch.stack(losses).mean(), torch.stack(advice).mean()
        if not result.isfinite().all() or not (loss+verifier).isfinite():
            raise FloatingPointError("Nonfinite prediction or loss")
        (loss+verifier).backward()
    state = detach(state)
    _release(x.device)
    record = learner.apply(base.core,records)
    record.update(events=state.events,readings=state.experience.x.size(1),
                  loss=float(loss.detach()),verifier_loss=float(verifier.detach()))
    if (state.events!=learner.step*5 or record["readings"]!=learner.step*16
            or not (state.memory.count==record["readings"]).all()):
        raise RuntimeError("Stream continuity failure")
    _release(x.device)
    base.refresh()
    _release(x.device)
    return state,result,record


def _snapshot(base, folder, state, learner):
    # Retain a preselected endpoint, never select by a probe result.
    identity = base.save(folder/"endpoint")
    tensors = {}
    tree = _pack(dict(stream=asdict(state),banks=learner.moments,
                      adam=learner.opt.state_dict(),step=learner.step),tensors)
    save_file(tensors,folder/"0-unlocked-stream.safetensors",
              metadata={"tree":json.dumps(tree,separators=(",",":")),"endpoint":identity})
    return identity


def follow(base, folder, index, width, start):
    writer = branch(base,width,Config(),index)
    initial = fingerprint(writer)
    history, predictions = [],[]
    with unlocked(base) as learner:
        state = base.net.empty(LANES)
        _release(base.table.device)
        for world in curriculum(index,lanes=LANES):
            state,scores,record = experience(base,state,world.x,world.y,world.q,learner)
            history.append(record)
            predictions.append(scores)
            if learner.step==1 or learner.step%3==0:
                print("replica",index+1,"world",learner.step,"loss",round(record["loss"],5),
                      "bank edits",int(torch.tensor(record["regional"]).sum()),
                      "other edits",record["changed"],"elapsed",round(perf_counter()-start,1),
                      "peak MiB",round(torch.cuda.max_memory_allocated()/2**20),
                      "peak reserved MiB",round(torch.cuda.max_memory_reserved()/2**20),flush=True)
    total = torch.tensor([r["regional"] for r in history]).sum(0)
    if not (total.sum(-1)>0).all() or initial==fingerprint(writer):
        raise RuntimeError("Missing regional or writer updates")
    path = folder/f"{index}-unlocked-scores.safetensors"
    save_file({"scores":torch.stack(predictions)},path)
    dormant = [k+"."+n for k,g in learner.dense.items() for n in g if (k,n) not in learner.touched]
    endpoint = _snapshot(base,folder,state,learner) if index==0 else None
    save(folder/f"{index}-unlocked.json",dict(index=index,arm="unlocked",width=width,isolated=False,
         initial=initial,final=fingerprint(writer),history=history,parameters=learner.sizes,
         groups_changed=int((total>0).sum()),regions=REGIONS,unchanged_tensors=dormant,
         endpoint=endpoint,checksum=sha256(path.read_bytes()).hexdigest()))


def _completed(folder, plan):
    """Only skip fully committed replicas, never reconstruct a partial world."""
    from .continuous_report import _load
    if ((folder/"sealed.json").exists() or
            json.loads((folder/"plan.json").read_text())!=plan):
        raise ValueError("Expected an unfinished run with exactly this plan")
    complete = 0
    for i in range(len(SEEDS)):
        if (folder/f"{i}-unlocked.json").exists():
            if i!=complete:
                raise ValueError("Nonconsecutive runs")
            _load(folder,"unlocked",i,plan)
            complete += 1
        elif (folder/f"{i}-unlocked-scores.safetensors").exists():
            raise ValueError("Partial replica present")
    return complete


def run(parent, folder, width=2048, *, resume=False, one_replica=False):
    start = perf_counter()
    identity = json.loads((parent/"base.json").read_text())["identity"]
    plan = dict(parent=identity,arms=["unlocked"],seeds=list(SEEDS),lanes=LANES,
         width=width,isolated=False,budgets=list(BUDGETS),rates=RATES,snapshot=0,
         primary="change in early gain over arrival, last two vs first two blocks")
    if resume:
        first = _completed(folder,plan)
        print("Verified completed replicas",first,flush=True)
    else:
        folder.mkdir(exist_ok=False,parents=True)
        save(folder/"plan.json",plan)
        first = 0
    for i in range(first,len(SEEDS)):
        print("Loading independent replica",i+1,flush=True)
        base = load_base(parent)
        if base.identity!=identity or base.net.bits!=12 or base.net.writer.expansion is not None:
            raise ValueError("Expected the original parent")
        follow(base,folder,i,width,start)
        del base
        gc.collect()
        torch.cuda.empty_cache()
        if one_replica and i+1<len(SEEDS):
            print("Saved complete replica",i+1,flush=True)
            return
    save(folder/"sealed.json",dict(parent=identity,resumed_after=first,
         seconds=(folder/f"{len(SEEDS)-1}-unlocked.json").stat().st_mtime
                 -(folder/"plan.json").stat().st_mtime,session_seconds=perf_counter()-start))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--resume",action="store_true",help="Continue between completed replicas")
    cli.add_argument("--one-replica",action="store_true",help="Return after the next complete stream")
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(51981)
    torch.use_deterministic_algorithms(True,warn_only=True)
    run(args.base,args.output,resume=args.resume,one_replica=args.one_replica)
