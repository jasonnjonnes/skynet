"""Run a paired, resumable study of selective replay on an advisory learner."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from shutil import copyfile
import time

import torch

from .continual_sleep import generation, prepare
from .skill_checkpoint import open_learner
from .skill_progress import evaluate, prime, summarize, writer_curve
from .skill_study import _save
from .sleep_checkpoint import load_sleep, save_sleep
from .wide_ledger import PatchLedger
from .wide_world_train import save_writer
from .world_development import development_checks, Review


def _state(module):
    return {name:t.detach().cpu().clone() for name,t in module.state_dict().items()}


def _branch(net, table, space, directory, *, seed, cycles, batch, n, mode, resume=None):
    core = net.encoder.system.model
    ledger = PatchLedger()
    directory.mkdir(exist_ok=False)
    inquiry,opt = prepare(net,net.inquiry_value,deploy=True)
    key = 19870412
    study = {}
    current = net.encoder.refresh()
    if not torch.equal(current.cues,table):
        raise RuntimeError("Wrong initial sensory encoding")
    if resume is None:
        records = [evaluate(net,table,seed=seed,n=n)]
        study["A"] = prime(net,table,seed=seed,n=n,phase="A")
        records.append(evaluate(net,table,seed=seed,n=n))
        review = Review(development_checks(net,table,batch,key=key))
        start,origin,training = 0,space,[]
    else:
        prior = json.loads((resume/"results.json").read_text())
        review,start = load_sleep(resume/"sleep.safetensors",inquiry,opt,space=space)
        if start!=prior["cycles"] or start>=cycles or (
            seed,batch,n,mode)!=(prior["seed"],prior["batch"],prior["n"],prior["mode"]):
            raise ValueError("Continue with the same protocol and a higher total cycle count")
        origin,study,records,training = (prior[k] for k in ("from_space","study","records","training"))
        for i in range(1,start+1):
            name = f"edit-{i}.safetensors"
            copyfile(resume/name,directory/name)
    try:
        for i in range(start+1,cycles+1):
            if i in (2,4):
                phase = "B" if i==2 else "A2"
                study[phase] = prime(net,current.cues,seed=seed,n=n,phase=phase)
            patch,visits,_,stats = generation(net,opt,inquiry,review,current,seed=seed,cycle=i,
                                  updates=1,batch=batch,replay_mode=mode,generation_seed=seed)
            patch.save(directory/f"edit-{i}.safetensors")
            patch.apply(core)
            ledger.add(patch)
            ledger.verify(core)
            current = net.encoder.refresh()
            checks = development_checks(net,current.cues,batch,review.initial,key=key)
            evidence,verdict = review.update(checks,visits)
            stats.update(cycle=i,review=asdict(verdict),evidence=asdict(evidence),
                         writer_evidence=asdict(review.writer_history[-1]))
            training.append(stats)
            # Graded outcomes never enter the review, optimizer or replay queue.
            exam = evaluate(net,current.cues,seed=seed,n=n)
            records.append(exam)
            _save(directory/f"cycle-{i}.json",dict(practice=stats,exam=exam))
            print(mode,i,"slots",stats["library"]["slots"],"credit",stats["credit_used"],
                  "replay",stats["replay"]["selected"],"A/B/C",
                  [round(exam[k]["active"][-1],4) for k in ("familiar","conflict","compound")],flush=True)
        # One last read of this very checkpoint under the strict single
        # match rule isolates interference from repeated study.
        bank = net.skills
        try:
            net.skills = bank.rebind(bank.space)
            net.skills.consensus = False
            strict = evaluate(net,current.cues,seed=seed,n=n)
        finally:
            net.skills = bank
        save_writer(directory,"learner",net)
        identity = net.save_library(current.cues,directory/"skills.safetensors")
        save_sleep(directory/"sleep.safetensors",review,inquiry,opt,space=identity,cycle=cycles)
        result = dict(seed=seed,batch=batch,n=n,mode=mode,from_space=origin,space=identity,cycles=cycles,
                      study=study,records=records,training=training,summary=summarize(records,reference=1),
                      before_conflict=summarize(records,reference=2),
                      single_match=strict,edits_from_cycle=start+1,
                      edits=ledger.report(),slots=len(net.skills.library))
        _save(directory/"results.json",result)
    finally:
        ledger.restore(core)
    _save(directory/"complete.json",dict(restored=True))
    return result


def compare(net,table,space,root,*,seed,cycles=4,batch=12,n=12):
    """Use identical parent parameters, task schedule, budgets and initial library."""
    if cycles<4 or batch%2 or batch<2 or not 1<=n<=12:
        raise ValueError("Need four cycles, paired practice and 1–12 tasks")
    root = Path(root)
    parent = _state(net)
    initial = net.skills
    frozen = [(p,p.requires_grad) for p in net.parameters()]
    modes = [(m,m.training) for m in net.modules()]
    _save(root/"plan.json",dict(seed=seed,cycles=cycles,batch=batch,n=n,space=space,
          initial_slots=len(initial.library),schedule=["A","sleep","B","sleep","sleep","A2","sleep"],
          modes=["selective","uniform"],writer_seed=seed+917))
    result = {}
    try:
        baseline = writer_curve(net,table,seed=seed+917,n=n)
        for mode in ("selective","uniform"):
            net.load_state_dict(parent)
            net.skills = initial.rebind(space)
            stats = _branch(net,table,space,root/mode,seed=seed,cycles=cycles,batch=batch,n=n,mode=mode)
            writer = _state(net.writer)
            circuits = _state(net.circuits)
            # The ledger has restored the original core. Change only the
            # contributor under test and replay identical, unfamiliar inputs.
            net.load_state_dict(parent)
            net.eval().requires_grad_(False)
            net.skills = initial
            net.writer.load_state_dict(writer)
            isolated = writer_curve(net,table,seed=seed+917,n=n)
            net.circuits.load_state_dict(circuits)
            combined = writer_curve(net,table,seed=seed+917,n=n)
            result[mode] = dict(writer=isolated,writer_and_groups=combined,progress=stats["summary"],
                                slots=stats["slots"])
            _save(root/mode/"isolated.json",dict(original=baseline,writer=isolated,writer_and_groups=combined))
    finally:
        net.load_state_dict(parent)
        net.skills = initial
        for p,flag in frozen:
            p.requires_grad_(flag)
            p.grad = None
        for m,flag in modes:
            m.training = flag
    _save(root/"comparison.json",dict(baseline=baseline,**result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--seed",type=int,default=537217)
    parser.add_argument("--cycles",type=int,default=4)
    parser.add_argument("--batch",type=int,default=12)
    parser.add_argument("--tasks",type=int,default=12)
    parser.add_argument("--diagnostics",action="store_true",
                        help="Also test cold speech recall and paired compound learning on the parent")
    parser.add_argument("--probe-seed",type=int,default=438179)
    parser.add_argument("--history-worlds",type=int,default=0,
                        help="Also build a new bank and compare it with a table given all study data")
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--library",type=Path)
    origin.add_argument("--resume",type=Path)
    args = parser.parse_args()
    if args.history_worlds<0:
        parser.error("Use a nonnegative number of history worlds")
    if args.resume and (args.diagnostics or args.history_worlds):
        parser.error("Parent diagnostics are only available on a new comparison")
    start = time.monotonic()
    torch.set_num_threads(3)
    with open_learner(args.archive,library=args.library,continuation=args.resume) as (net,table,space):
        print("Loaded learner",space,flush=True)
        if args.resume:
            prior = json.loads((args.resume/"results.json").read_text())
            _branch(net,table,space,args.root,seed=prior["seed"],batch=prior["batch"],
                    n=prior["n"],cycles=args.cycles,mode=prior["mode"],resume=args.resume)
        else:
            args.root.mkdir(parents=True,exist_ok=False)
            if args.diagnostics:
                from .compound_probe import diagnose
                from .continual_language import benchmark
                from .verified_regional import checkpoint_tokenizer
                source = args.archive
                for _ in range(2):
                    source = Path(json.loads((source/"plan.json").read_text())["source"])
                tok = checkpoint_tokenizer(Path(json.loads((source/"plan.json").read_text())["checkpoint"]))
                speech = benchmark(net.encoder.system,tok,net.writer,verifier=net.verifier,
                                   skill_store=args.root/"speech.safetensors",space=space,
                                   calibration_manifest=args.archive/"speech.json")
                _save(args.root/"speech.json",speech)
                print("Speech",speech["skills"]["fresh"],flush=True)
                probe = diagnose(net,table,seed=args.probe_seed,worlds=3)
                _save(args.root/"probe.json",probe)
                print("Conjunction",probe["on"]["conjunction"]["exact"],flush=True)
            if args.history_worlds:
                from .skill_study import study
                study(net,table,space,args.root/"history",seed=args.seed+131,
                      worlds=args.history_worlds,batch=48)
            compare(net,table,space,args.root,seed=args.seed,cycles=args.cycles,batch=args.batch,n=args.tasks)
    if not args.resume:
        _save(args.root/"complete.json",dict(restored=True,seconds=time.monotonic()-start))
    print("Restored parent",flush=True)


if __name__=="__main__":
    main()
