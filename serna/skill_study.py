"""Measure fresh-session weight recall after a sleep on independent practice."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from .skill_control import fit_history
from .skill_panels import controls, panels, score, stats
from .world_skills import WorldSkills


def _learn(net, table, x, y):
    state = net.empty(len(x))
    for a,b in zip(x.split(4,1), y.split(4,1), strict=True):
        state,_ = net.observe(state,a,b,table)
    return state


def _predict(net, state, table, questions):
    return torch.where(net.predict(state,questions,table)>0,-questions,questions)


def _save(path, record):
    with path.open("x") as f:
        json.dump(record,f,indent=2,allow_nan=False)


@torch.no_grad()
def _sleep(net, table, space, ep, batch, path):
    # All classes learn in parallel. No row can consult another row's answers.
    net.bind_library(table,space=space)
    bank = WorldSkills(space)
    counts = Counter()
    for i in range(0,len(ep.x),batch):
        s = slice(i,i+batch)
        live = _learn(net,table,ep.x[s],ep.y[s])
        counts.update(bank.promote(net,live,table,ep.q[s],ep.truth[s]))
        print("sleep",dict(counts),flush=True)
    bank.save(path)
    return dict(counts,slots=len(bank.library),bytes=path.stat().st_size)


@torch.no_grad()
def _exam(net, table, space, ep, batch, path, support, history):
    bank = net.bind_library(table,space=space,path=path)
    arms = {"empty":WorldSkills(space), "both":bank}
    for name in ("memory","skill"):
        arms[name] = WorldSkills(space,library=bank.library,memory=name=="memory",skills=name=="skill")
    answers = defaultdict(list)
    recalls = Counter()
    for i in range(0,len(ep.x),batch):
        s = slice(i,i+batch)
        x,y,q = ep.x[s,:support],ep.y[s,:support],ep.q[s]
        # Recall now affects subsequent experience, so replay the same
        # observations from an independent clean stream for every arm.
        for name,arm in arms.items():
            net.skills = arm
            adapted = _learn(net,table,x,y)
            hit = adapted.retrieval
            answers[name].append(_predict(net,adapted,table,q))
            recalls[name+"_memories"] += int(hit.memories.sum())
            recalls[name+"_rows"] += int(hit.skills.sum())
    predictions = {k:torch.cat(v) for k,v in answers.items()}
    net.skills = bank
    predictions.update(controls(ep,support))
    predictions["history"] = history(ep.x[:,:support],ep.y[:,:support],ep.q)
    return dict(recalls=dict(recalls),scores=score(ep,predictions))


@torch.no_grad()
def study(net, table, space, root, *, seed, worlds, batch=32, support=8):
    if batch<1 or support!=8:
        raise ValueError("Use a positive batch size and eight support observations")
    root = Path(root)
    root.mkdir(parents=True,exist_ok=False)
    data = panels(seed,worlds,table.device)
    result = dict(seed=seed,worlds=worlds,space=space,batch=batch,support=support,
                  primary="both minus empty on new combinations, exact whole states",
                  checkpoint_parameters=sum(p.numel() for p in net.encoder.system.model.parameters()),
                  verifier_steps=int(net.verifier.trained_steps),token_steps=int(net.verifier.token_steps),
                  panels=stats(seed,worlds))
    _save(root/"plan.json",result)
    path = root/"library.safetensors"
    original = net.skills
    try:
        training = data.pop("train")
        result["promotion"] = _sleep(net,table,space,training,batch,path)
        history = fit_history(torch.cat([training.x,training.q],1),
                              torch.cat([training.y,training.truth],1))
        for name,ep in data.items():
            panel = _exam(net,table,space,ep,batch,path,support,history)
            _save(root/f"{name}.json",panel)
            result[name] = panel
            print(name,panel["recalls"],{k:round(v["accuracy"],5)
                  for k,v in panel["scores"].items()},flush=True)
        _save(root/"results.json",result)
    finally:
        net.skills = original
    return result


def continue_sleep(archive, library, root, *, seed, batch=24, device=None):
    """Exercise one normal inquiry/writer generation from a saved library."""
    from .continual_sleep import prepare, generation
    from .skill_checkpoint import open_learner
    from .verifier_checkpoint import load_learner
    from .wide_world_train import save_writer
    from .world_development import development_checks, Review
    from .world_value import ReadingValue

    if batch<2 or batch%2:
        raise ValueError("Sleep needs a positive, paired batch")
    root = Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with open_learner(archive,library=library,device=device) as (net,table,space):
        core = net.encoder.system.model
        before = len(net.skills.library)
        inquiry,opt = prepare(net,net.inquiry_value,deploy=True)
        current = net.encoder.refresh()
        first = development_checks(net,table,12,key=19870412)
        review = Review(first)
        patch,records,_,stats = generation(net,opt,inquiry,review,current,
                                     seed=seed,cycle=1,updates=2,batch=batch)
        patch.save(root/"edit.safetensors")
        with patch.preview(core):
            endpoint = net.encoder.refresh().cues
            checks = development_checks(net,endpoint,12,first,key=19870412)
            review.update(checks,records)
            save_writer(root,"learner",net)
            identity = net.save_library(endpoint,root/"skills.safetensors")
            from .sleep_checkpoint import save_sleep
            save_sleep(root/"sleep.safetensors",review,inquiry,opt,space=identity,cycle=1)
            restored = core.world_learner(net.encoder.system.vocabulary,encoder=net.encoder)
            restored.inquiry_value = ReadingValue().to(table.device)
            load_learner(restored,root/"learner.safetensors")
            restored.eval().requires_grad_(False)
            restored.bind_library(endpoint,path=root/"skills.safetensors")
            again = development_checks(restored,endpoint,12,first,key=19870412)
            if (restored.skills.space!=identity or identity==space
                    or abs(again.efficiency-checks.efficiency)>=.001
                    or not torch.equal(again.retained,checks.retained)):
                raise RuntimeError("Reloaded learner failed the development check")
            for kind in ("memory","skill"):
                pairs = zip(restored.skills.library.entries(kind),net.skills.library.entries(kind),
                            strict=True)
                if any(a.name!=b.name or not torch.equal(a.weights,b.weights) for a,b in pairs):
                    raise RuntimeError("Reload changed active weights")
            stats.update(seed=seed,batch=batch,library_path=str(library),before=before,
                         after=len(restored.skills.library),loaded=True,pre=first.efficiency,
                         post=checks.efficiency,reloaded=again.efficiency,space=identity,from_space=space)
            _save(root/"results.json",stats)
    _save(root/"complete.json",dict(restored=True))
    return stats


def main():
    from .skill_checkpoint import open_learner
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--worlds",type=int,default=12)
    parser.add_argument("--batch",type=int,default=32)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--language",action="store_true",help="Also check the separate speech library")
    mode.add_argument("--sleep-from",type=Path,help="Run one further sleep from this saved library")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.sleep_from:
        report = continue_sleep(args.archive,args.sleep_from,args.root,seed=args.seed,batch=args.batch)
        print("Sleep",report["library"],flush=True)
        return
    with open_learner(args.archive) as (net,table,space):
        study(net,table,space,args.root,seed=args.seed,worlds=args.worlds,batch=args.batch)
        if args.language:
            from .continual_language import benchmark
            from .verified_regional import checkpoint_tokenizer
            source = args.archive
            for _ in range(2):
                source = Path(json.loads((source/"plan.json").read_text())["source"])
            tok = checkpoint_tokenizer(Path(json.loads((source/"plan.json").read_text())["checkpoint"]))
            result = benchmark(net.encoder.system,tok,net.writer,verifier=net.verifier,
                               skill_store=args.root/"speech.safetensors",space=space,
                               calibration_manifest=args.archive/"speech.json")
            _save(args.root/"language.json",result)
            print("Speech",result["skills"]["fresh"],flush=True)
    _save(args.root/"complete.json",dict(restored=True))


if __name__=="__main__":
    main()
