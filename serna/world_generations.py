"""Joint practice of the regional learner, plus matched experience without delayed credit."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from .language import _stories, _windows
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious_sleep import writer
from .teacher_exam import load
from .wide_ledger import PatchLedger
from .wide_world_core import CircuitEncoder
from .wide_world_train import language_guard, save_writer
from .world_development import Review, development_checks, practice


def learner(encoder, source, seed):
    system = encoder.system
    original = writer(source, seed, 1000, system.model.tokens.weight.device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(861720+seed)
        return system.model.world_learner(system.vocabulary, writer=original, encoder=encoder)


def train(args):
    if (args.cycles < 4 or args.batch <= 0 or args.batch%2 or args.updates < 1 or
            not args.seeds or len(set(args.seeds)) != len(args.seeds) or args.worlds < 1):
        raise ValueError("Expected distinct seeds, even batch size and at least four cycles")
    start = monotonic()
    root = args.store
    root.mkdir(parents=True, exist_ok=False)
    plan = dict(checkpoint=str(args.checkpoint), source=str(args.source),
                seeds=args.seeds, cycles=args.cycles, batch=args.batch, updates=args.updates,
                worlds=args.worlds, offset=30000, inquiry_offset=36000, budgets=[4,8,12,16],
                arms=["joint","matched"], credit_window=3,
                primary="clean exact accuracy averaged over budgets, seeds and worlds",
                intervention="additional multi-generation critic target vs same observations",
                conditions=["clean","noisy","drift","burst"], noise_seed=330617)
    dump(root/"plan.json",plan)
    core, tok = load(args)
    device = core.tokens.weight.device
    windows = _windows(_stories(args.language)[:64],tok,32)[:32].to(device)
    correct, base = language_guard(core, tok, windows)
    system = core.verified_learner(tok.get_vocab_size())
    encoder = CircuitEncoder(system)
    save_new(root,"baseline",dict(cues=encoder.base.cues.cpu(), readout=encoder.readout.cpu()))
    dump(root/"baseline.json",dict(language=base, fidelity=encoder.fidelity))
    print("Starting joint practice",plan,flush=True)
    for seed in plan["seeds"]:
        paths = {}
        for arm in plan["arms"]:
            net = learner(encoder, args.source, seed)
            if arm == "joint":
                save_writer(root, f"initial-{seed}",net)
            opt = torch.optim.AdamW([
                dict(params=net.writer.parameters(),lr=.0007),
                dict(params=net.drive.parameters(),lr=.003),
                dict(params=net.verifier.parameters(),lr=.0003),
                dict(params=[p for n,p in net.named_parameters()
                             if not n.startswith(("drive.","writer.","verifier."))],lr=.002)
            ],weight_decay=.001)
            current = encoder.base
            first = development_checks(net,current.cues,args.batch)
            review = Review(first)
            ledger = PatchLedger()
            try:
                for cycle in range(1, args.cycles+1):
                    tag = f"{seed}-{arm}-{cycle}"
                    applied = review.pending if arm == "joint" else None
                    credit = torch.zeros_like(current.cues)
                    losses, records = [], []
                    for k in range(args.updates):
                        key = 28200000 + seed*10000 + cycle*args.updates + k
                        replay = paths[key] if arm == "matched" else None
                        grad, record, selected, loss = practice(
                            net,opt,current.cues,key,args.batch,replay=replay,
                            delayed=applied if not k else None)
                        if replay is not None and not torch.equal(selected,replay):
                            raise RuntimeError("Mismatched experiences")
                        paths[key] = selected
                        losses.append(loss)
                        records.extend(record)
                        credit.add_(grad)
                    patch = encoder.propose(net.writer,current,credit,paths=8)
                    if not patch.size or len(patch.layers) != len(core.blocks):
                        raise RuntimeError("Missing regional edits")
                    patch.save(root/f"patch-{tag}.safetensors")
                    patch.apply(core)
                    ledger.add(patch)
                    ledger.verify(core)
                    current = encoder.refresh()
                    checks = development_checks(net,current.cues,args.batch,first)
                    evidence, decision = review.update(checks,records)
                    hit, language = language_guard(core,tok,windows)
                    language.update(lost=int((correct & ~hit).sum()),gained=int((~correct & hit).sum()))
                    save_writer(root, f"net-{tag}",net)
                    report = dict(evidence=asdict(evidence),review=asdict(decision),losses=losses,
                                  credit_used=None if applied is None else applied[1],
                                  efficiency=checks.efficiency,transfer=checks.transfer,
                                  revisions=checks.revisions,language=language,
                                  edits=ledger.report(),elapsed=monotonic()-start)
                    dump(root/f"cycle-{tag}.json",report)
                    print(tag,decision.status,"score",round(decision.score,5),"changes",
                          report["edits"]["net_weights"],"elapsed",round(report["elapsed"],1),flush=True)
                    if decision.status == "isolate":
                        raise RuntimeError("Sustained damage on practice retention, branch isolated")
            finally:
                ledger.restore(core)
            if not torch.equal(encoder.refresh().cues,encoder.base.cues):
                raise RuntimeError("Changed core after restoration")
            dump(root/f"restored-{seed}-{arm}.json",dict(exact=True,**ledger.report()))
        save_new(root,f"choices-{seed}",{str(k):v.cpu() for k,v in paths.items()})
    dump(root/"complete.json",dict(seconds=monotonic()-start,
                                   peak_gib=torch.cuda.max_memory_allocated()/2**30))
    if args.exam:
        from .world_generations_exam import lock
        lock(root,144,encoder=encoder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("checkpoint","source","store"):
        p.add_argument("--"+option, type=Path, required=True)
    p.add_argument("--cycles",type=int,default=6)
    p.add_argument("--exam",action="store_true",help="Lock the independent exam after training")
    p.add_argument("--updates",type=int,default=2)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--worlds",type=int,default=4,help="per family, three families")
    p.add_argument("--seeds",type=int,nargs="+",default=[7,19,41])
    p.add_argument("--language",type=Path,default=Path(".serna/language-data/validation.txt"))
    torch.set_num_threads(3)
    train(p.parse_args())
