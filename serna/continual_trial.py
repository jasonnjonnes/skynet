"""Train inquiry and the neural writer together on the regional checkpoint."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic

import torch

from .continual_exam import Exam
from .continual_sleep import generation, prepare
from .language import _stories, _windows
from .learning_curve import save_new
from .retention_probe import dump
from .verified_regional import checkpoint_tokenizer
from .verifier_checkpoint import load_learner, load_verifier, save_verifier
from .wide_ledger import PatchLedger
from .wide_plasticity import WidePatch
from .wide_world_train import language_guard, save_writer
from .world_development import Review, development_checks
from .world_value_exam import load_policy
from .world_value_train import open_core, restore


def configuration(args):
    if (args.cycles < 4 or args.batch < 2 or args.batch%2 or args.updates < 1
            or args.worlds < 1):
        raise ValueError("Need four or more cycles, paired practice, and positive budgets")
    policies = args.policies
    verifier = getattr(args, "verifier", None)
    if verifier is not None and not Path(verifier).is_file():
        raise FileNotFoundError(verifier)
    values = json.loads((policies/"plan.json").read_text())
    source = Path(values["source"])
    origin = json.loads((source/"plan.json").read_text())
    if (not (policies/"trained.json").is_file() or not (source/"complete.json").is_file()
            or origin["cycles"] != values["original_cycles"] or origin["seeds"] != values["seeds"]):
        raise ValueError("Need corresponding completed regional and value runs")
    for prior, name in ((values,"offset"),(origin,"offset"),(origin,"inquiry_offset")):
        if prior[name]+3*prior["worlds"] > 54000:
            raise ValueError("Use fresh examination worlds")
    return dict(source=str(source),policies=str(policies),seeds=origin["seeds"],
                worlds=args.worlds,offset=54000,arms=["loop","matched"],cycles=args.cycles,
                conditions=["clean","noisy","drift"],budgets=[4,5,6,7,8],
                updates=args.updates,batch=args.batch,development_key=943001,
                primary="final loop minus matched clean exact accuracy over budgets 4 to 8",
                treatment="deploy the new value head between generations vs train it offline",
                language=args.language,verifier=str(verifier) if verifier is not None else None,
                library=dict(minimum_support=4,transfer_checks=8,retention_checks=8))


def text_trial(encoder, tok, net, root, seed):
    from .continual_language import benchmark
    from .skill_checkpoint import world_space
    options = {}
    if net.verifier.token_steps.item()>0:
        source = json.loads((root/"plan.json").read_text()).get("verifier")
        report = Path(source).parent/"speech.json" if source else None
        options = dict(skill_store=root/f"speech-skills-{seed}.safetensors",
                       space=world_space(net,encoder.refresh().cues),
                       calibration_manifest=report if report and report.is_file() else None)
    result = benchmark(encoder.system,tok,net.writer,verifier=net.verifier,**options)
    dump(root/f"text-{seed}.json",result)
    print("Language",seed,{k:round(m["nll"],5)
          for k,m in result["heldout"]["arms"].items()},flush=True)


def run(args):
    start = monotonic()
    plan = configuration(args)
    root,source = args.store,Path(plan["source"])
    origin = json.loads((source/"plan.json").read_text())
    root.mkdir(parents=True,exist_ok=False)
    dump(root/"plan.json",plan)
    encoder = open_core(source,origin)
    core = encoder.system.model
    device = core.tokens.weight.device
    tok = checkpoint_tokenizer(Path(origin["checkpoint"]))
    windows = _windows(_stories(Path(".serna/language-data/validation.txt"))[:64],tok,32)[:32].to(device)
    exam = Exam(plan,device)
    print("Loaded",plan,flush=True)
    for seed in plan["seeds"]:
        slow = None
        baseline = None
        paths = []
        for arm in plan["arms"]:
            prior,ledger = PatchLedger(), PatchLedger()
            try:
                net,source_cues = restore(encoder,source,origin,seed,prior)
                if plan["verifier"] is not None:
                    load_verifier(net.verifier,plan["verifier"],require_trained=True)
                current = encoder.refresh()
                if not torch.equal(current.cues,source_cues):
                    raise RuntimeError("Wrong starting sensory representation")
                policy = load_policy(args.policies,seed,"ranked",device)
                inquiry,opt = prepare(net,policy,deploy=arm=="loop")
                net.bind_library(current.cues)
                initial,guard = language_guard(core,tok,windows)
                first = development_checks(net,current.cues,args.batch,key=plan["development_key"])
                review = Review(first)
                if arm=="loop":
                    baseline = (initial, first.retained)
                    dump(root/f"initial-{seed}.json",dict(language=guard,
                         efficiency=first.efficiency,transfer=first.transfer))
                    slow = exam.lock(net,current.cues,root,seed,"initial",0)
                elif not (torch.equal(initial,baseline[0]) and torch.equal(first.retained,baseline[1])):
                    raise RuntimeError("Unmatched initial checks")
                for cycle in range(1,args.cycles+1):
                    tag = f"{seed}-{arm}-{cycle}"
                    patch,records,choices,stats = generation(net,opt,inquiry,review,current,
                        seed=seed,cycle=cycle,updates=args.updates,batch=args.batch)
                    if arm=="loop":
                        paths.append(choices.cpu())
                    else:
                        stats["same_choice_rate"] = float((paths[cycle-1]==choices.cpu()).float().mean())
                    save_new(root,f"choices-{tag}",dict(selected=choices.cpu()))
                    patch.save(root/f"edit-{tag}.safetensors")
                    patch.apply(core)
                    ledger.add(patch)
                    ledger.verify(core)
                    current = encoder.refresh()
                    checks = development_checks(net,current.cues,args.batch,first,
                                                key=plan["development_key"])
                    evidence,verdict = review.update(checks,records)
                    correct,language = language_guard(core,tok,windows)
                    language.update(lost=int((initial & ~correct).sum()),
                                    gained=int((~initial & correct).sum()))
                    save_writer(root,f"learner-{tag}",net)
                    stats["library"]["space"] = net.save_library(
                        current.cues,root/f"skills-{tag}.safetensors")
                    if cycle == args.cycles:
                        from .sleep_checkpoint import save_sleep
                        save_sleep(root/f"sleep-{tag}.safetensors",review,inquiry,opt,
                                   space=stats["library"]["space"],cycle=cycle)
                        save_verifier(net.verifier,root/f"verifier-{tag}.safetensors")
                    save_writer(root,f"challenger-{tag}",inquiry.shadow)
                    stats.update(language=language,evidence=asdict(evidence),review=asdict(verdict),
                                 edits=ledger.report(),revisions=checks.revisions)
                    dump(root/f"practice-{tag}.json",stats)
                    if verdict.status=="isolate":
                        raise RuntimeError(f"Sustained practice impairment in {tag}")
                    # Only the final external scorer gets exam outcomes.
                    exam.lock(net,current.cues,root,seed,arm,cycle,slow=slow)
                    print(tag,verdict.status,"writes",stats["edits"]["net_weights"],
                          "elapsed",round(monotonic()-start,1),flush=True)
                if arm=="loop" and args.language:
                    try:
                        text_trial(encoder,tok,net,root,seed)
                    except (RuntimeError,ValueError,OSError) as exc:
                        # A separate endpoint probe must not invalidate completed worlds.
                        print("Retry language independently",seed,repr(exc),flush=True)
                        dump(root/f"text-error-{seed}.json",dict(error=repr(exc)))
            finally:
                ledger.restore(core)
                prior.restore(core)
            if not torch.equal(encoder.refresh().cues,encoder.base.cues):
                raise RuntimeError("Original sensory encoding failed to restore")
            dump(root/f"restore-{seed}-{arm}.json",dict(exact=True))
    dump(root/"locked.json",dict(seconds=monotonic()-start,
                                  peak_gib=torch.cuda.max_memory_allocated()/2**30))


def repeat_text(root):
    """Independently reload the last loop, including all edits since joint six."""
    plan = json.loads((root/"plan.json").read_text())
    source = Path(plan["source"])
    origin = json.loads((source/"plan.json").read_text())
    encoder = open_core(source,origin)
    core = encoder.system.model
    tok = checkpoint_tokenizer(Path(origin["checkpoint"]))
    for seed in plan["seeds"]:
        if (root/f"text-{seed}.json").exists():
            continue
        prior, ledger = PatchLedger(),PatchLedger()
        try:
            net,_ = restore(encoder,source,origin,seed,prior)
            net.inquiry_value = load_policy(Path(plan["policies"]),seed,"ranked",core.tokens.weight.device)
            for i in range(1,plan["cycles"]+1):
                patch = WidePatch.load(root/f"edit-{seed}-loop-{i}.safetensors")
                patch.apply(core)
                ledger.add(patch)
            load_learner(net,root/f"learner-{seed}-loop-{plan['cycles']}.safetensors")
            text_trial(encoder,tok,net,root,seed)
        finally:
            ledger.restore(core)
            prior.restore(core)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        "Every learner checkpoint includes its verifier. Final verifier-<seed>-<arm>-<cycle>.safetensors "
        "files can initialize a future trial using --verifier."))
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--policies",type=Path)
    p.add_argument("--verifier", type=Path, metavar="FILE",
                   help="Initialize both arms from one trained neural verifier .safetensors file. "
                        "By default inherit the source learner's verifier or use the initialized "
                        "neural verifier for older checkpoints.")
    p.add_argument("--language",action="store_true")
    p.add_argument("--repeat-text",action="store_true",
                   help="Retry missing text trials with each archived loop's restored verifier.")
    p.add_argument("--cycles",type=int,default=6)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--updates",type=int,default=2)
    p.add_argument("--worlds",type=int,default=6,help="worlds per family")
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.repeat_text:
        if args.verifier is not None:
            p.error("--repeat-text restores the saved learner's verifier. Use --verifier for a new trial.")
        repeat_text(args.store)
    elif args.policies is not None:
        run(args)
    else:
        p.error("Need --policies for a new trial")
