"""Matched teacher correction experiments on a single frozen regional network."""
from dataclasses import asdict
import hashlib
from pathlib import Path
from time import monotonic

import torch

from .arithmetic_teacher import grade, verify
from .functional_groups import fit_groups, save_groups
from .learning_curve import save_new
from .plastic_hierarchy import PlasticSession, SITES
from .retention_probe import dump
from .skill_library import SkillLibrary
from .subconscious import Synapses
from .subconscious_regional import make_reader, _score
from .teacher_exam import answers, check, prompt


class DigitLesson:
    """Two presentations of the correct number. Only practice items enter here."""
    def __init__(self, system, tok, q, mark, correction, worked):
        if not verify(q, mark.attempt.answer, correction) or correction.answer != mark.target:
            raise ValueError("Mismatched key or teacher correction")
        second = prompt(q)
        if worked:
            # Include earlier subtotals. The final sum is provided only as feedback.
            work = " ".join(f"{item.a}+{item.b}={v}." for item,v in correction.steps[:-1])
            last = correction.steps[-1][0]
            second = f"{q.prompt} {work} {last.a}+{last.b}= "
        tens, units = f"{mark.target:02d}"
        texts = [s for prefix in (prompt(q), second) for s in (prefix, prefix+tens)]
        token = torch.tensor([tok.token_to_id(t) for t in (tens,units)*2],
                             device=system.model.tokens.weight.device)
        self.token = token
        self.rows = [(make_reader(system, tok, [s]), t.view(1)) for s,t in zip(texts,token)]
        self.combined = make_reader(system, tok, texts * 4)

    def __iter__(self):
        return iter(self.rows)

    def compare_states(self, states):
        # Four memory versions x four examples. No recurrent state shared.
        memory = Synapses(*(torch.cat([x.repeat(4,1,1) for x in field])
                            for field in zip(*(s.tensors() for s in states))))
        scores = _score(self.combined(memory).logits, self.token.repeat(4))
        return tuple(scores.reshape(4, 1, 4))


def report_split(data, scores):
    result = {}
    start = 0
    for name in ("train", "validation", "test", "canaries"):
        questions = getattr(data, name)
        result[name] = check(questions, scores[start:start+len(questions)])
        start += len(questions)
    return result


def scope(system, checkpoint):
    h = hashlib.sha256((checkpoint/"config.json").read_bytes())
    h.update(str(system.layer).encode())
    for value in system.bridge.buffers():
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def evidence_panel(system, tok, data, session, base):
    # Final test questions are excluded from promotion.
    practice = [(i, q, "recall") for i,q in enumerate(data.train) if q.key in session.learned]
    validation = [(len(data.train)+i, q, "transfer" if i < 3 else "replication")
                  for i,q in enumerate(data.validation)]
    retained = [(len(base)-len(data.canaries)+i, q, "retention") for i,q in enumerate(data.canaries)]
    cases = practice + validation + retained
    def examine(memory):
        scores = answers(system, tok, [q for _,q,_ in cases], memory)
        rows = {}
        for (_,q,group), prediction in zip(cases, scores, strict=True):
            guess = int(prediction.argmax())
            rows[q.key] = (group, grade(q,guess).correct, float(prediction.exp().max()))
        return rows
    return examine


def report_verdict(v):
    return dict(approved=v.approved, reasons=v.reasons, version=v.version,
                checked=len(v.checks), initially_correct=sum(o.before for o in v.checks),
                finally_correct=sum(o.after for o in v.checks))


@torch.no_grad()
def train(args, model, tok, data, base, activity, errors):
    started = monotonic()
    questions = (*data.train, *data.validation, *data.test, *data.canaries)
    problems = {q.key:q for q in data.train}
    def checker(attempt, correction):
        if verify(problems[attempt.key], attempt.answer, correction):
            return correction.answer, "arithmetic"
        return None
    if not (args.store/"baseline.json").exists():
        dump(args.store/"baseline.json", report_split(data, base))
    for arm in args.arms:
        out = args.store/arm
        if (out/"result.json").exists():
            raise FileExistsError(out)
        out.mkdir(exist_ok=True)
        system = model.verified_learner(tok.get_vocab_size())
        report = {"arm":arm}
        if arm != "dense":
            mode = {"individual":"single", "answer":"functional"}.get(arm,arm)
            report["groups"] = fit_groups(system, activity, errors, mode=mode)
            save_groups(system, out/"groups.safetensors")
        space = scope(system, args.checkpoint)
        session = PlasticSession(system, checker, space, "multiply")
        trials = [session.predict(q.key, row) for q,row in zip(data.train, base[:len(data.train)])]
        log = []
        for i,(q, attempt) in enumerate(zip(data.train, trials, strict=True)):
            correction = grade(q, attempt.answer)
            def prepare(mark, checked):
                return DigitLesson(system, tok, q, mark, checked, arm!="answer")
            mark, vote = session.correct(attempt.ticket, correction, prepare)
            log.append(dict(**asdict(mark), accepted=bool(vote.accept.item()),
                            deferred=bool(vote.defer.item()), verifier=vote.probabilities[0].tolist()))
            if (i+1)%8==0:
                print(arm, i+1, "lessons,", len(session.learned), "accepted,",
                      round(monotonic()-started,1), "seconds", flush=True)
        report["attempts"] = log
        active = answers(system,tok,questions,session.active)
        slow = answers(system,tok,questions,session.active.reset_to_slow())
        save_new(out, "predictions", {"active":active, "slow":slow})
        report.update(active=report_split(data,active), slow=report_split(data,slow))
        # Use a feature cue, not the answer, for retrieving a stored skill.
        cue = activity.mean(0)
        examine = evidence_panel(system, tok, data, session, base)
        for kind in ("memory", "skill"):
            report[kind] = report_verdict(session.promote(kind, "001", cue, examine))
        if arm == "functional":
            report["direct"] = core_checks(system, session, examine, model)
        session.library.save(out/"weights.safetensors")
        restored = PlasticSession(system, checker, space, "multiply",
                                  SkillLibrary.load(out/"weights.safetensors", space))
        report["recalled"] = restored.recall(cue)
        report["restart"] = report_split(data, answers(system,tok,questions,restored.active))
        dump(out/"result.json", report)
        print(arm, "finished", len(session.learned), round(monotonic()-started,1), flush=True)


def core_checks(system, session, examine, model):
    from .wide_plasticity import eligible_count
    result = dict(eligible_glu=eligible_count(model, SITES["core"]))
    for mode in ("individual", "group", "wide"):
        verdict, patch = session.integrate(examine, regions=SITES["core"], mode=mode, commit=False)
        item = dict(**report_verdict(verdict), weights=patch.size, committed=False)
        if mode == "wide":
            item.update(layers=list(patch.layers), neurons=patch.neurons)
        result[mode] = item
        print("Core preview", mode, item, flush=True)
    return result
