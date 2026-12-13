"""One-pass speech adaptation on matched, temporary regional matrices.

All next-token forecasts in a chunk are causal and made before either method
updates its matrices. A verifier can adjust each write after seeing its outcome.
No recurrent state or verifier information survives into grading. Final scores
use disjoint validation documents and, separately, unseen continuations from
the support documents. No validation loss enters either adaptation procedure.
"""
from copy import copy, deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from math import exp, isfinite
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from .custom import Event, REGIONS
from .language import _logits, _precision, _stories
from .subconscious_bridge import capture_mixed
from .subconscious_regional import Reading, speech_groups
from .verification import evidence


SOURCES = ("language-data", "foundation-data-001")


def _fingerprint(x):
    return sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def _calibration_exclusions(manifest, data, tok, length):
    """Exclude both sides of token calibration, including duplicate prompt windows.

    'reserved' contains pilot documents deliberately omitted during calibration.
    Old manifests retain document digests only, so recover observed windows from
    the local sources when available. Always exclude the original document IDs.
    """
    if manifest is None:
        return set(), set()
    if isinstance(manifest, (str, Path)):
        manifest = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if isinstance(manifest, dict):
        manifest = manifest.get("documents", manifest)
    if not isinstance(manifest, dict) or any(
            not isinstance(manifest.get(group), (list, tuple)) or not manifest[group]
            for group in ("train", "test")):
        raise ValueError("Expected training and test document hashes from speech calibration")
    ids = set()
    for group in ("train", "test"):
        for fingerprint in manifest[group]:
            if (not isinstance(fingerprint, str) or len(fingerprint) != 64
                    or any(c not in "0123456789abcdef" for c in fingerprint)):
                raise ValueError("Invalid calibration document digest")
            ids.add(fingerprint)
    spans = set()
    for source in SOURCES:
        for split in ("train", "validation"):
            for text in _stories(Path(data)/source/(split+".txt")):
                if sha256(text.casefold().encode()).hexdigest() in ids:
                    tokens = tok.encode(text, add_special_tokens=False).ids
                    if len(tokens) >= length:
                        spans.add(tuple(tokens[:length]))
    return ids, spans


def _panel(data, tok, split, count, length, excluded=(), used=(), *, distinct_prompts=False):
    """Select balanced, unique full-length examples without looking at scores."""
    train = split == "train"
    ids = set(excluded)
    spans = set(used)
    prompts = {span[:-1] for span in spans}
    bos = tok.token_to_id("<bos>")
    rows, suffix, documents, sources = [], [], [], []
    streams = [iter(_stories(Path(data)/src/(split+".txt"))[0 if train else 64:])
               for src in SOURCES]
    for i in range(count):
        index = i % len(streams)
        for text in streams[index]:
            digest = sha256(text.casefold().encode()).hexdigest()
            if digest in ids:
                continue
            tokens = tok.encode(text, add_special_tokens=False).ids
            if len(tokens) < (3 if train else 1)*length:
                continue
            first = tuple(tokens[:length])
            later = tuple(tokens[2*length:3*length])
            if first in spans or (train and (later == first or later in spans)):
                continue
            if distinct_prompts and (first[:-1] in prompts or
                    (train and (later[:-1] in prompts or first[:-1] == later[:-1]))):
                continue
            rows.append((bos, *first))
            spans.add(first)
            prompts.add(first[:-1])
            if train:
                suffix.append((bos, *later))
                spans.add(later)
                prompts.add(later[:-1])
            documents.append(digest)
            sources.append(SOURCES[index])
            ids.add(digest)
            break
        else:
            raise ValueError(f"Too few distinct full {split} windows from {SOURCES[index]}")
    return (torch.tensor(rows, dtype=torch.long), torch.tensor(suffix, dtype=torch.long),
            documents, sources, spans)


def _replay(system, inputs, memory, *, last_only=False, with_hidden=False):
    """Re-evaluate a batch of final-block edits from the same causal inputs."""
    model = system.model
    if system.layer != len(model.blocks)-1:
        raise ValueError("Speech verification requires the last regional block")
    batch = len(memory.fast)//len(REGIONS)
    state = model.initial_state(batch)
    options = {}
    if getattr(system.optimizer, "group_control", None) is not None and model.group_paths:
        options["pathways"] = state.pathways
    with _precision(inputs.device):
        edit = system.edits(memory)[system.layer]
        hidden, *_ = model.blocks[-1](inputs.expand(batch, -1, -1), state.recurrence[-1],
                                      state.plasticity, edit, None, True, None, **options)
        hidden, _ = model.reasoner(model.final_norm(hidden))
        if last_only:
            hidden = hidden[:, -1:]
        logits = model.speech_logits(hidden, system.vocabulary).float()
        return (logits, hidden.float()) if with_hidden else logits


def _token_evidence(system, prefix, prior, candidate, token):
    # Only the observed token is scored. Include the prior, the unscaled proposal
    # and the two slow-only variants in one last-block replay.
    matrices = torch.cat([prior.fast, candidate.fast, prior.slow, candidate.slow])
    scores = _replay(system, prefix, replace(prior, fast=matrices), last_only=True)
    logs = scores[:, 0].log_softmax(-1).gather(1, token.expand(4, 1))
    return evidence(prior, candidate, *logs.split(1), variable=True)


def _signals(logits, slow_logits, counts):
    """Confidence in the already chosen token under fast and consolidated reads."""
    predicted = logits.argmax(-1, keepdim=True)
    fast = logits.softmax(-1).gather(-1, predicted)
    slow = slow_logits.softmax(-1).gather(-1, predicted)
    f, s = torch.logit(fast, eps=1e-6), torch.logit(slow, eps=1e-6)
    agree = predicted.eq(slow_logits.argmax(-1, keepdim=True))
    frequency = counts.gather(-1, predicted)
    x = torch.stack((f.tanh(), s.tanh(), f.abs().log1p(), s.abs().log1p(),
                     (f-s).abs().log1p(), agree.float(), 1-2/(1+frequency),
                     f.eq(0).float(), fast), -1)
    return x[:, None], predicted


def _summary(history):
    scores = torch.cat(history)
    if not scores.isfinite().all():
        raise FloatingPointError("Nonfinite language verifier output")
    confidence, raw, hit, rate, familiar, uncertain, potential = scores.unbind(1)
    if ((confidence < 0) | (confidence > 1) | (rate <= 0)).any():
        raise ValueError("Invalid verifier confidence or write multiplier")
    return dict(tokens=len(scores), confidence=float(confidence.mean()), accuracy=float(hit.mean()),
                raw_confidence=float(raw.mean()), raw_brier=float((raw-hit).square().mean()),
                brier=float((confidence-hit).square().mean()), mean_rate=float(rate.mean()),
                min_rate=float(rate.min()), max_rate=float(rate.max()),
                familiarity=float(familiar.mean()), uncertainty=float(uncertain.mean()),
                learning_potential=float(potential.mean()))


def _speech_start(system, batch=1):
    """Start with the learned speech sensitivities and no episode content."""
    memory = system.empty(batch)
    if hasattr(system.optimizer, "prime"):
        memory = system.optimizer.prime(memory, "speech")
    return memory


def _write(system, rows, verifier=None, *, training_pairs=None, forecast_tags=None):
    """Read observations without committing policy history to the writer."""
    memory, metrics = _study_stream(system, rows, verifier, training_pairs=training_pairs,
                                    forecast_tags=forecast_tags)
    return memory.fast, memory.slow, metrics


@torch.no_grad()
def _study_stream(system, rows, verifier=None, *, training_pairs=None, forecast_tags=None,
                  initial=None, causal_inputs=None, commit_at=None):
    """Ingest one observation per token. Callers own the returned local state."""
    from .subconscious_regional import modulate_speech, speech_eligibility
    model = system.model
    memory = _speech_start(system) if initial is None else initial
    event = torch.full((1,), Event.SPEECH, device=rows.device)
    if verifier is not None:
        h = verifier.initial(1)
        counts = torch.zeros((1, system.vocabulary), device=rows.device)
        history = []
    for row in rows:
        captured = []
        handle = None
        if verifier is not None:
            handle = model.blocks[-1].register_forward_pre_hook(
                lambda _, args: captured.append(args[0].detach()))
        try:
            with _precision(rows.device):
                step, mixed = capture_mixed(
                    model, row[None, :-1], event, model.initial_state(1), layer=system.layer,
                    core_edits=system.edits(memory), handoff="direct", update_memory=False)
                logits = model.speech_logits(step.hidden, system.vocabulary).float()
                cues = system.bridge.features(mixed).float()
        finally:
            if handle is not None:
                handle.remove()
        if verifier is not None:
            if causal_inputs is not None:
                causal_inputs.append(captured[0])
            slow = _replay(system, captured[0], replace(memory, fast=memory.slow))
        groups = speech_groups(system, step)
        for i, token in enumerate(row[1:]):
            reading = Reading(cues[:, i], step.hidden[:, i].float(), logits[:, i],
                              groups=None if groups is None else groups[:, i])
            if verifier is not None:
                signals, predicted = _signals(reading.logits, slow[:, i], counts)
                regions = reading.hidden.reshape(1, len(REGIONS), 4, -1).mean(-1).flatten(1)
                forecast = verifier.predict(h, signals, regions, speech=True)
                tag = speech_eligibility(system, reading)
                if forecast_tags is not None:
                    forecast_tags.append(tag)
            # Reveal the observed token only after fixing the forecast.
            commit = (i+1)%4 == 0 or i+2 == len(row) or i+1 == commit_at
            proposal, decision = system.learn(memory, reading, token[None], consolidate=commit)
            if verifier is None:
                memory = proposal
                continue
            correct = predicted.eq(token).float()[:, None]
            if training_pairs is not None:
                training_pairs.append((forecast.token_features.flatten(0,2).detach(), correct.flatten()))
            facts = _token_evidence(system, captured[0][:, :i+1], memory, proposal, token)
            result = verifier.assess(h, forecast, correct, regions, facts,
                                     writer_gain=decision.expected_gain.mean().reshape(1))
            h = result.hidden
            rate = result.rates
            memory = modulate_speech(system.optimizer, memory, proposal, rate, result.error,
                                     decision=decision, commit=commit, trace=tag)
            counts.scatter_add_(1, token.reshape(1, 1), torch.ones_like(predicted, dtype=counts.dtype))
            history.append(torch.cat([forecast.confidence, signals[..., -1], correct,
                                      rate, forecast.prospects], -1)[:, 0])
    return memory, _summary(history) if verifier is not None else None


@torch.enable_grad()
def _backprop(system, rows, lr):
    """Assign AdamW precisely the coordinates available to the neural writer."""
    memory = system.empty(1)
    parameter = memory.fast.detach().clone().requires_grad_(True)
    opt = torch.optim.AdamW([parameter], lr=lr, weight_decay=.01, foreach=False)
    for row in rows:
        opt.zero_grad(set_to_none=True)
        with _precision(rows.device):
            edits = system.edits(replace(memory, fast=parameter))
            logits = _logits(system.model, row[None, :-1], system.vocabulary, core_edits=edits)
        loss = F.cross_entropy(logits[0], row[1:])
        parameter.grad, = torch.autograd.grad(loss, parameter)
        torch.nn.utils.clip_grad_norm_([parameter], 1., error_if_nonfinite=True)
        opt.step()
    return parameter.detach()


def _timed(device, fn, *args):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    sync()
    start = perf_counter()
    value = fn(*args)
    sync()
    return value, perf_counter()-start


@torch.no_grad()
def _grade(system, rows, sources, weights, batch):
    """Fresh recurrent state and a read-only copy of one adapter per row."""
    def scores(matrix):
        nll, correct = [], []
        for group in rows.split(batch):
            memory = replace(system.empty(len(group)), fast=matrix.repeat(len(group), 1, 1))
            with _precision(rows.device):
                logits = _logits(system.model, group[:, :-1], system.vocabulary,
                                 core_edits=system.edits(memory))
            targets = group[:, 1:]
            losses = F.cross_entropy(logits.flatten(0,1), targets.flatten(), reduction="none")
            nll.append(losses.view_as(targets).double().mean(1))
            correct.append((logits.argmax(-1) == targets).sum(1))
        return torch.cat(nll).cpu(), torch.cat(correct).cpu()

    def summary(nll, correct):
        mean = float(nll.mean())
        n = len(correct)*(rows.size(1)-1)
        if not isfinite(mean):
            raise FloatingPointError("Invalid language predictions")
        return dict(nll=mean, perplexity=exp(mean), accuracy=int(correct.sum())/n,
                    correct=int(correct.sum()), tokens=n)

    results = {name:scores(matrix) for name,matrix in weights.items()}
    arms = {name:summary(*values) for name,values in results.items()}
    groups = {src:torch.tensor([i for i,s in enumerate(sources) if s == src])
              for src in sorted(set(sources))}
    for name, (loss, correct) in results.items():
        arms[name]["by_source"] = {src:summary(loss[idx], correct[idx])
                                    for src,idx in groups.items()}
    # Equal length per document. Resample the same documents for both arms,
    # preserving the source mix and leaving global training RNG untouched.
    gen = torch.Generator(device="cpu").manual_seed(710359)
    sampled = torch.cat([idx[torch.randint(len(idx), (2000,len(idx)), generator=gen)]
                         for idx in groups.values()], 1)
    comparisons = {}
    for a,b in (("writer","base"), ("slow","base"), ("adamw","base"), ("writer","adamw")):
        gain = results[b][0] - results[a][0]
        interval = torch.quantile(gain[sampled].mean(1), gain.new_tensor([.025,.975]))
        comparisons[a+"_minus_"+b] = dict(
            nll_gain=float(gain.mean()), nll_gain_interval=interval.tolist(),
            accuracy_delta=arms[a]["accuracy"]-arms[b]["accuracy"],
            improved_documents=int((gain>0).sum()))
    return dict(documents=len(rows), tokens=rows[:, 1:].numel(), sha256=_fingerprint(rows),
                arms=arms, comparisons=comparisons)


@torch.no_grad()
def benchmark(system, tok, writer, *, verifier=None, steps=16, length=32, documents=32,
              data=Path(".serna"), lr=.01, batch=8, skill_store=None, skill_source=None,
              space=None, checks=8, calibration_manifest=None):
    """Compare one fixed endpoint on a frozen loaded regional checkpoint.

    The writer argument is the trained joint writer. The caller's model,
    bridge, writer, optimizer and gradients are never trained or replaced.
    Use ordinary mode or no_grad, since the AdamW arm needs autograd.
    With a skill_store, supply a frozen checkpoint identity as space. Existing
    libraries can be reused. Each update saves a separate immutable revision.
    Supply the prior speech.json report to withhold the verifier's calibration
    documents from adaptation, promotion and scoring.
    """
    if (any(type(v) is not int or v <= 0 for v in (steps, length, documents, batch))
            or not 0 < lr <= 1 or system.vocabulary != tok.get_vocab_size()
            or torch.is_inference_mode_enabled() or system.model.training
            or any(p.requires_grad for p in system.model.parameters())):
        raise ValueError("Need positive budgets, matched tokenizer and a frozen eval model outside inference_mode")
    device = system.model.tokens.weight.device
    local = copy(system)
    local.optimizer = deepcopy(writer).to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    if verifier is not None:
        verifier = deepcopy(verifier).to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    skills = skill_store is not None
    if (skills and (verifier is None or type(checks) is not int or checks < 3 or length < 2)
            or not skills and skill_source is not None):
        raise ValueError("Speech storage needs a verifier, observations and independent checks")
    if skills:
        from .speech_skills import SpeechSkills
        path = Path(skill_store)
        revision = 0
        while path.exists():
            if skill_source is not None and not revision:
                raise FileExistsError("Use a fresh destination with an explicit skill source")
            skill_source = path
            revision += 1
            path = Path(str(skill_store) + f".{revision}")
        bank = SpeechSkills(local, space, source=skill_source, verifier=verifier)
    reserved, reserved_spans = _calibration_exclusions(calibration_manifest, data, tok, length)
    distinct = skills or bool(reserved)
    train, suffix, support_ids, sources, spans = _panel(
        data, tok, "train", steps, length, reserved, reserved_spans, distinct_prompts=distinct)
    train = train.to(device)
    (fast, slow, metrics), writer_time = _timed(device, _write, local, train, verifier)
    grad, grad_time = _timed(device, _backprop, local, train, lr)
    weights = dict(base=torch.zeros_like(fast), writer=fast, slow=slow, adamw=grad)
    if not all(m.isfinite().all() and m.shape == fast.shape for m in weights.values()):
        raise FloatingPointError("Invalid adaptation state")
    extra, excluded = {}, list(reserved) + support_ids
    if reserved:
        extra["calibration_excluded"] = dict(documents=len(reserved), windows=len(reserved_spans))
    if skills:
        # These labels are for promotion only. The writer and verifier never
        # receive them. Withhold both their documents and prompts from exams.
        panel, _, ids, _, spans = _panel(data, tok, "train", checks*2, length,
                                         excluded, spans, distinct_prompts=True)
        excluded.extend(ids)
        transfer, retention = panel.to(device).split(checks)
        reports = bank.promote(slow, train, transfer, retention, batch=batch)
        bank.save(path)
        bank = SpeechSkills(local, space, source=path, verifier=verifier)
        extra["skills"] = dict(storage=str(path), promotion=reports,
                               entries={k:len(bank.library.entries(k)) for k in ("memory","skill")},
                               transfer_documents=ids[:checks], retention_documents=ids[checks:])
    # Neither branch sees validation data until all final matrices are fixed.
    test, _, held_ids, held_sources, _ = _panel(
        data, tok, "validation", documents, length, excluded, spans, distinct_prompts=distinct)
    if skills:
        extra["skills"]["fresh"] = bank.examine(test.to(device), batch=batch)
    return dict(
        **extra,
        **({"verifier": metrics} if metrics is not None else {}),
        steps=steps, length=length, support_tokens=steps*length, support_sha256=_fingerprint(train),
        support_documents=support_ids, heldout_documents=held_ids, gap_tokens=length,
        sources=list(SOURCES), validation_skip=64, adapter_parameters=fast.numel(),
        writer_observations=steps*length, adamw_updates=steps, adamw_lr=lr,
        adaptation_seconds=dict(writer=writer_time, adamw=grad_time),
        weight_sha256={k:_fingerprint(w) for k,w in weights.items()},
        heldout=_grade(local, test.to(device), held_sources, weights, batch),
        continuation=_grade(local, suffix.to(device), sources, weights, batch))
