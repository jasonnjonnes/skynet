"""Compare a live fast-weight edit with the same event under rollback."""

from dataclasses import replace
import math

from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from .custom import Event
from .custom_io import load_checkpoint
from .language import _apply_language_weights, _device, _overlay_report, _precision
from .reading import paired_curriculum, question_batch


def _candidates(model, tokenizer, state, prompt, answers):
    device = model.tokens.weight.device
    prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
    eos = tokenizer.token_to_id("<eos>")
    pad = tokenizer.token_to_id("<pad>")
    records = [(None, prefix, tokenizer.encode(" " + answer, add_special_tokens=False).ids + [eos])
               for answer in answers]
    inputs, labels = question_batch(records, pad, device)
    repeated = state.repeat_pairs()
    events = torch.full((2,), Event.SPEECH, device=device)
    step = model.observe(inputs, events, repeated, update_memory=False)
    logits = model.speech_logits(step.hidden, tokenizer.get_vocab_size()).float()
    mask = labels != pad
    losses = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=pad, reduction="none")
    return (losses.sum(dim=1) / mask.sum(dim=1)).tolist(), int(step.skill[0].item()), logits


def _metrics(trials, name):
    scores = [trial[name] for trial in trials]
    return {"gold_loss": sum(score[0] for score in scores) / len(scores),
            "accuracy": sum(score[0] < score[1] for score in scores) / len(scores)}


def _answer_objective(scores):
    gold, alternative = scores
    margin = gold - alternative
    return gold + 0.5 * (max(margin, 0.0) + math.log1p(math.exp(-abs(margin))))


@torch.inference_mode()
def compare_writer(model, tokenizer, questions, *, min_gain):
    if not math.isfinite(min_gain) or min_gain < 0 or not questions or len(questions) % 2:
        raise ValueError("The writer dry run needs paired questions and a nonnegative finite margin.")
    device = model.tokens.weight.device
    bos = tokenizer.token_to_id("<bos>")
    kind = torch.tensor([Event.SPEECH], device=device)
    trials = []
    with _precision(device):
        for index, item in enumerate(questions):
            alternative = questions[index ^ 1].answers[0]
            answers = (item.answers[0], alternative)
            cue = item.prompt.removesuffix("\nAnswer:")
            tokens = torch.tensor([[bos] + tokenizer.encode(cue, add_special_tokens=False).ids], device=device)
            initial = model.initial_state(1)
            fixed = model.observe(tokens, kind, initial, update_memory=False)
            changed = model.observe(tokens, kind, initial, update_memory=True)
            before_write = fixed.state.fast_weights
            after_write = changed.state.fast_weights
            rolled_back = replace(changed.state, fast_weights=before_write)
            restored = model.restore(rolled_back.snapshot())
            fixed_state = model.restore(fixed.state.snapshot())
            live_state = model.restore(changed.state.snapshot())

            gate_fixed, _, _ = _candidates(model, tokenizer, fixed_state, "\nShort answer:", answers)
            gate_live, _, gate_logits = _candidates(model, tokenizer, live_state, "\nShort answer:", answers)
            answer_index = len(tokenizer.encode("\nShort answer:", add_special_tokens=False).ids) - 1
            first = int(gate_logits[0, answer_index].argmax())
            blank = first in {tokenizer.token_to_id(name) for name in ("<pad>", "<bos>", "<eos>")}
            old_margin = gate_fixed[1] - gate_fixed[0]
            new_margin = gate_live[1] - gate_live[0]
            keep = (not blank and gate_fixed[0] - gate_live[0] > min_gain
                    and new_margin > max(0, old_margin + min_gain))

            fixed_scores, _, baseline_logits = _candidates(model, tokenizer, fixed_state, "\nAnswer:", answers)
            live_scores, read_skill, _ = _candidates(model, tokenizer, live_state, "\nAnswer:", answers)
            rollback_scores, _, rollback_logits = _candidates(model, tokenizer, restored, "\nAnswer:", answers)
            key = F.normalize(model.memory_key(fixed.memory_address).float(), dim=-1)
            proposed, _, utility = model.propose_memory(before_write, fixed.skill, key, fixed.state.subconscious,
                                                        kind, explore=True)
            proposed_scores, _, _ = _candidates(model, tokenizer, replace(fixed_state, fast_weights=proposed),
                                                  "\nAnswer:", answers)
            learned_keep = utility.item() > 0
            proposed_gain = _answer_objective(fixed_scores) - _answer_objective(proposed_scores)
            trials.append({
                "question": item.question, "passage": item.passage, "answers": answers, "family": item.family,
                "changed_weights": torch.count_nonzero(after_write - before_write).item(),
                "write_skill": int(changed.skill.item()), "read_skill": read_skill,
                "rollback_exact": torch.equal(baseline_logits, rollback_logits),
                "kept": keep, "gate_gold_loss_before": gate_fixed[0], "gate_gold_loss_after": gate_live[0],
                "off": fixed_scores, "on": live_scores, "rolled_back": rollback_scores,
                "verified": live_scores if keep else rollback_scores,
                "utility": utility.item(), "learned_keep": learned_keep,
                "proposed_gain": proposed_gain,
                "proposed": proposed_scores, "learned": proposed_scores if learned_keep else rollback_scores,
            })
    return {
        "passed": all(trial["rollback_exact"] and trial["changed_weights"] > 0 for trial in trials),
        "cases": len(trials), "successful_writes": sum(trial["changed_weights"] > 0 for trial in trials),
        "matching_skill_reads": sum(trial["write_skill"] == trial["read_skill"] for trial in trials),
        "exact_rollbacks": sum(trial["rollback_exact"] for trial in trials),
        "kept": sum(trial["kept"] for trial in trials), "min_gain": min_gain,
        "learned_kept": sum(trial["learned_keep"] for trial in trials),
        "learned_kept_helpful": sum(trial["learned_keep"] and trial["proposed_gain"] > min_gain for trial in trials),
        "learned_kept_harmful": sum(trial["learned_keep"] and trial["proposed_gain"] < -min_gain for trial in trials),
        "raw_gains": sum(trial["off"][0] - trial["on"][0] > min_gain for trial in trials),
        "raw_regressions": sum(trial["on"][0] - trial["off"][0] > min_gain for trial in trials),
        "scores": {name: _metrics(trials, name) for name in ("off", "on", "rolled_back", "verified", "proposed", "learned")},
        "trials": trials,
    }


def run_writer_probe(checkpoint, language, *, cases, min_gain, device, seed):
    if not 0 < cases <= 96:
        raise ValueError("Choose between 1 and 96 writer question pairs.")
    _overlay_report(checkpoint, language)
    device = _device(device)
    model, _ = load_checkpoint(checkpoint, device)
    if device.type == "cpu":
        model.float()
    _apply_language_weights(model, language)
    model.eval()
    tokenizer = Tokenizer.from_file(str(language / "tokenizer.json"))
    _, questions = paired_curriculum(seed, pairs=cases, training_pairs=0)
    return {"language": str(language.resolve()), "seed": seed, **compare_writer(model, tokenizer, questions, min_gain=min_gain)}
