"""Answer an arithmetic exam before the teacher can release any grades."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .arithmetic_teacher import lesson_split, grade
from .custom import REGIONS
from .custom_io import load_checkpoint
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious import Synapses
from .subconscious_regional import make_reader
from .verified_regional import checkpoint_tokenizer


def broadcast(memory, batch):
    if memory is None:
        return None
    if len(memory.fast) != len(REGIONS):
        raise ValueError("Only one shared learner per classroom")
    return Synapses(*(v.repeat(batch, 1, 1) for v in memory.tensors()))


def prompt(q):
    return q.prompt + " Answer: "


def digit_scores(logits, digits):
    # No teacher forcing on tests. Evaluate every possible tens prefix.
    scores = F.log_softmax(logits[:, digits].float(), -1).reshape(-1, 11, 10)
    return (scores[:, :1].transpose(1, 2) + scores[:, 1:]).flatten(1)


@torch.no_grad()
def answers(system, tok, questions, memory=None):
    prompts = [prompt(q)+p for q in questions for p in [""]+list("0123456789")]
    logits = []
    for i in range(0, len(prompts), 55):
        texts = prompts[i:i+55]
        read = make_reader(system, tok, texts)
        logits.append(read(broadcast(memory, len(texts))).logits.cpu())
    digits = [tok.token_to_id(str(i)) for i in range(10)]
    return digit_scores(torch.cat(logits), digits)


def check(questions, scores):
    guesses = scores.argmax(-1).tolist()
    marks = [grade(q, chosen) for q, chosen in zip(questions, guesses, strict=True)]
    y = torch.tensor([m.answer for m in marks])
    return dict(n=len(marks), correct=sum(m.correct for m in marks),
                nll=float(F.nll_loss(scores, y)), guesses=guesses,
                confidence=scores.exp().amax(1).tolist(),
                answer_probability=scores.exp()[torch.arange(len(marks)), y].tolist())


@torch.no_grad()
def traces(system, tok, questions, sealed):
    """Collect co-activation and error patterns after an entire practice test."""
    examples, targets = [], []
    for q, attempt in zip(questions, sealed.argmax(-1).tolist(), strict=True):
        digits = f"{grade(q, attempt).answer:02d}"
        examples += [prompt(q), prompt(q)+digits[0]]
        targets += [tok.token_to_id(d) for d in digits]
    capture = []
    layer = system.model.blocks[system.layer]
    hook = layer.output.register_forward_pre_hook(lambda mod, args: capture.append(args[0].detach().clone()))
    try:
        r = make_reader(system, tok, examples)(None)
    finally:
        hook.remove()
    lengths = [len(t.ids) for t in tok.encode_batch(examples, add_special_tokens=False)]
    mixed = capture[0][torch.arange(len(examples)), lengths]  # account for BOS
    table = system.model.tokens.weight[:r.logits.size(-1)].float()
    errors = table[targets] - r.logits.softmax(-1) @ table
    return mixed.float().cpu(), errors.float().cpu()


def load(args):
    torch.cuda.set_per_process_memory_fraction(.8)
    tok = checkpoint_tokenizer(args.checkpoint)
    print("Loading standalone checkpoint", flush=True)
    model, metadata = load_checkpoint(args.checkpoint, torch.device("cuda"))
    if metadata["active_tokens"] != tok.get_vocab_size():
        raise ValueError("Wrong vocabulary")
    model.eval().requires_grad_(False)
    model.enable_batched()
    torch.cuda.empty_cache()
    return model, tok


def run(args):
    model, tok = load(args)
    system = model.verified_learner(tok.get_vocab_size())
    data = lesson_split()
    questions = (*data.train, *data.validation, *data.test, *data.canaries)
    print("Locking predictions for", len(questions), "questions", flush=True)
    base = answers(system, tok, questions)
    if (args.store/"answers.safetensors").exists():
        from safetensors.torch import load_file
        if not torch.equal(load_file(args.store/"answers.safetensors")["original"], base):
            raise RuntimeError("Source predictions changed")
    else:
        save_new(args.store, "answers", {"original": base})
    activity, errors = traces(system, tok, data.train, base[:len(data.train)])
    print("Practice traces", tuple(activity.shape), flush=True)
    from .teacher_trials import train
    train(args, model, tok, data, base, activity, errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=["individual", "random", "functional", "answer", "dense"])
    torch.set_num_threads(3)
    run(p.parse_args())
