"""Small controlled test of regional activation during language learning.

Run with python -m serna.regional_probe. Only the training prompts and their
answers build the vocabulary. Held-out inputs end before the first answer word.
"""

import json
import re
import time

import torch
from torch.nn import functional as F

from .custom import CustomSerena, Event, LegacySerena, SerenaConfig
from .reading import paired_curriculum
from .reasoning import reasoning_loss


def words(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


def encode(data, ids):
    # Reserve zero exclusively for right padding. An unseen word still takes
    # a position, including in the length-matched replay control.
    unknown = len(ids) + 2
    sequences = [torch.tensor([1] + [ids.get(w, unknown) for w in words(q.prompt)]) for q in data]
    tokens = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    targets = torch.tensor([ids[q.answers[0].lower()] for q in data])
    return tokens, targets


def run(seed=7, steps=300, *, legacy=False):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    training, held = paired_curriculum(seed, training_pairs=1200)
    vocab = sorted({w for q in training for w in words(q.prompt + " " + q.answers[0])})
    ids = {word: i + 2 for i, word in enumerate(vocab)}
    model = CustomSerena(SerenaConfig.tiny())
    # Match the exact minibatch stream of the original regional experiment.
    # The two constructors consume different numbers of random draws.
    batch_rng = torch.Generator().set_state(torch.get_rng_state())
    if legacy:
        torch.manual_seed(seed)
        model = LegacySerena(SerenaConfig.tiny())
    unknown = len(ids) + 2
    assert unknown < model.config.vocab_size

    def forward(tokens, **options):
        event = torch.full((len(tokens),), Event.SPEECH)
        valid = tokens != 0
        if not legacy:
            options["valid"] = valid
        step = model.observe(tokens, event, model.initial_state(len(tokens)), update_memory=False, **options)
        hidden = step.hidden[torch.arange(len(tokens)), valid.sum(1) - 1]
        return model.speech_logits(hidden, unknown + 1), step

    train, target = encode(training, ids)
    test, labels = encode(held, ids)
    # Swap only between equal lengths so real tokens never receive padding activity.
    lengths = (test != 0).sum(1)
    permutation = torch.arange(len(test))
    generator = torch.Generator().manual_seed(seed + 19)
    for length in lengths.unique():
        rows = torch.where(lengths == length)[0]
        order = rows[torch.randperm(len(rows), generator=generator)]
        permutation[order] = order.roll(1)

    @torch.no_grad()
    def evaluate():
        model.eval()
        logits, step = forward(test)
        if legacy:
            correct = logits.argmax(-1) == labels
            return {"normal": {"loss": F.cross_entropy(logits, labels).item(), "correct": int(correct.sum()),
                               "both_correct": int(correct.view(-1, 2).all(1).sum())}}
        firing = step.activity
        active = firing[test != 0] > 0
        result = {"active_fraction": active.float().mean().item(),
                  "unused_groups": int((~active.any((0, 2))).sum()),
                  "groups": int(active.size(1) * active.size(3) * active.size(4))}
        for name, values in (
            ("normal", logits),
            ("swapped", forward(test, replay=firing[permutation])[0]),
            ("without_messages", forward(test, communicate=False)[0]),
            ("silent", forward(test, silenced=torch.ones(firing.shape[-2:], dtype=torch.bool))[0]),
        ):
            correct = values.argmax(-1) == labels
            result[name] = {"loss": F.cross_entropy(values, labels).item(), "correct": int(correct.sum()),
                            "both_correct": int(correct.view(-1, 2).all(1).sum())}
        return result

    before = evaluate()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    start = time.perf_counter()
    for _ in range(steps):
        batch = torch.randint(len(train), (24,), generator=batch_rng)
        optimizer.zero_grad(set_to_none=True)
        logits, step = forward(train[batch])
        loss = F.cross_entropy(logits, target[batch])
        if not legacy:
            revision_targets = torch.zeros_like(train[batch])
            revision_targets[torch.arange(len(batch)), (train[batch] != 0).sum(1) - 1] = target[batch]
            review = reasoning_loss(step.reasoning, model.speech_logits, revision_targets,
                                    vocabulary=unknown + 1, ignore_index=0)
            loss = loss + 0.02 * step.routing_loss + review
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return {"model": "legacy" if legacy else "regional", "training_seconds": time.perf_counter() - start,
            "parameters": sum(p.numel() for p in model.parameters()), "seed": seed, "steps": steps, "questions": len(test), "vocabulary": unknown + 1,
            "swapped_questions": 0 if legacy else int((permutation != torch.arange(len(test))).sum()),
            "before": before, "after": evaluate()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--legacy", action="store_true", help="train the earlier one-skill architecture")
    args = parser.parse_args()
    print(json.dumps([run(seed, args.steps, legacy=args.legacy) for seed in args.seeds], indent=2))
