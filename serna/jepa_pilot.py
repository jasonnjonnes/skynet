"""Run a small, offline latent-prediction experiment on custom Serena."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path
import random
import re
import time

from safetensors.torch import save_file
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from .custom import Action, Event
from .custom_io import load_checkpoint
from .language import _apply_language_weights, _batch_indices, _device, _precision, _stories, _trainable


@dataclass(frozen=True)
class Example:
    domain: str
    context: str
    target: str
    alternative: str


NAMES = ('Alice', 'Ben', 'Clara', 'David', 'Emma', 'Grace', 'Henry', 'Jack', 'Lily', 'Lucas', 'Maya', 'Noah')
OBJECTS = ('bag', 'book', 'box', 'cup', 'key', 'note', 'ring', 'stone')
SCENES = (
    ('{a} gave the {item} to {b}.', '{b} received the {item} from {a} at the door.', False),
    ('{a} gave the {item} to {b}, who gave it back.',
     '{b} accepted the {item} from {a}. Later {a} got it back from {b}.', True),
    ('{a} planned to give the {item} to {b}, but kept it.',
     '{b} asked {a} for the {item}, but {a} decided to hold on to it.', True),
)


def role_examples(rng):
    groups = list(product(combinations(NAMES, 2), OBJECTS, SCENES))
    rng.shuffle(groups)
    held_out_items = {(names, item) for names, item, _ in groups[:32]}
    train, test = [], []
    for (first, second), item, (prompt, paraphrase, keeps) in groups:
        held_out = ((first, second), item) in held_out_items
        if not held_out and len(train) >= 512:
            continue
        for a, b in ((first, second), (second, first)):
            owner, other = (a, b) if keeps else (b, a)
            context = (paraphrase if held_out else prompt).format(a=a, b=b, item=item)
            target = f'{owner} has the {item} now.'
            alternative = f'{other} has the {item} now.'
            (test if held_out else train).append(Example('roles', context, target, alternative))
    return train, test


def prose_examples(path, tokenizer, rng):
    passages = _stories(path)
    rng.shuffle(passages)
    train, test = [], []
    for index, passage in enumerate(passages):
        pool, limit = (test, 64) if index % 5 == 0 else (train, 320)
        if len(pool) >= limit:
            continue
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', passage)
        lengths = [len(row.ids) for row in tokenizer.encode_batch(sentences, add_special_tokens=False)]
        for i in range(len(sentences) - 2):
            context, target, alternative = sentences[i:i + 3]
            if len({context, target, alternative}) == 3 and all(8 <= n <= 56 for n in lengths[i:i + 3]):
                pool.append(Example('prose', context, target, alternative))
                break
    if len(train) < 64 or len(test) < 32:
        raise ValueError('The pilot needs at least 64 training and 32 test passages.')
    return train, test


def pack(sequences, pad, device):
    lengths = [len(sequence) for sequence in sequences]
    width = max(lengths)
    ids = torch.tensor([row + [pad] * (width - len(row)) for row in sequences], device=device)
    ends = torch.tensor(lengths, device=device) - 1
    return ids, ends


def encode_hidden(model, batch):
    ids, ends = batch
    event = torch.full(ids.shape[:1], Event.SPEECH, device=ids.device)
    step = model.observe(ids, event, model.initial_state(len(ids)), update_memory=False)
    return step.hidden[torch.arange(len(ids), device=ids.device), ends]


def predict(model, batch):
    hidden = encode_hidden(model, batch)
    action = model.action_embedding.weight[Action.REFLECT].expand(len(hidden), -1)
    predicted = model.predictor(torch.cat((hidden, action), dim=-1))
    return F.normalize(predicted.float(), dim=-1)


@torch.no_grad()
def freeze_targets(model, batches, train_target_ids):
    vectors = []
    for batch in batches:
        with _precision(model.tokens.weight.device):
            vectors.append(model.observation_latent(encode_hidden(model, batch)).float())
    vectors = torch.cat(vectors)
    center = vectors[train_target_ids].mean(dim=0)
    return F.normalize(vectors - center, dim=-1)


@torch.no_grad()
def evaluate(model, test, batches, targets, target_ids):
    predictions = []
    for batch in batches:
        with _precision(model.tokens.weight.device):
            predictions.append(predict(model, batch))
    predictions = torch.cat(predictions)
    correct = targets[[target_ids[row.target] for row in test]]
    alternative = targets[[target_ids[row.alternative] for row in test]]
    similarities = (predictions * correct).sum(dim=-1).tolist()
    margins = (predictions * (correct - alternative)).sum(dim=-1).tolist()
    by_domain = defaultdict(list)
    for example, similarity, margin in zip(test, similarities, margins):
        by_domain[example.domain].append((similarity, margin))
    metrics = {}
    for domain, scores in by_domain.items():
        wins = [margin > 0 for _, margin in scores]
        metrics[domain] = {
            'examples': len(scores),
            'mean_cosine_loss': sum(1 - score for score, _ in scores) / len(scores),
            'correct_choices': sum(wins),
            'choice_accuracy': sum(wins) / len(scores),
        }
        if domain == 'roles':
            metrics[domain]['both_role_swaps_correct'] = sum(a and b for a, b in zip(wins[::2], wins[1::2]))
            metrics[domain]['role_swap_pairs'] = len(wins) // 2
    return metrics


def fit(model, train_contexts, train_targets, params, targets, pad, args, arm):
    optimizer = torch.optim.AdamW(params)
    device = model.tokens.weight.device
    batches = _batch_indices(len(train_contexts), args.batch_size, random.Random(args.seed))
    recent = []
    for step in range(1, args.steps + 1):
        indices = next(batches)
        inputs = pack([train_contexts[i] for i in indices], pad, device)
        optimizer.zero_grad(set_to_none=True)
        with _precision(device):
            predictions = predict(model, inputs)
            expected = targets[train_targets[indices]]
            loss = (1 - (predictions * expected).sum(dim=-1)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for group in params for p in group['params']], 1.0)
        optimizer.step()
        recent.append(loss.item())
        if step == 1 or step % 24 == 0 or step == args.steps:
            print(f'{arm} | step {step}/{args.steps} | recent cosine loss {sum(recent) / len(recent):.4f}', flush=True)
            recent.clear()
    optimizer.zero_grad(set_to_none=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--language', type=Path, required=True)
    parser.add_argument('--prose', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=96)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=4107)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1:
        parser.error('Steps and batch size must be positive.')

    args.output.mkdir(parents=True)
    device = _device(args.device)
    tokenizer = Tokenizer.from_file(str(args.language / 'tokenizer.json'))
    pad = tokenizer.token_to_id('<pad>')
    bos = tokenizer.token_to_id('<bos>')
    rng = random.Random(args.seed)
    roles_train, roles_test = role_examples(rng)
    prose_train, prose_test = prose_examples(args.prose, tokenizer, rng)
    train, test = roles_train + prose_train, roles_test + prose_test
    target_ids = {target: i for i, target in enumerate(dict.fromkeys(
        [row.target for row in train + test] + [row.alternative for row in test]
    ))}

    def tokenize(strings):
        return [[bos, *row.ids] for row in tokenizer.encode_batch(strings, add_special_tokens=False)]

    def batches(encoded):
        return [pack(encoded[i:i + args.batch_size], pad, device)
                for i in range(0, len(encoded), args.batch_size)]

    print(f'Loading custom Serena on {device} | {len(train)} training pairs | {len(test)} holdout pairs', flush=True)
    start = time.perf_counter()
    model, _ = load_checkpoint(args.checkpoint, device)
    _apply_language_weights(model, args.language)
    model.eval().requires_grad_(False)
    model.predictor.float()
    original_predictor = {name: value.detach().cpu().clone() for name, value in model.predictor.state_dict().items()}
    train_target_ids = torch.tensor([target_ids[row.target] for row in train], device=device)
    targets = freeze_targets(model, batches(tokenize(list(target_ids))), train_target_ids)
    train_contexts = tokenize([row.context for row in train])
    test_batches = batches(tokenize([row.context for row in test]))
    last_blocks = tuple(f'blocks.{i}.' for i in range(max(0, len(model.blocks) - 4), len(model.blocks)))
    core = {name: p for name, p in model.named_parameters()
            if name.startswith((*last_blocks, 'final_norm.')) and _trainable(name)}
    head = list(model.predictor.parameters())
    head_group = {'params': head, 'lr': 0.001}
    report = {
        'checkpoint': str(args.checkpoint),
        'language_overlay': str(args.language),
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
        'objective': 'cosine distance to frozen, centered contextual target embeddings',
        'steps_per_arm': args.steps,
        'batch_size': args.batch_size,
        'seed': args.seed,
        'training_examples': {'roles': len(roles_train), 'prose': len(prose_train)},
        'head_parameters': sum(p.numel() for p in head),
        'eligible_core_parameters': sum(p.numel() for p in core.values()),
        'held_out_role_example': vars(roles_test[0]),
    }

    def record(arm):
        report[arm] = evaluate(model, test, test_batches, targets, target_ids)
        report['elapsed_seconds'] = round(time.perf_counter() - start, 2)
        if device.type == 'cuda':
            report['peak_allocated_gib'] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(f'{arm} held out | {json.dumps(report[arm])}', flush=True)

    record('baseline')
    model.predictor.requires_grad_(True)
    fit(model, train_contexts, train_target_ids, [head_group], targets, pad, args, 'head_only')
    record('head_only')

    model.predictor.load_state_dict(original_predictor)
    for parameter in core.values():
        parameter.requires_grad_(True)
    groups = [head_group, {'params': list(core.values()), 'lr': 0.00018}]
    fit(model, train_contexts, train_target_ids, groups, targets, pad, args, 'head_and_core')
    record('head_and_core')
    overlay = {name: p.detach().cpu().contiguous() for name, p in model.named_parameters() if p.requires_grad}
    save_file(overlay, args.output / 'jepa.safetensors')


if __name__ == '__main__':
    main()
