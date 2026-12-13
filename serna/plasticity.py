"""Bounded regional weight updates, training-only replay and guarded consolidation."""

from collections import OrderedDict
from dataclasses import dataclass
import math
import random
from pathlib import Path
from shutil import copytree

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file


def _unit(model, index):
    per_layer = len(model.blocks[0].skills)
    return model.blocks[index // per_layer].skills[index % per_layer]


def load_groups(model, path):
    path = Path(path) / "groups"
    if not path.exists():
        return
    import json
    indices = json.loads((path / "index.json").read_text())
    size = len(model.blocks) * len(model.blocks[0].skills)
    if not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < size for i in indices):
        raise ValueError("Invalid regional overlay index")
    for i in indices:
        unit = _unit(model, i)
        unit.load_state_dict(load_file(path / f"{i}.safetensors"), strict=True)
    model.changed_groups = set(indices)


def copy_groups(source, destination):
    if (source / "groups").is_dir():
        copytree(source / "groups", destination / "groups")


def save_groups(model, path):
    import json
    indices = sorted(getattr(model, "changed_groups", set()))
    if not indices:
        return
    folder = path / "groups"
    folder.mkdir()
    for i in indices:
        weights = _unit(model, i).state_dict()
        save_file({k: v.cpu().contiguous() for k, v in weights.items()}, folder / f"{i}.safetensors")
    (folder / "index.json").write_text(json.dumps(indices))


class GroupBudget:
    """Only the selected wide matrices own FP32 master weights and Adam moments."""

    def __init__(self, model, budget, learning_rate, interval=8):
        self.model = model
        self.width = len(model.blocks[0].skills)
        self.size = self.width * len(model.blocks)
        if not 0 < budget <= self.size or interval < 1:
            raise ValueError("Invalid number of plastic groups or rotation interval")
        self.budget = budget
        self.interval = interval
        self.lr = learning_rate
        self.visits = torch.zeros(self.size)
        self.importance = torch.zeros(self.size)
        self.modified = torch.zeros(self.size, dtype=torch.bool, device=model.tokens.weight.device)
        self.sensitivity = torch.zeros(self.size)
        self.selected = []
        self.master = []
        self.steps = 0
        self.model.changed_groups = getattr(model, "changed_groups", set())
        for block in model.blocks:
            block.skills.requires_grad_(False)
            block.credit = torch.zeros_like(block.threshold, dtype=torch.float32)
        self.rotate()

    def activate(self, enabled):
        for p, _ in self.master:
            p.requires_grad_(enabled)
        for layer, block in enumerate(self.model.blocks):
            block.plastic_indices = tuple(i % self.width for i in self.selected
                                          if i // self.width == layer) if enabled else ()

    def rotate(self):
        self.activate(False)
        self.optimizer = None
        self.master.clear()
        # One exploration seat, remaining seats use local credit plus a
        # visit penalty. No task labels or activation routing decisions.
        scores = self.sensitivity / (1 + self.importance) / (1 + self.visits).sqrt()
        explore = int((self.visits - 0.01 * scores).argmin())
        scores[explore] = -torch.inf
        self.selected = [explore] + scores.topk(self.budget - 1).indices.tolist()
        self.visits[self.selected] += 1
        for i in self.selected:
            for p in _unit(self.model, i).parameters():
                master = p.detach().float().clone().requires_grad_()
                self.master.append((p, master))
        self.activate(True)
        self.optimizer = torch.optim.AdamW([m for _, m in self.master], lr=self.lr,
                                           weight_decay=0, foreach=False)

    def prepare(self):
        if self.steps and self.steps % self.interval == 0:
            self.rotate()
        for block in self.model.blocks:
            block.credit.zero_()
        for p, m in self.master:
            p.grad = m.grad = None

    @torch.no_grad()
    def commit(self):
        credit = torch.stack([b.credit for b in self.model.blocks]).flatten().cpu()
        self.sensitivity.lerp_(credit / credit.max().clamp_min(1e-12), 0.25)
        for p, m in self.master:
            if p.grad is not None:
                m.grad = p.grad.float()
            p.grad = None
        torch.nn.utils.clip_grad_norm_([m for _, m in self.master], 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        checks = [torch.any(p != m.to(p.dtype)) for p, m in self.master]
        changed = torch.stack(checks).reshape(self.budget, -1).any(-1)
        self.modified[self.selected] |= changed
        for p, m in self.master:
            p.copy_(m)
            m.grad = None
        self.model.changed_groups.update(self.selected)
        self.steps += 1

    def stats(self):
        return {"budget": self.budget, "rotation_interval": self.interval, "updates": self.steps,
                "modified": int(self.modified.sum()), "visited": int((self.visits > 0).sum()), "groups": self.size,
                "master_parameters": sum(p.numel() for p, _ in self.master)}


@dataclass
class Lesson:
    x: torch.Tensor
    y: torch.Tensor
    loss: float
    priority: float
    task: str
    repeats: int = 0
    teacher: torch.Tensor | None = None


class Replay:
    """Only training examples enter this bounded queue. No held-out test feedback."""

    def __init__(self, seed, capacity=512, interval=64):
        self.rng = random.Random(seed)
        self.items = OrderedDict()
        self.capacity = capacity
        self.interval = interval
        self.history = []
        self.last = 0
        self.events = []
        self.processed = 0

    def add(self, x, y, loss, task, teacher=None):
        x, y = x.detach().long().cpu(), y.detach().long().cpu()
        key = (tuple(x.tolist()), tuple(y.tolist()))
        prev = self.items.pop(key, None)
        regression = max(0., loss - prev.loss) if prev else 0.
        priority = min(loss, 8.) + 2 * min(regression, 3.)
        if teacher is not None:
            teacher = teacher.detach().cpu().float().clone()
            priority += 4
        self.items[key] = Lesson(x, y, float(loss), priority, task, prev.repeats if prev else 0, teacher)
        if len(self.items) > self.capacity:
            self.items.popitem(last=False)

    def due(self, step, loss):
        self.history = (self.history + [loss])[-8:]
        if not self.interval or len(self.items) < 3:
            return False
        plateau = len(self.history) == 8 and sum(self.history[-4:]) >= 0.995 * sum(self.history[:4])
        elapsed = step - self.last
        return elapsed >= self.interval or (elapsed >= max(8, self.interval // 2) and plateau)

    def choose(self):
        pool = list(self.items.values())
        candidates = pool
        if len(self.events) % 3 == 0:
            candidates = [v for v in pool if v.task == "writer"] or pool
        weights = [(0.1 + item.priority) / (1 + item.repeats) for item in candidates]
        target = self.rng.choices(candidates, weights=weights, k=1)[0]
        target.repeats += 1
        others = [v for v in pool if v is not target and not torch.equal(v.x, target.x)]
        if len(others) < 2:
            return None
        # Separate, unused examples for transfer and older-skill retention.
        anchor = self.rng.choice(others[:max(1, len(others) // 2)])
        others = [v for v in others if not torch.equal(v.x, anchor.x)]
        if not others:
            return None
        probe = self.rng.choice([v for v in others if v.task == target.task] or others)
        return target, probe, anchor

    def consolidate(self, budget, step, vocabulary, pad):
        """Rehearse in the core from empty state. Guard transfer and retention before committing."""
        from .language import _logits, _precision
        self.last = step
        self.history.clear()
        batch = self.choose()
        if batch is None:
            return
        target, probe, anchor = batch
        model = budget.model
        device = model.tokens.weight.device
        was_training = model.training
        model.eval()
        frozen = [p for p in model.parameters() if p.requires_grad]
        for p in frozen:
            p.requires_grad_(False)
        budget.activate(True)
        masters = budget.master
        for p, _ in masters:
            p.grad = None

        def score(item, teach=False):
            self.processed += item.x.numel()
            with _precision(device):
                logits = _logits(model, item.x[None].to(device), vocabulary)
                labels = item.y.to(device)
                ce = F.cross_entropy(logits[0], labels, ignore_index=pad)
                if teach and item.teacher is not None:
                    student = logits[0][labels != pad].log_softmax(-1)
                    kl = F.kl_div(student, item.teacher.to(device).softmax(-1), reduction="batchmean")
                    return ce, ce + 0.10 * kl
                return (ce, ce) if teach else ce

        accepted = False
        try:
            with torch.no_grad():
                before = [float(score(item)) for item in (probe, anchor)]
            loss, objective = score(target, teach=True)
            if objective.requires_grad:
                objective.backward()
            # Independent one-off normalized gradient step. Adam moments stay
            # untouched, so rejecting restores both weights and optimizer state.
            with torch.no_grad():
                for p, m in masters:
                    if p.grad is not None:
                        grad = p.grad.float()
                        p.copy_(m - budget.lr * grad / grad.square().mean().sqrt().clamp_min(1e-8))
                after = [float(score(item)) for item in (target, probe, anchor)]
                # A small increase on one held-out example can be outweighed by
                # a larger improvement on the other. The rehearsed target is
                # independently required to improve and cannot offset damage.
                net = sum(before) - sum(after[1:])
                accepted = (after[0] < float(loss) and net > 0
                            and all(map(math.isfinite, [float(loss), *before, *after, net])))
                if accepted:
                    for p, m in masters:
                        m.copy_(p)
                    budget.importance[budget.selected] += budget.sensitivity[budget.selected]
                    budget.model.changed_groups.update(budget.selected)
                def safe(values):
                    return [v if math.isfinite(v) else None for v in values]
                self.events.append(dict(step=step, task=target.task, accepted=accepted,
                                        distilled=target.teacher is not None, groups=list(budget.selected),
                                        held_out_gain=net if math.isfinite(net) else None,
                                        before=safe([float(loss), *before]), after=safe(after)))
        finally:
            with torch.no_grad():
                for p, m in masters:
                    if not accepted:
                        p.copy_(m)
                    p.grad = None
            for p in frozen:
                p.requires_grad_(True)
            model.train(was_training)
