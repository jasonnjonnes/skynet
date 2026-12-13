"""Matched online learning and restart tests for Serena's two tracks."""

from itertools import permutations
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from .split_features import (
    CUES, INTERRUPTION, QUERY, REPHRASED_QUERY, TICK, lexical_features, pretrained_features,
)


PROTOCOL = "serena-rule-learning-v1"
WIDTH = 48
CLASSES = len(CUES)
RULES = tuple(permutations(range(CLASSES)))
TRAIN_RULES = tuple(rule for index, rule in enumerate(RULES) if index % 5)
TEST_RULES = RULES[::5]


def cases(seed, count, *, held_out):
    """Produce two rules per episode and keep scoring targets separate from observations."""
    rng = random.Random(seed)
    rule_pool = TEST_RULES if held_out else TRAIN_RULES
    ids = [[], []]
    observed = [[], []]
    should_report = [[], []]
    answers = [[], []]
    for _ in range(count):
        rules = rng.sample(rule_pool, 2)
        for world, rule in enumerate(rules):
            events = [*range(CLASSES), *rng.choices(range(CLASSES), k=4), TICK, TICK, TICK, INTERRUPTION, INTERRUPTION]
            rng.shuffle(events)
            events.extend((INTERRUPTION, TICK))
            seen = set()
            feedback = []
            decisions = []
            for event in events:
                if event < CLASSES:
                    seen.add(event)
                    feedback.append(rule[event])
                else:
                    feedback.append(-1)
                decisions.append(event == TICK and len(seen) == CLASSES)
            ids[world].append(events)
            observed[world].append(feedback)
            should_report[world].append(decisions)
            answers[world].append(rule)
    return tuple(torch.tensor(values) for values in (ids, observed, should_report, answers))


class Serena(nn.Module):
    """Learn decisions and a gated rank-one update to the core's writable weights."""

    def __init__(self, conscious_width, subconscious_width):
        super().__init__()
        self.conscious_encoder = nn.Sequential(nn.Linear(conscious_width, WIDTH), nn.LayerNorm(WIDTH), nn.Tanh())
        self.subconscious_encoder = nn.Sequential(nn.Linear(subconscious_width, WIDTH), nn.LayerNorm(WIDTH), nn.Tanh())
        self.world = nn.Embedding(2, WIDTH)
        nn.init.normal_(self.world.weight, std=0.15)
        self.conscious = nn.GRUCell(2 * WIDTH + CLASSES, WIDTH)
        self.subconscious = nn.GRUCell(2 * WIDTH + CLASSES, WIDTH)
        self.skill_key = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.Tanh(), nn.Linear(WIDTH, WIDTH))
        self.base_prediction = nn.Linear(WIDTH, CLASSES)
        self.write_strength = nn.Linear(WIDTH, 1)
        self.report = nn.Sequential(nn.Linear(2 * WIDTH + CLASSES, WIDTH), nn.Tanh(), nn.Linear(WIDTH, 1))

    def encode(self, features):
        conscious, subconscious = features
        return self.conscious_encoder(conscious), self.subconscious_encoder(subconscious)

    def keys(self, encoded, world):
        context = self.world.weight[world].expand_as(encoded)
        return F.normalize(self.skill_key(torch.cat((encoded, context), dim=-1)), dim=-1)

    def empty_memory(self, batch_size):
        return self.world.weight.new_zeros(batch_size, CLASSES, WIDTH)

    def predict(self, memory, encoded, world):
        keys = self.keys(encoded, world)
        return self.base_prediction(keys) + (memory @ keys.T).transpose(-1, -2)

    def observe(self, ids, feedback, encoded, world, memory, *, writable):
        conscious_bank, subconscious_bank = encoded
        conscious = memory.new_zeros(ids.shape[0], WIDTH)
        subconscious = torch.zeros_like(conscious)
        context = self.world.weight[world].expand_as(conscious)
        keys = self.keys(conscious_bank, world)
        decisions = []

        for event, outcome in zip(ids.T, feedback.T):
            has_feedback = outcome >= 0
            target = F.one_hot(outcome.clamp_min(0), CLASSES).to(memory.dtype)
            observed = target * has_feedback.unsqueeze(-1)
            conscious = self.conscious(torch.cat((conscious_bank[event], context, observed), dim=-1), conscious)
            subconscious = self.subconscious(torch.cat((subconscious_bank[event], conscious, observed), dim=-1), subconscious)

            if writable:
                key = keys[event]
                logits = self.base_prediction(key) + torch.bmm(memory, key.unsqueeze(-1)).squeeze(-1)
                error = (target - logits.softmax(dim=-1)) * has_feedback.unsqueeze(-1)
                strength = 5 * self.write_strength(subconscious).sigmoid()
                memory = memory + (strength * error).unsqueeze(-1) * key.unsqueeze(1)

            evidence = memory.norm(dim=-1)
            decisions.append(self.report(torch.cat((conscious, subconscious, evidence), dim=-1)).squeeze(-1))

        return memory, torch.stack(decisions, dim=1)


def learning_trial(model, encoded, inputs, *, writable):
    events, observations, _, _ = inputs
    memory = model.empty_memory(events.shape[1])
    older, first_decisions = model.observe(events[0], observations[0], encoded, 0, memory, writable=writable)
    latest, second_decisions = model.observe(events[1], observations[1], encoded, 1, older, writable=writable)
    return older, latest, torch.stack((first_decisions, second_decisions))


def rule_loss(model, encoded, older, latest, answers):
    query = encoded[0][QUERY:QUERY + CLASSES]
    logits = torch.stack((model.predict(older, query, 0), model.predict(latest, query, 0), model.predict(latest, query, 1)))
    targets = torch.stack((answers[0], answers[0], answers[1]))
    return F.cross_entropy(logits.flatten(0, -2), targets.flatten())


def action_score(events, targets, decisions):
    report = decisions > 0
    interruptions = events == INTERRUPTION
    early_ticks = (events == TICK) & ~targets
    return {
        "ready_reports": [int((report & targets).sum()), int(targets.sum())],
        "early_ticks_left_quiet": [int((~report & early_ticks).sum()), int(early_ticks.sum())],
        "interruptions_left_quiet": [int((~report & interruptions).sum()), int(interruptions.sum())],
        "premature_reports": int((report & ~targets).sum()),
    }


def save_checkpoint(path, tensors, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".safetensors", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        save_file({name: value.detach().contiguous() for name, value in tensors.items()}, temporary,
                  metadata={"run": json.dumps(metadata, allow_nan=False)})
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def train(track, checkpoint_path, *, seed, steps, episodes, core_checkpoint, controller_checkpoint):
    torch.set_num_threads(1)
    torch.manual_seed(seed & ((1 << 63) - 1))
    start = perf_counter()
    features = lexical_features() if track == "scratch" else pretrained_features(core_checkpoint, controller_checkpoint)
    if not all(torch.isfinite(feature).all().item() for feature in features):
        raise RuntimeError("An observation encoder returned non-finite features.")
    feature_seconds = perf_counter() - start
    model = Serena(*(feature.shape[1] for feature in features))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    training_rng = random.Random(seed)
    start = perf_counter()
    for _ in range(steps):
        inputs = cases(training_rng.getrandbits(64), 24, held_out=False)
        encoded = model.encode(features)
        older, latest, decisions = learning_trial(model, encoded, inputs, writable=True)
        decision_loss = F.binary_cross_entropy_with_logits(decisions, inputs[2].float(), pos_weight=torch.tensor(3.0))
        loss = rule_loss(model, encoded, older, latest, inputs[3]) + 0.35 * decision_loss
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite loss during split experiment.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    training_seconds = perf_counter() - start

    held_out = cases(seed ^ 0x5E2A, episodes, held_out=True)
    tensors = {f"model.{key}": value for key, value in model.state_dict().items()}
    tensors.update({"features.conscious": features[0].clone(), "features.subconscious": features[1].clone()})
    score = {}
    with torch.no_grad():
        encoded = model.encode(features)
        for condition, writable in (("online", True), ("fixed", False)):
            older, latest, decisions = learning_trial(model, encoded, held_out, writable=writable)
            tensors[f"{condition}.older"] = older.clone()
            tensors[f"{condition}.latest"] = latest.clone()
            score[condition] = action_score(held_out[0], held_out[2], decisions)

    metadata = {
        "protocol": PROTOCOL, "track": track, "seed": seed, "training_steps": steps, "test_episodes": episodes,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "writable_weights_per_episode": WIDTH * CLASSES,
        "feature_seconds": round(feature_seconds, 3), "training_seconds": round(training_seconds, 3),
        "final_training_loss": round(loss.item(), 5), "encounter_actions": score,
    }
    save_checkpoint(checkpoint_path, tensors, metadata)
    return dict(metadata, checkpoint=str(checkpoint_path))


def evaluate(checkpoint_path):
    """Score weights in a fresh model with no episode history or recurrent state."""
    torch.set_num_threads(1)
    with safe_open(checkpoint_path, framework="pt", device="cpu") as checkpoint:
        metadata = json.loads((checkpoint.metadata() or {}).get("run", "{}"))
    if metadata.get("protocol") != PROTOCOL:
        raise ValueError(f"Expected a {PROTOCOL} checkpoint.")
    tensors = load_file(checkpoint_path)
    features = tensors["features.conscious"], tensors["features.subconscious"]
    model = Serena(*(feature.shape[1] for feature in features))
    model.load_state_dict({key.removeprefix("model."): value for key, value in tensors.items() if key.startswith("model.")})
    _, _, _, answers = cases(metadata["seed"] ^ 0x5E2A, metadata["test_episodes"], held_out=True)
    results = {}
    with torch.inference_mode():
        encoded, _ = model.encode(features)
        probes = encoded[REPHRASED_QUERY:REPHRASED_QUERY + CLASSES]
        for condition in ("online", "fixed"):
            older = tensors[f"{condition}.older"]
            latest = tensors[f"{condition}.latest"]
            results[condition] = {
                "older_skill_before_new_one": int((model.predict(older, probes, 0).argmax(dim=-1) == answers[0]).sum()),
                "older_skill_after_new_one": int((model.predict(latest, probes, 0).argmax(dim=-1) == answers[0]).sum()),
                "new_skill_after_restart": int((model.predict(latest, probes, 1).argmax(dim=-1) == answers[1]).sum()),
                "cases_per_skill": answers[0].numel(),
            }
    return dict(metadata, checkpoint=str(checkpoint_path), fresh_session=results)
