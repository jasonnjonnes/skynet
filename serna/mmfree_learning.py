"""Separate MatMul-Free learning experiment. Reads the custom editor as a starting point."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from .custom import SerenaConfig, SubconsciousCell
from .edit_training import CoreEditor, FAMILIES, MIN_GAIN, _gain
from .experience import DISTRACTORS, EXPERIENCES, _correct, _prompt
from .language import _batch_indices, _precision
from .mmfree import LocalCheckpoint, MatMulFreeCore
from .reading import question_batch
from .skill_tasks import (Example, Session, add_observation, code_passes, coding_tasks, demonstrations,
                          math_tasks, parse_integer, workflow_prompt, workflows)


class CorePort(nn.Module):
    """Reuse the editor's policy with a learned read bridge and new projection-sized banks."""

    def __init__(self, core, editor_path=None):
        super().__init__()
        self.core = core
        core.model.requires_grad_(False)
        config = SerenaConfig()
        custom = SimpleNamespace(
            config=config,
            core_to_subconscious=nn.Linear(config.width + config.latent_width, config.subconscious_width),
            consolidate=SubconsciousCell(config.subconscious_width, config.subconscious_width),
        )
        self.editor = CoreEditor(custom)
        if editor_path is not None:
            self.editor.load_state_dict(load_file(editor_path, device="cpu"))
        self.read_bridge = nn.Linear(core.width, config.width, bias=False)
        self.editor.layers = tuple(range(core.layer_count - len(FAMILIES), core.layer_count))
        self.editor.banks = nn.ModuleList(self.new_bank() for _ in self.editor.layers)
        self.to(core.device)
        self.pad = core.tokenizer.pad_token_id
        if self.pad is None or self.pad == core.tokenizer.eos_token_id:
            self.pad = 0

    def new_bank(self):
        bank = nn.Sequential(nn.Linear(self.core.width, 32, bias=False), nn.Linear(32, self.core.width, bias=False))
        nn.init.zeros_(bank[1].weight)
        return bank

    def ids(self, text, *, start=False):
        tokens = self.core.tokenizer.encode(text, add_special_tokens=False)
        bos = self.core.tokenizer.bos_token_id
        return [bos, *tokens] if start and bos is not None else tokens

    @contextmanager
    def apply(self, edits):
        handles = []
        try:
            for layer, (bank, scale) in (edits or {}).items():
                def add_delta(_, args, output, bank=bank, scale=scale):
                    return output + (bank(args[0]) * scale[:, None, None]).to(output.dtype)
                handles.append(self.core.model.model.layers[layer].attn.o_proj.register_forward_hook(add_delta))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def forward(self, inputs, *, edits=None, cache=None, use_cache=False, mask=None):
        with self.apply(edits):
            return self.core.model.model(input_ids=inputs, attention_mask=mask, past_key_values=cache,
                                         use_cache=use_cache, return_dict=True)

    def confidence(self, hidden):
        bridged = self.read_bridge(hidden)
        address = bridged.new_zeros((bridged.shape[0], self.editor.cell.hidden_size))
        return self.editor.confidence(bridged, address)

    def scores(self, inputs, targets, edits=None):
        """Compute logits only for supervised answer positions."""
        hidden = self(inputs, edits=edits).last_hidden_state
        mask = targets != self.pad
        labels = targets[mask]
        rows = mask.nonzero(as_tuple=True)[0]
        logits = self.core.model.lm_head(hidden[mask]).float()
        token_loss = F.cross_entropy(logits, labels, reduction="none")
        loss = token_loss.new_zeros(inputs.shape[0]).index_add(0, rows, token_loss) / mask.sum(dim=1)
        wrong = (logits.argmax(dim=-1) != labels).long()
        exact = wrong.new_zeros(inputs.shape[0]).index_add(0, rows, wrong) == 0
        last_prompt = mask.long().argmax(dim=1)
        return loss, exact, hidden[range(len(inputs)), last_prompt]

    @torch.no_grad()
    def compare(self, inputs, targets):
        batch = len(inputs)
        branches = len(FAMILIES) + 1
        choices = torch.arange(-1, len(FAMILIES), device=inputs.device).repeat_interleave(batch)
        loss, exact, features = self.scores(inputs.repeat(branches, 1), targets.repeat(branches, 1),
                                            self.editor.edits(choices))
        return loss.view(branches, batch).T, exact.view(branches, batch).T, features[:batch]

    @torch.inference_mode()
    def generate(self, prompt, *, limit=16, cache=None, choose=False, fact_bank=None, fixed_edit=-1):
        if not -1 <= fixed_edit < len(self.editor.layers):
            raise ValueError("The requested MatMul-Free edit bank does not exist.")
        if sum((choose, fact_bank is not None, fixed_edit >= 0)) > 1:
            raise ValueError("Choose one edit source for a generation.")
        device = self.core.device
        ids = self.ids(prompt, start=cache is None)
        tokens = torch.tensor([ids], device=device)
        stop = set(self.core.tokenizer.all_special_ids)
        answer = []
        selected = -1
        with _precision(device):
            edits = None
            if fact_bank is not None:
                edits = {self.editor.layers[-1]: (fact_bank, tokens.new_ones((1,)))}
            if fixed_edit >= 0:
                selected = fixed_edit
                edits = {self.editor.layers[selected]: (self.editor.banks[selected], tokens.new_ones((1,)))}
            if choose:
                features = self(tokens).last_hidden_state[:, -1]
                gain, index = self.confidence(features).max(dim=-1)
                if gain.item() > MIN_GAIN:
                    selected = int(index.item())
                    edits = {self.editor.layers[selected]: (self.editor.banks[selected], tokens.new_ones((1,)))}
            output = self(tokens, cache=cache, use_cache=True, edits=edits)
            for _ in range(limit):
                token = int(self.core.model.lm_head(output.last_hidden_state[:, -1]).argmax(dim=-1).item())
                if token in stop:
                    break
                answer.append(token)
                decoded = self.core.tokenizer.decode(answer, clean_up_tokenization_spaces=False)
                if "\n" in decoded.lstrip("\n"):
                    break
                output = self(tokens.new_tensor([[token]]), cache=output.past_key_values, use_cache=True, edits=edits)
        text = self.core.tokenizer.decode(answer, clean_up_tokenization_spaces=False).lstrip("\n").partition("\n")[0]
        return text.strip(), selected

    @torch.inference_mode()
    def generate_many(self, prompts, *, limit, choose):
        results = []
        device = self.core.device
        stop = set(self.core.tokenizer.all_special_ids)
        with _precision(device):
            for offset in range(0, len(prompts), 8):
                prefixes = [self.ids(prompt, start=True) for prompt in prompts[offset:offset + 8]]
                width = max(map(len, prefixes))
                tokens = torch.tensor([[self.pad] * (width - len(prefix)) + prefix for prefix in prefixes], device=device)
                mask = torch.tensor([[False] * (width - len(prefix)) + [True] * len(prefix) for prefix in prefixes],
                                    device=device)
                edits = None
                selected = [-1] * len(prefixes)
                if choose:
                    hidden = self(tokens, mask=mask).last_hidden_state[:, -1]
                    gain, index = self.confidence(hidden).max(dim=-1)
                    choice = torch.where(gain > MIN_GAIN, index, -1)
                    selected = choice.tolist()
                    edits = self.editor.edits(choice)
                output = self(tokens, mask=mask, use_cache=True, edits=edits)
                replies = [[] for _ in prefixes]
                done = [False] * len(prefixes)
                for _ in range(limit):
                    new_ids = self.core.model.lm_head(output.last_hidden_state[:, -1]).argmax(dim=-1).tolist()
                    for index, token in enumerate(new_ids):
                        if done[index] or token in stop:
                            done[index] = True
                        else:
                            replies[index].append(token)
                            raw = self.core.tokenizer.decode(replies[index], clean_up_tokenization_spaces=False)
                            done[index] = "\n" in raw.lstrip("\n")
                    if all(done):
                        break
                    output = self(tokens.new_tensor(new_ids)[:, None], cache=output.past_key_values,
                                  use_cache=True, edits=edits)
                for reply, choice in zip(replies, selected):
                    text = self.core.tokenizer.decode(reply, clean_up_tokenization_spaces=False)
                    results.append((text.lstrip("\n").partition("\n")[0].strip(), choice))
        return results


def encoded(port, examples):
    eos = port.core.tokenizer.eos_token_id
    return [(example, port.ids(example.prompt, start=True), port.ids(example.answer) + [eos]) for example in examples]


def splits(seed, *, held_out):
    return (
        math_tasks(seed, 24 if held_out else 720, held_out=held_out),
        coding_tasks(seed, 24 if held_out else 720, held_out=held_out),
        workflows(seed, 16 if held_out else 360, held_out=held_out),
    )


def learn_routing(port, steps, seed):
    math, python, agent = splits(seed, held_out=False)
    datasets = [encoded(port, examples) for examples in (
        math, [task.example for task in python], [example for task in agent for example in demonstrations(task)],
    )]
    batches = [_batch_indices(len(records), 4, random.Random(seed + index)) for index, records in enumerate(datasets)]
    bank_params = list(port.editor.banks.parameters())
    selector_params = [param for name, param in port.named_parameters() if not name.startswith("editor.banks.")]
    optimizers = (torch.optim.AdamW(bank_params, lr=0.0006, foreach=True),
                  torch.optim.AdamW(selector_params, lr=0.00025, foreach=True))
    for step in range(steps):
        family = (step // 3) % len(FAMILIES)
        kind = int(step % 3 != 0)
        for parameter in bank_params:
            parameter.requires_grad_(kind == 0)
        for parameter in selector_params:
            parameter.requires_grad_(kind == 1)
        data = [datasets[family][index] for index in next(batches[family])]
        inputs, targets = question_batch(data, port.pad, port.core.device)
        optimizer = optimizers[kind]
        optimizer.zero_grad(set_to_none=True)
        with _precision(port.core.device):
            if kind == 0:
                edits = {port.editor.layers[family]: (port.editor.banks[family], inputs.new_ones((len(inputs),)))}
                loss = port.scores(inputs, targets, edits)[0].mean()
            else:
                scores, exact, features = port.compare(inputs, targets)
                reward = _gain(scores, exact).clamp(-4, 4)
                predicted = port.confidence(features)
                zero = reward.new_zeros((len(inputs), 1))
                desired = torch.cat((zero, reward - MIN_GAIN), dim=1)
                predicted_all = torch.cat((zero, predicted - MIN_GAIN), dim=1)
                loss = F.smooth_l1_loss(predicted, reward) + 0.25 * F.kl_div(
                    (predicted_all * 3).log_softmax(dim=-1), (desired * 3).softmax(dim=-1), reduction="batchmean",
                )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step == 0 or (step + 1) % 60 == 0 or step + 1 == steps:
            print(f"MatMul editor update {step + 1}/{steps} | loss {loss.item():.3f}", flush=True)


def record(checkpoint, custom_editor, output, steps, seed):
    local = LocalCheckpoint(checkpoint)
    print("Loading the local MatMul-Free core to train the separate edit port.", flush=True)
    core = MatMulFreeCore(local)
    torch.manual_seed(seed)
    port = CorePort(core, custom_editor)
    output.mkdir(parents=True, exist_ok=False)
    learn_routing(port, steps, seed)
    save_file({name: parameter.detach().cpu().contiguous() for name, parameter in port.state_dict().items()},
              output / "editor.safetensors")
    print("Recording the same sixteen experiences and fitting independent fact patches.", flush=True)
    for index, episode in enumerate(EXPERIENCES):
        state = None
        for observation in (episode.fact, *DISTRACTORS):
            state, _ = core.advance(observation, state)
        (output / f"state-{index:02}.safetensors").write_bytes(core.snapshot(state))
        # The edit sees only the observation. Questions and reference labels stay outside this phase.
        bank = port.new_bank().to(core.device)
        optimizer = torch.optim.AdamW(bank.parameters(), lr=0.001, foreach=True)
        ids = torch.tensor([port.ids(episode.fact, start=True)], device=core.device)
        edits = {port.editor.layers[-1]: (bank, ids.new_ones((1,)))}
        for _ in range(8):
            optimizer.zero_grad(set_to_none=True)
            with _precision(core.device):
                loss = port.scores(ids[:, :-1], ids[:, 1:], edits)[0].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bank.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        save_file({name: value.detach().cpu() for name, value in bank.state_dict().items()},
                  output / f"fact-edit-{index:02}.safetensors")
    report = {"checkpoint": str(checkpoint.resolve()), "source_editor": str(custom_editor.resolve()),
              "steps": steps, "bank_updates": (steps + 2) // 3, "policy_updates": steps - (steps + 2) // 3,
              "fact_updates_per_episode": 8, "seed": seed, "record_process": os.getpid(),
              "bank_layers_zero_indexed": dict(zip(FAMILIES, port.editor.layers))}
    (output / "setup.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def score_skills(port, seed, *, editor):
    math, python, agents = splits(seed, held_out=True)
    routes = {name: [] for name in FAMILIES}
    math_trials, coding, tool_trials = [], [], []
    for example, (answer, choice) in zip(math, port.generate_many([item.prompt for item in math], limit=16,
                                                                  choose=editor)):
        routes["math"].append(choice)
        math_trials.append({"prompt": example.prompt, "answer": answer, "expected": example.answer.strip(),
                            "correct": parse_integer(answer) == parse_integer(example.answer)})
    for task, (answer, choice) in zip(python, port.generate_many([item.example.prompt for item in python], limit=24,
                                                                choose=editor)):
        routes["python"].append(choice)
        coding.append({"prompt": task.example.prompt, "answer": answer, "passed": code_passes(task, answer)})
    sessions = [Session(task) for task in agents]
    prompts = [workflow_prompt(task) for task in agents]
    histories = [[] for _ in agents]
    for _ in range(6):
        pending = [index for index, session in enumerate(sessions) if not session.done]
        if not pending:
            break
        decisions = port.generate_many([prompts[index] for index in pending], limit=18, choose=editor)
        for index, (action, choice) in zip(pending, decisions):
            routes["workflow"].append(choice)
            observation = sessions[index].apply(action)
            histories[index].append({"action": action, "observation": observation})
            prompts[index] = add_observation(prompts[index], action, observation)
    for task, session, steps in zip(agents, sessions, histories):
        tool_trials.append({"goal": task.goal, "completed": session.success, "read_correct_file": session.read,
                            "steps": steps})
    return {
        "math": {"correct": sum(item["correct"] for item in math_trials), "cases": len(math_trials), "trials": math_trials},
        "python": {"passed": sum(item["passed"] for item in coding), "cases": len(coding), "trials": coding},
        "workflow": {"completed": sum(item["completed"] for item in tool_trials), "cases": len(tool_trials),
                     "read_correct_file": sum(item["read_correct_file"] for item in tool_trials), "trials": tool_trials},
        "routes": {family: dict(zip(("rollback", *FAMILIES), (choices.count(i) for i in range(-1, len(FAMILIES)))))
                   for family, choices in routes.items()},
    }


@torch.inference_mode()
def compare_held_out_edits(port, seed):
    math, python, agents = splits(seed, held_out=True)
    families = (math, [task.example for task in python],
                [example for task in agents for example in demonstrations(task)])
    diagnostics = {}
    for name, examples in zip(FAMILIES, families):
        records = encoded(port, examples)
        gains, realized, counts = [], [], dict.fromkeys(("rollback", *FAMILIES), 0)
        for offset in range(0, len(records), 4):
            inputs, targets = question_batch(records[offset:offset + 4], port.pad, port.core.device)
            with _precision(port.core.device):
                losses, exact, features = port.compare(inputs, targets)
                predicted, choices = port.confidence(features).max(dim=-1)
            choice = torch.where(predicted > MIN_GAIN, choices + 1, 0)
            gain = _gain(losses, exact)
            gains.extend(gain.tolist())
            all_gains = torch.cat((gain.new_zeros((len(gain), 1)), gain), dim=1)
            realized.extend(all_gains.gather(1, choice[:, None]).flatten().tolist())
            for selected in choice.tolist():
                counts[("rollback", *FAMILIES)[selected]] += 1
        diagnostics[name] = {
            "examples": len(records), "selected": counts, "realized_mean_gain": sum(realized) / len(realized),
            "candidate_mean_gain": {family: sum(row[index] for row in gains) / len(gains)
                                    for index, family in enumerate(FAMILIES)},
        }
    return diagnostics


def test(checkpoint, output):
    setup = json.loads((output / "setup.json").read_text(encoding="utf-8"))
    if setup["checkpoint"] != str(checkpoint.resolve()):
        raise ValueError("Use the checkpoint that recorded this experiment.")
    print("Loading MatMul-Free in a fresh process for the held-out tests.", flush=True)
    core = MatMulFreeCore(LocalCheckpoint(checkpoint))
    port = CorePort(core)
    port.load_state_dict(load_file(output / "editor.safetensors", device="cpu"))
    port.eval()
    fact_trials = []
    for index, episode in enumerate(EXPERIENCES):
        question = _prompt(episode.question)
        cache = core.restore((output / f"state-{index:02}.safetensors").read_bytes())
        conflict = core.restore((output / f"state-{index ^ 1:02}.safetensors").read_bytes())
        bank = port.new_bank().to(core.device)
        bank.load_state_dict(load_file(output / f"fact-edit-{index:02}.safetensors", device="cpu"))
        own = port.generate(question, fact_bank=bank)[0]
        bank.load_state_dict(load_file(output / f"fact-edit-{index ^ 1:02}.safetensors", device="cpu"))
        fact_trials.append({
            **asdict(episode), "empty": port.generate(question)[0],
            "recurrent_state": port.generate(question, cache=cache)[0],
            "conflicting_state": port.generate(question, cache=conflict)[0],
            "weight_patch": own, "conflicting_patch": port.generate(question, fact_bank=bank)[0],
            "passage_replayed": port.generate(_prompt(episode.question, episode.fact))[0],
        })
    keys = ("empty", "recurrent_state", "conflicting_state", "weight_patch", "conflicting_patch", "passage_replayed")
    facts = {"cases": len(fact_trials), "scores": {key: sum(_correct(row[key], row["answer"]) for row in fact_trials)
                                                  for key in keys}, "trials": fact_trials}
    for name, own, conflict in (("state", "recurrent_state", "conflicting_state"),
                                ("patch", "weight_patch", "conflicting_patch")):
        facts[f"{name}_follows_both_associations"] = sum(
            _correct(trial[own], trial["answer"]) and _correct(trial[conflict], fact_trials[index ^ 1]["answer"])
            for index, trial in enumerate(fact_trials)
        )
    report = {**setup, "test_process": os.getpid(), "different_process": setup["record_process"] != os.getpid(),
              "experience": facts}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Fact scores", facts["scores"], flush=True)
    print("Scoring held-out math, Python, and workflows with the editor disabled and enabled.", flush=True)
    report["core_only"] = score_skills(port, setup["seed"] + 50, editor=False)
    report["editor_enabled"] = score_skills(port, setup["seed"] + 50, editor=True)
    report["held_out_edits"] = compare_held_out_edits(port, setup["seed"] + 50)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {key: {name: {field: value for field, value in item.items() if field != "trials"}
                  for name, item in report[key].items()} for key in ("core_only", "editor_enabled")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "test"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/mmfreelm-2.7b"))
    parser.add_argument("--editor", type=Path, default=Path(".serna/editor-001/editor.safetensors"))
    parser.add_argument("--output", type=Path, default=Path(".serna/matmul-learning-001"))
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    if args.steps < 3:
        parser.error("Use at least three editor steps.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    start = time.monotonic()
    result = (record(args.checkpoint, args.editor, args.output, args.steps, args.seed) if args.phase == "record"
              else test(args.checkpoint, args.output))
    print(json.dumps({"seconds": time.monotonic() - start, **result}, indent=2), flush=True)


if __name__ == "__main__":
    main()
