"""Opt-in MatMul-Free learning trials with verification and sleep-only retraining."""

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from .edit_training import FAMILIES, MIN_GAIN
from .language import _precision
from .mmfree import LocalCheckpoint, MatMulFreeCore
from .mmfree_learning import CorePort, splits
from .skill_tasks import (CodingTask, Example, Session, add_observation, code_passes, parse_integer,
                          workflow_prompt)


@dataclass(frozen=True)
class Outcome:
    passed: bool
    response: str


@dataclass(frozen=True)
class Review:
    approved: bool
    margins: tuple[float, float]


@dataclass
class Cycle:
    patience: int
    approvals: dict[str, int] = field(default_factory=dict)
    consecutive_without_gain: int = 0
    trials: int = 0
    sleeps: int = 0

    @property
    def needs_sleep(self):
        return self.consecutive_without_gain >= self.patience

    def record(self, domain, edit, *, improved, preserved, review):
        if self.needs_sleep:
            raise RuntimeError("Retrain the selector before scheduling another learning trial.")
        accepted = improved and preserved and review is not None and review.approved
        self.trials += 1
        if accepted:
            self.approvals[domain] = edit
            self.consecutive_without_gain = 0
        else:
            self.consecutive_without_gain += 1
        return accepted

    def slept(self):
        if not self.needs_sleep:
            raise RuntimeError("The selector has not reached its sleep threshold.")
        self.sleeps += 1
        self.consecutive_without_gain = 0


@dataclass
class Feedback:
    features: torch.Tensor
    edit: int
    reward: float


class Jev:
    """Use a separate language model to review results with reference evidence."""

    def __init__(self, checkpoint, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16,
            trust_remote_code=False,
        ).to(device).eval().requires_grad_(False)

    def _score(self, prompt, completion):
        options = {"add_special_tokens": False}
        prefix = self.tokenizer.encode(prompt, **options)
        suffix = self.tokenizer.encode(completion, **options)
        ids = torch.tensor([prefix + suffix], device=self.device)
        logits = self.model(input_ids=ids, use_cache=False).logits[0, len(prefix) - 1:-1].float()
        labels = ids[0, len(prefix):].unsqueeze(1)
        return logits.log_softmax(dim=-1).gather(-1, labels).sum().item()

    @torch.inference_mode()
    def review(self, task, reference, current, candidate):
        def prompt(first, second):
            return (
                f"Compare these responses to the task.\nTask: {task}\n"
                f"Reference evidence: {reference}\n"
                f"A: {first.response}\nIndependent checks for A: {'pass' if first.passed else 'fail'}\n"
                f"B: {second.response}\nIndependent checks for B: {'pass' if second.passed else 'fail'}\n"
                "Which response is better supported by the evidence?\nChoice:"
            )

        normal = prompt(current, candidate)
        swapped = prompt(candidate, current)
        first = self._score(normal, " B") - self._score(normal, " A")
        second = self._score(swapped, " A") - self._score(swapped, " B")
        return Review(first > 0 and second > 0, (first, second))


def _prompt(case):
    if isinstance(case, Example):
        return case.prompt
    if isinstance(case, CodingTask):
        return case.example.prompt
    return workflow_prompt(case)


def _reference(case):
    if isinstance(case, Example):
        return f"The correct final number is {case.answer.strip()}."
    if isinstance(case, CodingTask):
        return "The expression must return the correct integer on every hidden execution case."
    return "Read the right source, use its numbers in the calculator, check the result, and finish."


@torch.no_grad()
def _execute(port, case, edit):
    prompt = _prompt(case)
    if isinstance(case, Example):
        answer, _ = port.generate(prompt, limit=16, fixed_edit=edit)
        expected = parse_integer(case.answer)
        return Outcome(expected is not None and parse_integer(answer) == expected, answer)
    if isinstance(case, CodingTask):
        answer, _ = port.generate(prompt, limit=24, fixed_edit=edit)
        return Outcome(code_passes(case, answer), answer)
    session = Session(case)
    trace = []
    for _ in range(6):
        action, _ = port.generate(prompt, limit=18, fixed_edit=edit)
        observation = session.apply(action)
        trace.append(f"{action} -> {observation}")
        if session.done:
            break
        prompt = add_observation(prompt, action, observation)
    return Outcome(session.success, "\n".join(trace))


@torch.no_grad()
def _features(port, case):
    inputs = torch.tensor([port.ids(_prompt(case), start=True)], device=port.core.device)
    with _precision(port.core.device):
        hidden = port(inputs).last_hidden_state[:, -1]
        predicted = port.confidence(hidden).squeeze(0).cpu()
    return hidden.detach().cpu(), predicted


def _asleep(port, cycle, feedback, steps):
    if not cycle.needs_sleep:
        raise RuntimeError("Sleep requires a plateau in verified live results.")
    if not feedback:
        raise ValueError("Sleep needs at least one tested live edit to replay.")
    port.requires_grad_(False)
    parameters = [value for name, value in port.named_parameters() if not name.startswith("editor.banks.")]
    for parameter in parameters:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(parameters, lr=0.00025, foreach=True)
    device = port.core.device
    evidence = feedback[-64:]
    inputs = torch.cat([trial.features for trial in evidence]).to(device)
    choices = torch.tensor([trial.edit for trial in evidence], device=device).unsqueeze(1)
    rewards = torch.tensor([trial.reward for trial in evidence], device=device)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with _precision(device):
            predicted = port.confidence(inputs).gather(1, choices).squeeze(1)
            loss = F.smooth_l1_loss(predicted, rewards)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.detach().item())
    optimizer.zero_grad(set_to_none=True)
    port.requires_grad_(False)
    cycle.slept()
    return {"replayed_examples": len(evidence), "updates": steps, "first_loss": losses[0], "last_loss": losses[-1]}


def _store(output, port, cycle, events, checkpoint, feedback):
    state = {"checkpoint": str(checkpoint.resolve()), "cycle": asdict(cycle), "events": events}
    evidence = feedback[-64:]
    tensors = {f"port.{name}": value.detach().cpu().contiguous() for name, value in port.state_dict().items()}
    tensors["replay.features"] = torch.cat([trial.features for trial in evidence]).contiguous()
    tensors["replay.edits"] = torch.tensor([trial.edit for trial in evidence])
    tensors["replay.rewards"] = torch.tensor([trial.reward for trial in evidence])
    # Commit the approvals, editor, and replay together before updating the readable report.
    temporary = output / "session.tmp"
    save_file(tensors, temporary, metadata={"state": json.dumps(state, allow_nan=False)})
    temporary.replace(output / "session.safetensors")
    report = output / "state.tmp"
    report.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report.replace(output / "state.json")


def run(checkpoint, port_path, verifier, output, *, episodes, patience, sleep_steps, seed):
    if output.exists():
        raise ValueError(f"An experiment already exists at {output}.")
    core = MatMulFreeCore(LocalCheckpoint(checkpoint))
    port = CorePort(core)
    port.load_state_dict(load_file(port_path, device="cpu"))
    port.eval().requires_grad_(False)
    jev = Jev(verifier, core.device)
    practice = splits(seed, held_out=True)
    canaries = splits(seed + 1, held_out=True)
    cycle, replay, events = Cycle(patience), [], []
    output.mkdir(parents=True)
    for number in range(episodes):
        group = number % len(FAMILIES)
        domain = FAMILIES[group]
        case = practice[group][(number // len(FAMILIES)) % len(practice[group])]
        current_edit = cycle.approvals.get(domain, -1)
        features, predicted = _features(port, case)
        available = [index for index in range(len(FAMILIES)) if index != current_edit]
        proposed = max(available, key=lambda index: predicted[index].item())
        if predicted[proposed].item() < MIN_GAIN or number % 4 == 3:
            proposed = available[(number // len(FAMILIES)) % len(available)]
        current = _execute(port, case, current_edit)
        candidate = _execute(port, case, proposed)
        improved = candidate.passed and not current.passed
        preserved = True
        review = None
        if improved:
            guard = canaries[group][(number // len(FAMILIES)) % len(canaries[group])]
            before, after = _execute(port, guard, current_edit), _execute(port, guard, proposed)
            preserved = not before.passed or after.passed
            if preserved:
                review = jev.review(_prompt(case), _reference(case), current, candidate)
        accepted = cycle.record(domain, proposed, improved=improved, preserved=preserved, review=review)
        harmed = (current.passed and not candidate.passed) or (improved and not accepted)
        reward = 1.0 if accepted else -1.0 if harmed else 0.0
        replay.append(Feedback(features, proposed, reward))
        events.append({"phase": "awake", "domain": domain, "previous_edit": current_edit,
                       "proposed_edit": proposed, "current": asdict(current), "candidate": asdict(candidate),
                       "jev": asdict(review) if review is not None else None, "preserved": preserved,
                       "accepted": accepted, "reward": reward})
        print(f"Awake trial {number + 1}/{episodes} | {domain} | accepted={accepted} | reward={reward:+.0f}", flush=True)
        _store(output, port, cycle, events, checkpoint, replay)
        if cycle.needs_sleep:
            sleep = _asleep(port, cycle, replay, sleep_steps)
            events.append({"phase": "sleep", **sleep})
            print(f"Sleep {cycle.sleeps} | {sleep['updates']} selector updates", flush=True)
            _store(output, port, cycle, events, checkpoint, replay)
    return asdict(cycle)


def answer(output, domain, prompt, limit):
    with safe_open(output / "session.safetensors", framework="pt", device="cpu") as snapshot:
        state = json.loads(snapshot.metadata()["state"])
        port_weights = {name.removeprefix("port."): snapshot.get_tensor(name)
                        for name in snapshot.keys() if name.startswith("port.")}
    core = MatMulFreeCore(LocalCheckpoint(Path(state["checkpoint"])))
    port = CorePort(core)
    port.load_state_dict(port_weights)
    port.eval().requires_grad_(False)
    edit = state["cycle"]["approvals"].get(domain, -1)
    response, _ = port.generate(prompt, limit=limit, fixed_edit=edit)
    return {"response": response, "approved_edit": edit if edit >= 0 else None}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    learning = commands.add_parser("run", help="run verified trials and retrain after a plateau")
    learning.add_argument("--checkpoint", type=Path, default=Path("models/mmfreelm-2.7b"))
    learning.add_argument("--port", type=Path, default=Path(".serna/matmul-learning-001/editor.safetensors"))
    learning.add_argument("--verifier", type=Path, default=Path("models/smollm2-360m"))
    learning.add_argument("--output", type=Path, default=Path(".serna/wake-sleep-001"))
    learning.add_argument("--episodes", type=positive_int, default=12)
    learning.add_argument("--plateau", type=positive_int, default=3)
    learning.add_argument("--sleep-steps", type=positive_int, default=48)
    learning.add_argument("--seed", type=int, default=219)
    speaking = commands.add_parser("answer", help="generate one reply using an approved edit")
    speaking.add_argument("--output", type=Path, default=Path(".serna/wake-sleep-001"))
    speaking.add_argument("--domain", choices=("general", *FAMILIES), default="general")
    speaking.add_argument("--limit", type=positive_int, default=32)
    speaking.add_argument("prompt")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.command == "run":
        result = run(args.checkpoint, args.port, args.verifier, args.output, episodes=args.episodes,
                     patience=args.plateau, sleep_steps=args.sleep_steps, seed=args.seed)
    else:
        result = answer(args.output, args.domain, args.prompt, args.limit)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
