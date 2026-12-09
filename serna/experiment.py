"""A controlled delayed-recall task and a model-free test backend."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Optional, Protocol, Tuple


CHOICES = ("amber", "cedar", "flint", "maple")
PHASES = ("observe", "distract", "query")


@dataclass(frozen=True)
class Observation:
    phase: str
    text: str
    model_input: Optional[str] = None
    candidates: Tuple[str, ...] = ()


@dataclass(frozen=True)
class StepResult:
    state: bytes
    answer: Optional[str] = None


class Backend(Protocol):
    name: str

    def step(self, observation: Observation, state: Optional[bytes]) -> StepResult:
        """Advance from only the explicit checkpoint and current observation."""
        ...


class ToyBackend:
    """Copy one cue into state to exercise the runtime deterministically."""

    name = "toy-v1"

    def step(self, observation: Observation, state: Optional[bytes]) -> StepResult:
        if observation.phase == "observe":
            return StepResult(observation.text.encode("utf-8"))
        if observation.phase == "query" and state:
            return StepResult(b"", state.decode("utf-8"))
        return StepResult(state or b"")


def task_step(seed: int, step: int) -> Tuple[Observation, Optional[str]]:
    """Return the observation and, for Jev only, the query's expected answer."""
    episode, index = divmod(step, len(PHASES))
    phase = PHASES[index]
    digest = sha256(f"delayed-recall-v1/{seed}/{episode}".encode("ascii")).digest()
    target = CHOICES[digest[0] % len(CHOICES)]
    if phase == "observe":
        return Observation(phase, target, f"The station password is {target}."), None
    if phase == "distract":
        text = "A bell rings in the hallway."
        return Observation(phase, text, "\n" + text), None
    return Observation(
        phase, "Recall the earlier cue. Choices: " + ", ".join(CHOICES),
        "\nThe station password is", CHOICES,
    ), target


def jev_correct(answer: Optional[str], expected: str) -> bool:
    return answer is not None and answer.strip().casefold() == expected
