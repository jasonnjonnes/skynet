"""Measure open-ended recall after transferring only writable memory matrices."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch

from .custom import Event
from .custom_io import load_checkpoint
from .language import _apply_language_weights, _device, _greedy_answers, _overlay_report, _precision, _progress
from .reading import _normalize


@dataclass(frozen=True)
class Experience:
    fact: str
    question: str
    answer: str


def _pair(question, first, second):
    return Experience(first[0], question, first[1]), Experience(second[0], question, second[1])


EXPERIENCES = (
    *_pair("Where did Tom go?", ("Tom went to the garden. Emma went to the kitchen.", "garden"),
          ("Tom went to the kitchen. Emma went to the garden.", "kitchen")),
    *_pair("Where can you find Lucy?", ("Lucy walked to the park. Max walked to the library.", "park"),
          ("Lucy walked to the library. Max walked to the park.", "library")),
    *_pair("Who received the book?", ("Sam handed the book to Lily. Ben kept the box.", "Lily"),
          ("Lily handed the book to Sam. Ben kept the box.", "Sam")),
    *_pair("Who ended up with the ball?", ("Mia gave a ball to Jack. Anna kept the hat.", "Jack"),
          ("Jack gave a ball to Mia. Anna kept the hat.", "Mia")),
    *_pair("Where is Anna now?", ("Anna went to the shop. Later, Anna went to the school. Tim was in the yard.", "school"),
          ("Anna went to the school. Later, Anna went to the shop. Tim was in the yard.", "shop")),
    *_pair("Where did Max go last?", ("Max walked to the hall. Later, Max walked to the bedroom. Sam was in the yard.", "bedroom"),
          ("Max walked to the bedroom. Later, Max walked to the hall. Sam was in the yard.", "hall")),
    *_pair("Where did Emma put the apple?", ("Emma put the apple in the basket and the cup in the drawer.", "basket"),
          ("Emma put the apple in the drawer and the cup in the basket.", "drawer")),
    *_pair("What did Tim put in the box?", ("Tim put the flower in the box and the pen in his bag.", "flower"),
          ("Tim put the pen in the box and the flower in his bag.", "pen")),
)
DISTRACTORS = ("The wind blew softly for a while.", "A cloud moved across the sky.")


def _artifact_id(language):
    digest = hashlib.sha256()
    for name in ("language.safetensors", "writer.safetensors", "tokenizer.json", "report.json"):
        path = language / name
        if path.is_file():
            with path.open("rb") as file:
                digest.update(hashlib.file_digest(file, "sha256").digest())
    for file in sorted((language / "groups").glob("*")):
        digest.update(file.name.encode())
        with file.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _fixture_id():
    content = {"experiences": [asdict(case) for case in EXPERIENCES], "distractors": DISTRACTORS}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def _load(checkpoint, language, device):
    report = _overlay_report(checkpoint, language)
    device = _device(device)
    model, _ = load_checkpoint(checkpoint, device)
    if device.type == "cpu":
        model.float()
    _apply_language_weights(model, language)
    tokenizer = Tokenizer.from_file(str(language / "tokenizer.json"))
    return model.eval(), tokenizer, {"base_id": report["base_id"], "overlay_id": _artifact_id(language),
                                     "fixture_id": _fixture_id()}


def _ids(tokenizer, prompt):
    return [tokenizer.token_to_id("<bos>")] + tokenizer.encode(prompt, add_special_tokens=False).ids


def _prompt(question, passage=""):
    source = f" {passage}" if passage else ""
    return f"Question: {question}\nPassage:{source}\nAnswer:"


def _stack(states):
    return type(states[0])(**{
        k: torch.cat([getattr(state, k) for state in states], dim=int(k == "recurrence"))
        for k, value in vars(states[0]).items() if value is not None})


def _decode(model, tokenizer, prompts, *, states=None):
    guesses = []
    for offset in range(0, len(prompts), 8):
        prefixes = [_ids(tokenizer, prompt) for prompt in prompts[offset:offset + 8]]
        state = _stack(states[offset:offset + 8]) if states is not None else None
        guesses.extend(_greedy_answers(model, tokenizer, prefixes, length=max(map(len, prefixes)) + 13, state=state))
    return guesses


@torch.inference_mode()
def record_experience(checkpoint, language, artifact, *, device):
    if artifact.exists():
        raise ValueError(f"An experience artifact already exists at {artifact}.")
    _progress("Loading Serena to observe the facts and unrelated events.")
    model, tokenizer, identity = _load(checkpoint, language, device)
    return record_loaded(model, tokenizer, identity, artifact)


@torch.inference_mode()
def record_loaded(model, tokenizer, identity, artifact):
    device = model.tokens.weight.device
    event = torch.tensor([Event.SPEECH], device=device)
    states = []
    with _precision(device):
        for case in EXPERIENCES:
            state = model.initial_state(1)
            # The experience arrives before the question, including in the write branch.
            for observation in (case.fact, *DISTRACTORS):
                token_ids = torch.tensor([_ids(tokenizer, observation)], device=device)
                state = model.observe(token_ids, event, state, update_memory=True).state
            states.append(state)
    memory = torch.cat([state.fast_weights.cpu() for state in states])
    if not torch.isfinite(memory).all().item():
        raise ValueError("The recorded memory contains nonfinite values.")
    carry = _decode(model, tokenizer, [_prompt(case.question) for case in EXPERIENCES], states=states)
    manifest = {**identity, "record_process_id": os.getpid(), "cases": len(EXPERIENCES),
                "memory_shape": list(memory.shape), "writes_with_nonzero_weights": int(
                    memory.ne(0).flatten(1).any(dim=1).sum().item()), "within_session_answers": carry}
    artifact.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=artifact.parent, prefix=".experience-") as temporary:
        staging = Path(temporary)
        save_file({"fast_weights": memory.contiguous()}, staging / "memory.safetensors")
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(artifact)
    return {**manifest, "artifact": str(artifact.resolve())}


def _correct(answer, expected):
    return _normalize(answer) == _normalize(expected)


@torch.inference_mode()
def test_experience(checkpoint, language, artifact, *, device):
    _progress("Loading Serena in the question session.")
    model, tokenizer, identity = _load(checkpoint, language, device)
    return test_loaded(model, tokenizer, identity, artifact)


@torch.inference_mode()
def test_loaded(model, tokenizer, identity, artifact):
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError("The recorded experience belongs to different model weights or questions.")
    device = model.tokens.weight.device
    tensors = load_file(artifact / "memory.safetensors", device=str(device))
    expected_shape = model.initial_state(len(EXPERIENCES)).fast_weights.shape
    if (set(tensors) != {"fast_weights"} or tensors["fast_weights"].shape != expected_shape or
            tensors["fast_weights"].dtype != torch.float32 or not torch.isfinite(tensors["fast_weights"]).all().item()):
        raise ValueError("Expected one finite runtime memory tensor of the configured shape.")
    memory = tensors["fast_weights"]
    questions = [_prompt(case.question) for case in EXPERIENCES]
    empty = _decode(model, tokenizer, questions)
    own = _decode(model, tokenizer, questions, states=[
        replace(model.initial_state(1), fast_weights=memory[index:index + 1]) for index in range(len(EXPERIENCES))
    ])
    other = _decode(model, tokenizer, questions, states=[
        replace(model.initial_state(1), fast_weights=memory[index ^ 1].unsqueeze(0)) for index in range(len(EXPERIENCES))
    ])
    # Generate every fresh-session answer before presenting the text for the replay diagnostic.
    replay = _decode(model, tokenizer, [_prompt(case.question, case.fact) for case in EXPERIENCES])
    outputs = {"empty": empty, "restored": own, "conflicting": other,
               "same_session": manifest["within_session_answers"], "passage_replayed": replay}
    scores = {
        name: {"correct": sum(_correct(guess, case.answer) for guess, case in zip(answers, EXPERIENCES)),
               "both_pair_members_correct": sum(
                   _correct(answers[index], EXPERIENCES[index].answer) and
                   _correct(answers[index + 1], EXPERIENCES[index + 1].answer)
                   for index in range(0, len(EXPERIENCES), 2)
               )}
        for name, answers in outputs.items()
    }
    return {
        **identity, "cases": len(EXPERIENCES), "pairs": len(EXPERIENCES) // 2, "distractors": DISTRACTORS,
        "record_process_id": manifest["record_process_id"], "test_process_id": os.getpid(),
        "different_process": manifest["record_process_id"] != os.getpid(),
        "writes_with_nonzero_weights": manifest["writes_with_nonzero_weights"], "scores": scores,
        "pairs_with_distinct_memory": sum(not torch.equal(memory[index], memory[index + 1])
                                          for index in range(0, len(EXPERIENCES), 2)),
        "restored_answer_changes": sum(_normalize(given) != _normalize(blank) for given, blank in zip(own, empty)),
        "answers_following_memory_swap": sum(
            _correct(own[index], case.answer) and _correct(other[index], EXPERIENCES[index ^ 1].answer)
            for index, case in enumerate(EXPERIENCES)
        ),
        "trials": [{**asdict(case), "fresh_prompt": questions[index],
                    **{name: answers[index] for name, answers in outputs.items()}}
                   for index, case in enumerate(EXPERIENCES)],
    }
