"""Give both tracks the same public observations and probe wording."""

from pathlib import Path
import re

import torch
from torch.nn import functional as F


CUES = ("amber", "cedar", "flint", "maple", "pearl", "slate")
TICK = len(CUES)
INTERRUPTION = TICK + 1
QUERY = INTERRUPTION + 1
REPHRASED_QUERY = QUERY + len(CUES)
TEXTS = (
    *(f"Observation: the marker is {cue}." for cue in CUES),
    "A moment passes without a message.",
    "The user interrupts to talk about the weather.",
    *(f"What output should follow the {cue} marker?" for cue in CUES),
    *(f"Predict the result if the marker you see is {cue}." for cue in CUES),
)


def lexical_features():
    words = [re.findall(r"[a-z]+", text.lower()) for text in TEXTS]
    vocabulary = {word: index for index, word in enumerate(sorted(set().union(*words)))}
    features = torch.zeros(len(TEXTS), len(vocabulary))
    for row, tokens in enumerate(words):
        for token in tokens:
            features[row, vocabulary[token]] += 1
    normalized = F.normalize(features)
    return normalized, normalized


def conscious_features(checkpoint):
    from .mmfree import LocalCheckpoint, MatMulFreeCore

    core = MatMulFreeCore(LocalCheckpoint(checkpoint))
    features = []
    for text in TEXTS:
        _, activation = core.advance(text, None, read_layer=-1)
        features.append(activation[0, 0].to(device="cpu", dtype=torch.float32))
    return F.normalize(torch.stack(features))


def subconscious_features(checkpoint):
    from transformers import AutoModel, AutoTokenizer

    path = Path(checkpoint).resolve()
    if not (path / "model.safetensors").is_file():
        raise ValueError(f"Expected a local SmolLM2 Safetensors checkpoint at {path}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True, torch_dtype=torch.bfloat16,
    ).to("cuda").eval()
    features = []
    with torch.inference_mode():
        for text in TEXTS:
            token_ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda")
            output = model(input_ids=token_ids, use_cache=False, return_dict=True)
            features.append(output.last_hidden_state[0, -1].to(device="cpu", dtype=torch.float32))
    return F.normalize(torch.stack(features))


def pretrained_features(core_checkpoint, controller_checkpoint):
    if not torch.cuda.is_available():
        raise RuntimeError("The pretrained track requires CUDA to extract model representations.")
    conscious = conscious_features(core_checkpoint)
    torch.cuda.empty_cache()
    subconscious = subconscious_features(controller_checkpoint)
    torch.cuda.empty_cache()
    return conscious, subconscious
