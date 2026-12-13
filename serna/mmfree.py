"""Local MatMul-Free 2.7B inference and recurrent state snapshots."""

from hashlib import sha256
import json
import math
from pathlib import Path
import re
from typing import Optional, Tuple

from .controller import EmbeddingController
from .experiment import Observation, StepResult


class LocalCheckpoint:
    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        config_path = self.directory / "config.json"
        if not config_path.is_file():
            raise ValueError(f"Expected a local checkpoint directory containing config.json: {directory}")
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(self.config, dict):
            raise ValueError("Expected a JSON object in config.json")
        layout = {
            "model_type": "hgrn_bit", "num_hidden_layers": 32, "hidden_size": 2560,
            "num_heads": 1, "expand_ratio": 1, "use_short_conv": False,
        }
        if any(self.config.get(key) != value for key, value in layout.items()):
            raise ValueError("Expected the published MatMul-Free 2.7B recurrent layout in config.json")

        weights = self.directory / "model.safetensors"
        index = self.directory / "model.safetensors.index.json"
        if weights.is_file():
            self.files = [config_path, weights]
        elif index.is_file():
            index_data = json.loads(index.read_text(encoding="utf-8"))
            weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("Safetensors index has no weight map")
            if not all(isinstance(shard, str) for shard in weight_map.values()):
                raise ValueError("Safetensors index contains an invalid shard filename")
            shards = sorted(set(weight_map.values()))
            for shard in shards:
                if Path(shard).name != shard or not shard.endswith(".safetensors"):
                    raise ValueError(f"Expected a local Safetensors shard filename, got {shard!r}")
                if not (self.directory / shard).is_file():
                    raise ValueError(f"Missing local Safetensors shard: {shard}")
            self.files = [config_path, index, *(self.directory / shard for shard in shards)]
        else:
            raise ValueError(f"Expected local Safetensors model weights in {directory}")

        tokenizer_files = (
            "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
            "special_tokens_map.json", "added_tokens.json",
        )
        for filename in tokenizer_files:
            file = self.directory / filename
            if file.is_file():
                self.files.append(file)

    def fingerprint(self) -> str:
        digest = sha256()
        for file in self.files:
            digest.update(file.name.encode("utf-8") + b"\0")
            file_digest = sha256()
            with file.open("rb") as source:
                for chunk in iter(lambda: source.read(4 * 2**20), b""):
                    file_digest.update(chunk)
            digest.update(file_digest.digest())
        return digest.hexdigest()


class MatMulFreeCore:
    def __init__(self, checkpoint: LocalCheckpoint):
        try:
            import torch
            import transformers
            import triton
            from mmfreelm.models import HGRNBitForCausalLM
            from safetensors import SafetensorError
            from safetensors.torch import load, save
        except ImportError as error:
            raise RuntimeError(f"GPU dependencies are required. See the README setup section. {error}") from error

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot see a CUDA device. Check the home PC GPU setup.")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The CUDA runtime did not report BF16 support for this GPU")

        self.torch = torch
        self.device = torch.device("cuda:0")
        self.versions = {
            "torch": torch.__version__, "transformers": transformers.__version__, "triton": triton.__version__,
        }
        self.serialize = save
        self.deserialize = load
        self.serialization_error = SafetensorError
        self.width = checkpoint.config["hidden_size"]
        self.layer_count = checkpoint.config["num_hidden_layers"]
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            checkpoint.directory, local_files_only=True, trust_remote_code=False,
        )
        self.model = HGRNBitForCausalLM.from_pretrained(
            checkpoint.directory, local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16,
        ).to(self.device).eval()

    def _validate_cache(self, cache):
        if len(cache) != self.layer_count:
            raise ValueError("Recurrent state has the wrong number of layers")
        for layer in cache:
            if len(layer) != 1 or tuple(layer[0].shape) != (1, 1, self.width):
                raise ValueError("Recurrent state has an unexpected tensor shape")
            if layer[0].dtype != self.torch.bfloat16:
                raise ValueError("Recurrent state has an unexpected tensor dtype")

    def snapshot(self, cache) -> bytes:
        self._validate_cache(cache)
        return self.serialize({
            f"layer_{index}": layer[0].detach().cpu().contiguous()
            for index, layer in enumerate(cache)
        })

    def restore(self, snapshot: bytes):
        try:
            tensors = self.deserialize(snapshot)
        except self.serialization_error as error:
            raise ValueError("Cannot read the recurrent Safetensors snapshot") from error
        names = [f"layer_{index}" for index in range(self.layer_count)]
        if set(tensors) != set(names):
            raise ValueError("Recurrent snapshot has unexpected tensor names")
        cache = tuple((tensors[name],) for name in names)
        self._validate_cache(cache)
        return tuple((layer[0].to(self.device),) for layer in cache)

    def _tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _forward(self, cache, *, token_ids=None, embedding=None, read_layer=None):
        with self.torch.inference_mode():
            inputs = {"inputs_embeds": embedding}
            if token_ids is not None:
                inputs = {"input_ids": self.torch.tensor([token_ids], device=self.device)}
            output = self.model(
                **inputs, past_key_values=cache, use_cache=True,
                output_hidden_states=read_layer is not None, return_dict=True,
            )
        if output.past_key_values is None:
            raise RuntimeError("The core did not return a recurrent state")
        return output

    def _start_tokens(self, token_ids, cache):
        bos = self.tokenizer.bos_token_id
        return [bos, *token_ids] if cache is None and bos is not None else token_ids

    def advance(self, text, cache, read_layer=None):
        token_ids = self._start_tokens(self._tokens(text), cache)
        output = self._forward(cache, token_ids=token_ids, read_layer=read_layer)
        activation = None
        if read_layer is not None:
            hidden_states = output.hidden_states
            if not hidden_states or not -len(hidden_states) <= read_layer < len(hidden_states):
                raise ValueError(f"Model did not expose controller read layer {read_layer}")
            activation = hidden_states[read_layer][:, -1:, :]
        return output.past_key_values, activation

    def write(self, embedding, cache):
        with self.torch.inference_mode():
            if not self.torch.is_tensor(embedding) or tuple(embedding.shape) != (1, 1, self.width):
                raise ValueError(f"Controller must return a tensor with shape (1, 1, {self.width})")
            embedding = embedding.to(device=self.device, dtype=self.torch.bfloat16)
            if not self.torch.isfinite(embedding).all().item():
                raise ValueError("Controller returned a non-finite embedding")
            return self._forward(cache, embedding=embedding).past_key_values

    def complete(self, prompt: str, cache, *, max_tokens: int):
        """Continue from a recurrent cache and return the reply and updated cache."""
        prompt_ids = self._start_tokens(self._tokens(prompt), cache)
        output = self._forward(cache, token_ids=prompt_ids)
        prompt_state = self.snapshot(output.past_key_values)
        generated = []
        reply = ""
        stop_tokens = set(self.tokenizer.all_special_ids)
        stop_tokens.discard(self.tokenizer.unk_token_id)

        for _ in range(max_tokens):
            token = output.logits[0, -1].argmax().item()
            if token in stop_tokens:
                break
            generated.append(token)
            decoded = self.tokenizer.decode(generated, clean_up_tokenization_spaces=False)
            boundary = re.search(r"\n\s*(?:User|Assistant):", decoded, re.IGNORECASE)
            if boundary:
                reply = decoded[:boundary.start()]
                reply_ids = self._tokens(reply)
                cache = self.restore(prompt_state)
                if reply_ids:
                    cache = self._forward(cache, token_ids=reply_ids).past_key_values
                return reply.strip(), cache
            reply = decoded
            output = self._forward(output.past_key_values, token_ids=[token])
        return reply.strip(), output.past_key_values

    def choose(self, prompt: str, candidates: Tuple[str, ...], cache) -> str:
        if not candidates:
            raise ValueError("A model-backed query requires answer candidates")
        with self.torch.inference_mode():
            prefix_ids = self._tokens(prompt)
            output = self._forward(cache, token_ids=self._start_tokens(prefix_ids, cache))
            first_token_scores = output.logits[0, -1].float().log_softmax(dim=-1)
            scores = []
            for candidate in candidates:
                complete = self._tokens(prompt + " " + candidate)
                suffix = complete[len(prefix_ids):]
                if complete[:len(prefix_ids)] != prefix_ids or not suffix:
                    raise ValueError(f"Tokenizer changed the query boundary for candidate {candidate!r}")
                score = first_token_scores[suffix[0]].item()
                if len(suffix) > 1:
                    # RecurrentCache updates its tensors in place. Fork every candidate independently.
                    branch = tuple(tuple(tensor.clone() for tensor in layer) for layer in output.past_key_values)
                    continuation = self._forward(branch, token_ids=suffix[:-1])
                    tokens = self.torch.tensor(suffix[1:], device=self.device).unsqueeze(-1)
                    scores_by_token = continuation.logits[0].float().log_softmax(dim=-1)
                    score += scores_by_token.gather(-1, tokens).sum().item()
                if not math.isfinite(score):
                    raise RuntimeError("The model returned a non-finite answer score")
                scores.append(score / len(suffix))
        return candidates[max(range(len(scores)), key=scores.__getitem__)]


class MatMulFreeBackend:
    def __init__(self, core: MatMulFreeCore, fingerprint: str, controller: Optional[EmbeddingController] = None):
        self.core = core
        self.controller = controller
        signal = "off" if controller is None else f"{controller.name}@{controller.read_layer}"
        self.name = f"mmfree-2.7b-v1:{signal}:{fingerprint}"

    def step(self, observation: Observation, state: Optional[bytes]) -> StepResult:
        cache = None if observation.phase == "observe" or not state else self.core.restore(state)
        text = observation.model_input if observation.model_input is not None else observation.text
        if observation.phase == "query":
            answer = self.core.choose(text, observation.candidates, cache)
            return StepResult(b"", answer)

        controller = self.controller if observation.phase == "distract" else None
        read_layer = controller.read_layer if controller is not None else None
        cache, activation = self.core.advance(text, cache, read_layer)
        if controller is not None:
            proposal = controller.propose(activation)
            if proposal is not None:
                cache = self.core.write(proposal, cache)
        return StepResult(self.core.snapshot(cache))
