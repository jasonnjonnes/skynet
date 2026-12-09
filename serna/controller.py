"""Inference-time interface between the recurrent model and its controller."""

from typing import Any, Optional, Protocol


class EmbeddingController(Protocol):
    name: str
    read_layer: int

    def propose(self, activation: Any) -> Optional[Any]:
        """Return one embedding of shape [1, 1, hidden_width], or abstain."""
        ...


class ZeroEmbeddingController:
    """Add one zero-vector step to measure the effect of inserting a step."""

    name = "zero-v1"
    read_layer = -1

    def propose(self, activation: Any) -> Any:
        return activation.new_zeros(activation.shape)
