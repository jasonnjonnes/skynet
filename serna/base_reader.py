"""Read two fresh reports through the current regional model.

The association head was trained to compare reports under an unknown
reliability convention. Its signed score is a feature, not a probability.
Until feedback establishes an orientation, the original policy breaks
ties by choosing the first report. No report text survives the read.
"""
from dataclasses import dataclass
from pathlib import Path

import torch

from .custom import Event
from .language import _precision
from .learned_scope import AssociationReader
from .online_association import OnlineAssociation
from .scope_experience import index


@dataclass(frozen=True)
class ReportChoice:
    choice: int
    score: float
    calibrated: bool


class BaseReader:
    """A shared speech encoder and a private, resettable feedback memory."""

    def __init__(self, core, tokenizer, state):
        self.core, self.tokenizer = core, tokenizer
        width = core.config.width
        encoding = state.get("reader.encode.weight")
        if encoding is None or encoding.ndim != 2 or encoding.shape[1] != width:
            raise ValueError("Reader is incompatible with the regional width")
        with torch.random.fork_rng(devices=[]):
            self.head = OnlineAssociation(torch.zeros(width), AssociationReader(width, len(encoding)))
        expected = self.head.state_dict()
        if state.keys() != expected.keys() or any(
                v.shape != expected[k].shape or v.dtype != expected[k].dtype or not v.isfinite().all()
                for k, v in state.items()):
            raise ValueError("Incomplete or invalid association reader")
        if state["precision"] < .01:
            raise ValueError("Invalid feedback precision")
        self.head.load_state_dict(state)
        self.head.to(core.tokens.weight.device)

    @classmethod
    def from_run(cls, core, tokenizer, directory, seed=7):
        """Import only one native head and its centering vector, starting cold."""
        with torch.random.fork_rng(devices=[]):
            trained = OnlineAssociation.from_run(Path(directory), seed)
        return cls(core, tokenizer, trained.state_dict())

    def state_dict(self):
        """Snapshot the head, center and two feedback scalars, excluding the core."""
        return {k: v.clone() for k, v in self.head.state_dict().items()}

    @torch.no_grad()
    def reset(self):
        self.head.evidence.zero_()
        self.head.precision.fill_(.01)

    def feedback(self, guess, reward):
        """Use the reward for the side actually selected, even if delivered later."""
        if not isinstance(guess, ReportChoice) or not -1 <= guess.score <= 1:
            raise ValueError("Expected a report choice")
        self.head.feedback(guess.score, guess.choice, float(reward))

    def read(self, question, first, second):
        return self.read_many([(question, first, second)])[0]

    @torch.inference_mode()
    def read_many(self, rows):
        """Score one small batch of triples under the same reliability estimate.

        Use the training speech format, including the leading space and
        bfloat16 feature rounding. Only the native token states are needed.
        """
        rows = list(rows)
        if not rows or any(not isinstance(row, (list, tuple)) or len(row) != 3 or
                           any(not isinstance(s, str) or not s.strip() for s in row)
                           for row in rows):
            raise ValueError("Expected triples of nonempty question and report texts")
        core, tok = self.core, self.tokenizer
        if core.training or self.head.center.device != core.tokens.weight.device:
            raise ValueError("Use the active regional core in evaluation mode")
        texts, refs = index({"reports": rows})
        bos, pad = tok.token_to_id("<bos>"), tok.token_to_id("<pad>")
        if bos is None or pad is None or bos == pad:
            raise ValueError("Reading requires distinct BOS and padding tokens")
        encoded = tok.encode_batch([" " + text for text in texts], add_special_tokens=False)
        if any(not item.ids or pad in item.ids for item in encoded):
            raise ValueError("Empty or padded report text")
        tokens = [torch.tensor([bos, *item.ids]) for item in encoded]
        ids = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=pad)
        ids = ids.to(self.head.center.device)
        event = torch.full(ids.shape[:1], Event.SPEECH, device=ids.device)
        valid = ids.ne(pad)
        with _precision(ids.device):
            step = core.observe(ids, event, core.initial_state(len(ids)), valid=valid,
                                handoff="direct", update_memory=False)
        hidden = step.hidden[:, 1:].to(torch.bfloat16)
        choices, scores = self.head(hidden, valid[:, 1:], refs["reports"].to(ids.device))
        calibrated = bool(self.head.evidence != 0)
        return [ReportChoice(c, s, calibrated) for c, s in
                zip(choices.tolist(), scores.tolist(), strict=True)]
