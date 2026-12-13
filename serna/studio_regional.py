"""Live regional inference. A turn is an observation, then a choice of action.

Short-term state belongs to one chat. New chats inherit consolidated matrices
and, where supported, compressed plasticity history. Replies never act as labels.
"""
from dataclasses import dataclass, replace

from safetensors.torch import load, save
import torch

from .continual_language import _signals, _speech_start
from .custom import Action, Event, REGIONS, SerenaState
from .language import _precision
from .lexical_recall import AGE, CAPACITY, PIECES, Lexicon, Readout, load_recall
from .situation import Turn
from .subconscious import Synapses
from .subconscious_bridge import capture_mixed
from .subconscious_regional import Reading, modulate_speech, speech_eligibility, speech_groups
from .verification import evidence


@dataclass
class ChatState:
    native: SerenaState
    memory: Synapses
    monitor: torch.Tensor
    counts: torch.Tensor
    words: torch.Tensor | None = None

    def tensors(self):
        return {**{"native." + k: v for k, v in vars(self.native).items()},
                **{"writer." + k: v for k, v in vars(self.memory).items()},
                "monitor": self.monitor, "counts": self.counts,
                **({"words": self.words} if self.words is not None else {})}


def _pack(tensors):
    data = {name: value.detach().to("cpu", copy=True).contiguous() for name, value in tensors.items()}
    if not all(t.isfinite().all() for t in data.values()):
        raise FloatingPointError("Invalid regional chat state")
    return save(data)


def _restore(blob, targets):
    data = load(blob)
    if targets.keys() != data.keys():
        raise ValueError("Incompatible regional chat state")
    for name, target in targets.items():
        actual = data[name]
        # CUDA autocast leaves the GRU output in bfloat16 even when the
        # checkpoint embedding and its blank state are float32. Widen this
        # one field losslessly, including snapshots written by earlier builds.
        if (name=="native.subconscious" and actual.dtype==torch.bfloat16
                and target.dtype==torch.float32):
            actual = actual.float()
        if actual.shape != target.shape or actual.dtype != target.dtype or not actual.isfinite().all():
            raise ValueError(f"Invalid chat tensor {name}")
        target.copy_(actual)


class RegionalChat:
    def __init__(self, base, *, associative=True, recall=None):
        self.associative = associative
        self.identity = base.identity
        self.model = base.core
        self.system = base.system
        if self.system.optimizer is not base.net.writer:
            raise ValueError("Chat requires Serena's shared writer")
        self.verifier = base.net.verifier
        self.skills = base.speech
        self.tokenizer = base.tokenizer
        self.device = self.model.tokens.weight.device
        if self.system.layer != len(self.model.blocks) - 1 or self.system.model is not self.model:
            raise ValueError("Chat verification needs the base model's final regional block")
        self.bos = self.tokenizer.token_to_id("<bos>")
        self.eos = self.tokenizer.token_to_id("<eos>")
        self.blocked = [self.tokenizer.token_to_id(t) for t in ("<bos>", "<pad>", "<unk>")]
        self.recall = load_recall(recall,base) if recall is not None else None
        self.lexicon = Lexicon(self.tokenizer,self.system.vocabulary) if self.recall is not None else None

    def _blank(self, memory):
        words = (torch.zeros(CAPACITY,PIECES+1,dtype=torch.long,device=self.device)
                 if self.recall is not None else None)
        return ChatState(self.model.initial_state(1), memory, self.verifier.initial(1),
                         torch.zeros(1, self.system.vocabulary, device=self.device), words)

    @torch.no_grad()
    def readout(self, state):
        if self.recall is None:
            return None
        table = self.model.tokens.weight[:self.system.vocabulary]
        with torch.autocast(device_type=self.device.type,enabled=False):
            scores = self.recall(table,state.words[None])[0]
        return Readout(state.words,scores,self.eos)

    def empty(self):
        return self._blank(_speech_start(self.system))

    def snapshot(self, state):
        return _pack(state.tensors())

    def restore(self, blob):
        state = self._blank(self.system.empty(1))
        _restore(blob, state.tensors())
        if state.words is not None:
            age, ids = state.words[:,0],state.words[:,1:]
            if ((age<0).any() or (age>AGE).any() or (ids<0).any()
                    or (ids>=self.system.vocabulary).any()
                    or any((ids==t).any() for t in (*self.blocked,self.eos) if t!=0)):
                raise ValueError("Invalid short-term lexical memory")
        return state

    def consolidated(self, state):
        if hasattr(self.system.optimizer, "carry"):
            durable = self.system.optimizer.carry(state.memory)
            return _pack({"slow": durable.slow, "strategy": durable.strategy,
                          "protection": durable.protection})
        return _pack({"slow": state.memory.slow})

    def resume(self, state, blob):
        fresh = state is None
        if fresh:
            state = self._blank(self.system.empty(1))
        prior = state.memory
        slow = torch.empty_like(prior.slow)
        history = {}
        if hasattr(self.system.optimizer, "carry"):
            history = {name: torch.empty_like(getattr(prior, name))
                       for name in ("strategy", "protection")}
        _restore(blob, {"slow": slow, **history})
        if history and not fresh:
            # Preserve the running chat's full state when reading back its own
            # compressed record. Only merge coordinates advanced elsewhere.
            own = self.system.optimizer.carry(prior)
            history = {name: torch.where(value == getattr(own, name), getattr(prior, name), value)
                       for name, value in history.items()}
        # A parallel chat may have advanced the durable weights in the meantime.
        state.memory = replace(prior, fast=prior.fast + (slow - prior.slow), slow=slow, **history)
        return state

    def _replay(self, inputs, previous, weights):
        """Compare final-block alternatives with the actual incoming recurrent state."""
        n = len(weights) // len(REGIONS)
        model = self.model
        with _precision(self.device):
            edits = self.system.edits(replace(self.system.empty(1), fast=weights))
            hidden, *_ = model.blocks[-1](
                inputs.expand(n, -1, -1), previous.recurrence[-1].expand(n, -1),
                previous.plasticity.expand(n, -1, -1), edits[self.system.layer], None, True, None,
                pathways=previous.pathways.expand(n, -1, -1) if model.group_paths else None,
            )
            hidden, _ = model.reasoner(model.final_norm(hidden))
            return model.speech_logits(hidden, self.system.vocabulary).float()

    def _observe(self, state, inputs, targets, recalled):
        """Forecast a causal window and learn from the actual next tokens only."""
        event = torch.full((1,), Event.SPEECH, device=self.device)
        memory = state.memory
        active = replace(memory, fast=memory.fast + recalled)
        captured = []
        hook = self.model.blocks[-1].register_forward_pre_hook(
            lambda _, args: captured.append(args[0].detach()))
        try:
            with _precision(self.device):
                step, mixed = capture_mixed(self.model, inputs[None], event, state.native,
                                            layer=self.system.layer, core_edits=self.system.edits(active))
                logits = self.model.speech_logits(step.hidden, self.system.vocabulary).float()
                cues = self.system.bridge.features(mixed).float()
        finally:
            hook.remove()
        slow = self._replay(captured[0], state.native, memory.slow + recalled)
        feedback = []
        groups = speech_groups(self.system, step)
        for i, token in enumerate(targets):
            reading = Reading(cues[:, i], step.hidden[:, i].float(), logits[:, i],
                              groups=None if groups is None else groups[:, i])
            signals, predicted = _signals(reading.logits, slow[:, i], state.counts)
            regions = reading.hidden.reshape(1, len(REGIONS), 4, -1).mean(-1).flatten(1)
            forecast = self.verifier.predict(state.monitor, signals, regions, speech=True)
            tag = speech_eligibility(self.system, reading)
            commit = (i + 1) % 4 == 0 or i + 1 == len(targets)
            candidate, decision = self.system.learn(memory, reading, token[None], consolidate=commit)
            matrices = torch.cat([w + recalled for w in
                                  (memory.fast, candidate.fast, memory.slow, candidate.slow)])
            scores = self._replay(captured[0][:, :i + 1], state.native, matrices)
            logs = scores[:, -1].log_softmax(-1).gather(1, token.expand(4, 1))
            facts = evidence(memory, candidate, *logs.split(1), variable=True)
            correct = predicted.eq(token).float()[:, None]
            result = self.verifier.assess(state.monitor, forecast, correct, regions, facts,
                                          writer_gain=decision.expected_gain.mean().reshape(1))
            state.monitor = result.hidden
            feedback.append(result.error.reshape(1))
            state.counts.scatter_add_(1, token.reshape(1, 1), torch.ones_like(predicted, dtype=torch.float))
            memory = modulate_speech(self.system.optimizer, memory, candidate, result.rates,
                                     result.error, decision=decision, commit=commit, trace=tag)
        state.memory = memory
        state.native = self.model.event_feedback(state.native, step, torch.stack(feedback, 1))

    @torch.no_grad()
    def _listen(self, message, cache, *, record=None):
        ids = self.tokenizer.encode(message, add_special_tokens=False).ids
        if not ids or min(ids) < 0 or max(ids) >= self.system.vocabulary:
            raise ValueError("Message is outside Serena's vocabulary")
        row = torch.tensor([self.bos, *ids], dtype=torch.long, device=self.device)
        state = cache if cache is not None else self.empty()
        # Bound the cost of causal counterfactual replay. Retrieval sees only
        # the previously observed prefix, never the tokens about to be scored.
        for start in range(0, len(ids), 16):
            end = min(start + 16, len(ids))
            recalled = (self.skills.recall(row[:start + 1])[0].fast if start
                        else torch.zeros_like(state.memory.fast))
            self._observe(state, row[start:end], row[start + 1:end + 1], recalled)
        recalled, _ = self.skills.recall(row)
        edits = self.system.edits(replace(state.memory, fast=state.memory.fast + recalled.fast))
        with _precision(self.device):
            turn = Turn(self.model, row[1:], state.native) if self.associative else None
            step = self.model.observe(row[-1:].view(1, 1), row.new_full((1,), Event.MESSAGE),
                                      state.native, core_edits=edits, update_memory=turn is None,
                                      turn=turn)
        if turn is not None:
            step = turn.commit(step)
            if record is not None:
                record.append(turn)
        if self.lexicon is not None:
            state.words = self.lexicon.advance(state.words,message)
            self.lexicon.cache.clear()
        state.native = step.state
        return step, state, edits

    def listen(self, message, cache=None, *, record=None):
        """Observe exactly as in Studio, stopping before autonomous output."""
        step, state, _ = self._listen(message, cache, record=record)
        return step, state

    @torch.no_grad()
    def complete(self, message, cache, *, max_tokens):
        step, state, edits = self._listen(message, cache)
        return self.respond(step,state,edits,max_tokens=max_tokens)

    @torch.no_grad()
    def respond(self, step, state, edits, *, max_tokens, probe=False, use_recall=True):
        """Continue an observed turn. Only a diagnostic probe bypasses the action."""
        distribution = self.readout(state) if use_recall else None
        last = torch.zeros((1,), device=self.device, dtype=torch.long)

        def advance(token, event):
            step = self.model.observe(token.reshape(1, 1), torch.full((1,), event, device=self.device),
                                      state.native, core_edits=edits, update_memory=event == Event.MESSAGE)
            state.native = step.state
            return step

        generated = []
        with _precision(self.device):
            if not probe and int(step.action) == Action.REFLECT:
                step = advance(last, Event.TICK)
            if probe or int(step.action) in (Action.SPEAK, Action.ASK):
                for _ in range(max_tokens):
                    scores = self.model.speech_logits(step.hidden[:, -1], self.system.vocabulary).float()
                    scores[:, self.blocked] = -torch.inf
                    if distribution is not None:
                        scores = distribution.log_probs(scores)
                    token = scores.argmax(-1)
                    if int(token) == self.eos:
                        break
                    if distribution is not None:
                        distribution.advance(token)
                    generated.append(int(token))
                    step = advance(token, Event.SPEECH)
        reply = self.tokenizer.decode(generated, skip_special_tokens=True).strip() if generated else ""
        return reply, state
