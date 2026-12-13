"""Train a common language path and a rotating set of regional groups."""

import torch
from torch import nn
from torch.nn import functional as F
from .custom import CustomSerena
from .plasticity import GroupBudget, Replay


class LanguageUpdate:
    def __init__(self, model, lr, *, groups=4, interval=8, sleep_every=64,
                 lookahead=False, seed=7, packed=True, token_limit=192, vocabulary=None,
                 fused_scan=False, fused_adam=False, event_length=0, event_bank=None):
        from .language import _trainable, _transition
        self.model = model
        self.regional = isinstance(model, CustomSerena)
        if event_length < 0 or (event_length and not self.regional):
            raise ValueError("Consecutive events require a regional model and positive event length")
        if event_bank is not None and not event_length:
            raise ValueError("An event bank requires a positive event length")
        self.event_length = event_length
        self.event_bank = event_bank
        self.writer = None
        self.shared = {}
        self.params = {}
        self.device = model.tokens.weight.device
        self.token_limit = token_limit if self.regional and self.device.type == 'cuda' else 0
        for name, p in model.named_parameters():
            enabled = _trainable(name)
            p.requires_grad_(enabled and (bool(event_length) or not _transition(name)))
            if p.requires_grad:
                p.data = p.data.float()
            if enabled:
                self.params[name] = p
        self.language_params = {k: p for k, p in self.params.items() if p.requires_grad}
        self.event_totals = torch.zeros(2, device=self.device, dtype=torch.float64)
        self.gradient_steps = {}
        self.event_updates = 0
        if self.regional and packed and self.device.type == 'cuda':
            torch.cuda.empty_cache()
            model.enable_batched()
            torch.cuda.empty_cache()
        self.fused_scan = False
        if self.regional:
            for block in model.blocks:
                block.fused_scan = bool(fused_scan and block.batched and block.parallel_glu is not None)
                self.fused_scan |= block.fused_scan
        self.budget = GroupBudget(model, groups, lr, interval) if groups and self.regional else None
        self.replay = Replay(seed, interval=sleep_every) if self.budget and sleep_every else None
        self.head = None
        self.active_tokens = None
        self.optimized = list(self.language_params.values())
        if self.regional and vocabulary is not None:
            full = self.params["tokens.weight"]
            if not 0 < vocabulary <= full.size(0):
                raise ValueError("Invalid active vocabulary size")
            if vocabulary < full.size(0):
                # The tied embedding and readout use the same trainable prefix.
                # The full checkpoint owns its storage. Inactive rows stay unchanged.
                self.active_tokens = nn.Embedding.from_pretrained(full.detach()[:vocabulary], freeze=False)
                self.optimized = [self.active_tokens.weight if p is full else p for p in self.optimized]
        if lookahead and self.regional:
            # A training-only second prediction head. Never used to supply inputs.
            d = model.config.width
            self.head = nn.Sequential(nn.Linear(d, d // 6, bias=False), nn.SiLU(),
                                      nn.Linear(d // 6, d, bias=False)).to(self.device)
            self.optimized.extend(self.head.parameters())
        self.fused_adam = bool(fused_adam and self.regional and self.device.type == "cuda")
        self.optimizer = torch.optim.AdamW(self.optimized, lr=lr, foreach=False, fused=self.fused_adam)
        self.counts = {}
        self.opportunities = {}
        self.revisions = None
        self.steps = 0
        self.tokens = 0
        self.extra_targets = 0
        self.last_losses = {}

    def share_writer(self, writer):
        """Keep one optimizer and one copy of the writer's transition weights."""
        if not self.event_length or self.model is not writer.model:
            raise ValueError("The writer must belong to this consecutive language learner")
        self.writer = writer
        self.shared = {k: p for k, p in writer.parameters.items()
                       if k.startswith(("core_to_subconscious.", "consolidate."))}

    def event_report(self):
        error, transitions = self.event_totals.tolist()
        metric = "mean_cosine_error" if self.event_bank is None else "mean_contrastive_loss"
        return {"event_length": self.event_length, "updates": self.event_updates,
                "transitions": int(transitions), metric: error / max(1, transitions),
                "nonzero_gradient_updates": {k: int(v) for k, v in self.gradient_steps.items()},
                "shared_writer_parameters": sum(p.numel() for p in self.shared.values())}

    def event_progress(self):
        report = self.event_report()
        score = (f"latent error {report['mean_cosine_error']:.4f}" if self.event_bank is None
                 else f"contrastive loss {report['mean_contrastive_loss']:.4f}")
        return (f" | transitions {report['transitions']} | {score}"
                f" | gradients {report['nonzero_gradient_updates']}")

    def _record_gradients(self):
        with torch.no_grad():
            for name, p in (self.language_params | self.shared).items():
                if name in ("reconsider.weight_hh", "predictor.2.weight", "prediction_input.weight",
                            "context_input.weight", "core_to_subconscious.weight", "consolidate.weight_ih"):
                    hit = (p.grad != 0).any().long() if p.grad is not None else self.event_totals.new_zeros((), dtype=torch.long)
                    self.gradient_steps[name] = self.gradient_steps.get(name, 0) + hit

    def trainable(self, enabled):
        for p in self.language_params.values():
            p.requires_grad_(enabled)
        if self.active_tokens is not None:
            self.active_tokens.requires_grad_(enabled)
        if self.budget:
            self.budget.activate(enabled)

    def update(self, inputs, targets, vocab, pad, task="story"):
        if self.active_tokens is not None and self.active_tokens.num_embeddings != vocab:
            raise ValueError("Vocabulary changed during training")
        full = self.model.tokens
        try:
            if self.active_tokens is not None:
                self.model.tokens = self.active_tokens
            return self._update(inputs, targets, vocab, pad, task)
        finally:
            if self.active_tokens is not None:
                self.model.tokens = full
            for p in self.shared.values():
                p.requires_grad_(False)

    def _update(self, inputs, targets, vocab, pad, task):
        from .language import _logits, _precision
        self.optimizer.zero_grad(set_to_none=True)
        if self.budget:
            self.budget.prepare()
        total = int(targets.ne(pad).sum())
        if not total:
            raise ValueError("No supervised positions in this batch")
        sequence = bool(self.event_length and inputs.size(1) > self.event_length
                        and task in ("dialogue", "story"))
        if sequence and self.writer:
            self.writer.optimizer.zero_grad(set_to_none=True)
            for p in self.shared.values():
                p.requires_grad_(True)
        self.tokens += total
        chunk = max(1, self.token_limit // inputs.size(1)) if self.token_limit else len(inputs)
        errors = []
        for x, y in zip(inputs.split(chunk), targets.split(chunk)):
            valid = x.ne(pad)
            with _precision(self.device):
                if sequence:
                    from .events import event_objective
                    logits, review, stream = event_objective(
                        self.model, x, y, vocab, pad, self.event_length, event_bank=self.event_bank,
                        domain="stories" if task == "story" else "dialogue")
                    regulation, activity, trace = stream.regulation, stream.activity, stream.reasoning
                    self.event_totals += torch.stack((stream.prediction_error.detach(), stream.transitions))
                    review = review + 0.05 * stream.prediction_error / stream.transitions.clamp_min(1)
                    del stream
                else:
                    logits, regulation, activity, review, trace = _logits(
                        self.model, x, vocab, valid=valid, targets=y, pad=pad)
                nll = F.cross_entropy(logits.transpose(1, 2), y, ignore_index=pad, reduction="none")
                weight = y.ne(pad).sum() / total
                objective = nll.sum() / total + weight * (0.02 * regulation + review)
                if self.head is not None and task in ("story", "dialogue") and x.size(1) > 1:
                    # The initial draft at t is causal. Score the target at t+2.
                    prediction = self.head(trace.drafts[0][:, :-1])
                    second = self.model.speech_logits(prediction, vocab).float()
                    objective = objective + 0.15 * F.cross_entropy(
                        second.transpose(1, 2), y[:, 1:], ignore_index=pad, reduction="sum") / total
                    self.extra_targets += int((y[:, 1:] != pad).sum())
                    del second, prediction
            if activity is not None:
                active = (activity.detach() > 0) & valid[..., None, None, None, None]
                self.counts[task] = self.counts.get(task, 0) + active.sum((0, 1, 3))
                self.opportunities[task] = self.opportunities.get(task, 0) + valid.sum() * activity.size(3)
                counts = torch.stack([((trace.depth == i) & y.ne(pad)).sum()
                                      for i in range(self.model.reasoner.limit + 1)])
                self.revisions = counts if self.revisions is None else self.revisions + counts
            errors.append(nll.detach().sum(1))
            objective.backward()
            del logits, trace, activity, review, nll, objective
        if sequence:
            self._record_gradients()
            self.event_updates += 1
        torch.nn.utils.clip_grad_norm_(self.optimized + list(self.shared.values()), 1., error_if_nonfinite=True)
        if sequence and self.writer:
            self.writer.optimizer.step()
            self.writer.optimizer.zero_grad(set_to_none=True)
        if self.budget:
            self.budget.commit()
        self.optimizer.step()
        self.steps += 1
        per_sample = torch.cat(errors)
        loss = float(per_sample.sum() / total)
        if self.replay:
            lengths = (targets != pad).sum(1)
            for x, y, error in zip(inputs.cpu(), targets.cpu(), (per_sample / lengths.clamp_min(1)).tolist()):
                end = int(y.ne(pad).nonzero()[-1]) + 1 if y.ne(pad).any() else 0
                if end:
                    self.replay.add(x[:end], y[:end], error, task)
            # Compare within task so a change in data mixture isn't mistaken for a plateau.
            relative = loss / max(self.last_losses.get(task, loss), 1e-6)
            self.last_losses[task] = loss
            if self.replay.due(self.steps, relative):
                self.optimizer.zero_grad(set_to_none=True)
                self.replay.consolidate(self.budget, self.steps, vocab, pad)
        return loss

    def report(self):
        result = dict(fused_scan=self.fused_scan, fused_adam=self.fused_adam,
                      optimized_parameters=sum(p.numel() for p in self.optimized),
                      active_vocabulary=self.active_tokens.num_embeddings if self.active_tokens else None,
                      supervised_tokens=self.tokens, lookahead_targets=self.extra_targets,
                      microbatch_token_limit=self.token_limit, updates=self.steps)
        if self.event_length:
            result["consecutive"] = self.event_report()
        if self.budget:
            result["plasticity"] = self.budget.stats()
        if self.replay:
            result["consolidation"] = dict(capacity=self.replay.capacity, interval=self.replay.interval,
                                           replay_and_control_tokens=self.replay.processed, events=self.replay.events)
        return result
