"""Persist the regional writer's speech snapshots using only observed text as a cue."""
from copy import copy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import torch
from torch.nn import functional as F

from .custom import Event, REGIONS
from .language import _precision
from .plastic_hierarchy import Outcome, SITES, decide, with_weights
from .skill_library import SkillLibrary


KINDS = ("memory", "skill")
MATCH = .8


def _digest(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _skill_cue(cue):
    # Match a portable skill by broad context. The immediate suffix is valuable
    # for specific memories but used to dominate the shared skill address.
    context, _ = cue.chunk(2)
    return torch.cat((F.normalize(context, dim=0), torch.zeros_like(context)))


def _neighborhood(cues):
    """Largest local support centroid for which every member can retrieve it.

    Each observed prompt serves as an anchor. Consider its nearest neighbors
    in increasing order of distance. Cohesion and then anchor order break ties.
    No verification scores, sample sources or later probes enter this search.
    """
    points = torch.stack([_skill_cue(c) for c in cues]).cpu().double()
    order = (points @ points.T).argsort(descending=True, stable=True)
    best, center = (-1, -1.), None
    for row in order:
        local = points[row]
        centers = F.normalize(local.cumsum(0), dim=1)
        scores = (centers @ local.T).tril()
        minima = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), 1.).amin(1)
        eligible = torch.where(minima >= MATCH)[0]
        if len(eligible):
            i = int(eligible[-1])
            quality = (i+1, float(minima[i]))
            if quality > best:
                best, center = quality, centers[i]
    if center is None:
        return torch.zeros_like(cues[0]), 0
    return center, best[0]


def _wrong(weights):
    """A signed cyclic permutation keeps each matrix's norm and singular values."""
    return torch.cat((weights[..., 1:], -weights[..., :1]), -1)


class SpeechSkills:
    """One checkpoint and projection layout. The library stores no text or task IDs."""

    def __init__(self, system, space, source=None, *, verifier=None):
        if not isinstance(space, str) or not space.strip():
            raise ValueError("Supply the identity of the frozen speech checkpoint")
        if system.model.training or any(p.requires_grad for p in system.model.parameters()):
            raise ValueError("Use a frozen regional checkpoint")
        self.system = system
        self.verifier = verifier
        bridge = system.bridge
        self.space = "/".join(("speech-1", space, str(system.vocabulary), str(system.layer),
                               _digest(bridge.input_basis), _digest(bridge.output_basis)))
        self.library = (SkillLibrary(self.space) if source is None
                        else SkillLibrary.load(source, self.space))

    @torch.no_grad()
    def cue(self, prefix):
        """Summarize an observed prefix including its leading BOS. No predicted token."""
        if (prefix.ndim != 1 or prefix.dtype != torch.long or len(prefix) < 2
                or prefix.min() < 0 or prefix.max() >= self.system.vocabulary):
            raise ValueError("Expected BOS and observed token IDs")
        embedding = self.system.model.tokens.weight
        words = F.normalize(embedding[prefix[1:].to(embedding.device)].float(), dim=-1)
        # A second pool keeps word order visible even for the same bag of tokens.
        recent = words[-min(4, len(words)):].mean(0)
        return F.normalize(torch.cat((words.mean(0), recent)), dim=0)

    @staticmethod
    def _mask(matrix, kind):
        if matrix.ndim != 3 or len(matrix) != len(REGIONS):
            raise ValueError("Expected one set of six regional matrices")
        return matrix * matrix.new_tensor([r in SITES[kind] for r in REGIONS])[:, None, None]

    def _retrieve(self, library, cue):
        weights = self.system.empty(1).slow
        hits = {}
        for kind in KINDS:
            entry = library.recall(kind, cue if kind == "memory" else _skill_cue(cue),
                                   threshold=MATCH)
            if entry is None:
                continue
            if entry.weights.shape != weights.shape:
                raise ValueError("Incompatible speech weights")
            weights = weights + self._mask(entry.weights.to(weights), kind)
            hits[kind] = dict(name=entry.name, version=entry.version)
        return weights, hits

    @torch.no_grad()
    def recall(self, prefix):
        """Return ready-to-use fast/slow weights with fresh strategy and traces."""
        weights, hits = self._retrieve(self.library, self.cue(prefix))
        return with_weights(self.system.empty(1), weights), hits

    @torch.no_grad()
    def _scores(self, prompts, weights, batch):
        """Use the whole vocabulary and a new model state for every prefix."""
        from .continual_language import _replay, _signals
        predictions = []
        model = self.system.model
        cache = getattr(self, "_prefixes", {})
        for i in range(0, len(prompts), batch):
            x = prompts[i:i+batch]
            memory = replace(self.system.empty(len(x)), fast=torch.cat(weights[i:i+batch]))
            # All candidates edit only the last block. Cache the earlier frozen
            # blocks for this one panel, then replay every arm identically.
            if i not in cache:
                def capture(_, args):
                    cache[i] = args[0].detach()
                handle = model.blocks[-1].register_forward_pre_hook(capture)
                try:
                    event = torch.full((len(x),), Event.SPEECH, device=x.device)
                    with _precision(x.device):
                        model.observe(x, event, model.initial_state(len(x)),
                                      handoff="direct", update_memory=False)
                finally:
                    handle.remove()
            logits, hidden = _replay(self.system, cache[i], memory, last_only=True,
                                     with_hidden=True)
            logits = logits[:, 0]
            log_probs = logits.log_softmax(-1)
            top = logits.argmax(-1)
            if self.verifier is None:
                confidence = log_probs.amax(1).exp()
            else:
                # After a reset the fast and slow reads are identical. Counts
                # include only observed words. The final token is still hidden.
                counts = torch.zeros_like(logits)
                counts.scatter_add_(1, x[:, 1:], torch.ones_like(x[:, 1:], dtype=logits.dtype))
                signals, _ = _signals(logits, logits, counts)
                regions = hidden.reshape(len(x), len(REGIONS), 4, -1).mean(-1).flatten(1)
                forecast = self.verifier.predict(self.verifier.initial(len(x)), signals,
                                                 regions, speech=True)
                confidence = forecast.confidence[:, 0, 0]
            if not log_probs.isfinite().all() or not confidence.isfinite().all():
                raise FloatingPointError("Invalid speech check")
            predictions.extend(zip(top.tolist(), confidence.tolist(), log_probs.cpu(), strict=True))
        return predictions

    @torch.no_grad()
    def promote(self, slow, support, transfer, retention, *, batch=8):
        """Assess a memory for the last lesson and a shared skill for all lessons.

        The writer has already received the true next tokens for support only.
        Each document contributes one final-token question, fixed before scoring.
        The two challenge panels are never given to the writer. Failed promotion
        leaves both the online matrices and any earlier library entries intact.
        """
        trial = copy(self)
        trial._prefixes = {}  # Only this call's checks share unedited hidden activations.
        reports = trial._compare(slow, support, transfer, retention, batch)
        self.library = trial.library
        return reports

    def _compare(self, slow, support, transfer, retention, batch):
        if (slow.shape != self.system.empty(1).slow.shape or not slow.isfinite().all()
                or any(x.ndim != 2 or not len(x) or x.size(1) < 3 or x.dtype != torch.long
                       for x in (support, transfer, retention)) or batch < 1):
            raise ValueError("Need a finite speech snapshot and three nonempty panels")
        all_rows = torch.cat((support, transfer, retention))
        prompts = all_rows[:, :-1]
        ids = [_digest(x) for x in prompts]
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated prefix in promotion checks")
        cues = [self.cue(x) for x in prompts]
        learned = set(ids[:len(support)])
        groups = (["recall"]*len(support) + ["transfer"]*len(transfer)
                  + ["retention"]*len(retention))
        targets = all_rows[:, -1].tolist()
        if min(targets) < 0 or max(targets) >= self.system.vocabulary:
            raise ValueError("Invalid promotion targets")
        prior = [self._retrieve(self.library, key)[0] for key in cues]
        baseline = self._scores(prompts, prior, batch)
        reports = {}
        for kind in KINDS:
            key, members = ((cues[len(support)-1], 1) if kind == "memory"
                            else _neighborhood(cues[:len(support)]))
            proposal = self._mask(slow, kind)
            name = _digest(key)
            branch = self.library.clone()
            if not proposal.count_nonzero() or not key.count_nonzero():
                reports[kind] = dict(approved=False, reasons=["empty proposal"])
                continue
            version = branch.store(kind, name, key, proposal)
            # Use identical prefixes in all three branches. A miss can make a
            # useful edit invisible, so measure it separately from write quality.
            choices = [self._retrieve(branch, cue) for cue in cues]
            selected = [w for w, _ in choices]
            other = [w - self._mask(w, kind) for w in prior]
            wrong = _wrong(proposal)
            after = self._scores(prompts, selected, batch)
            forced = self._scores(prompts, [w+proposal for w in other], batch)
            scrambled = self._scores(prompts, [w+wrong for w in other], batch)
            tested = [i for i,g in enumerate(groups)
                      if kind != "memory" or g != "recall" or i == len(support)-1]

            def outcomes(scores):
                return [Outcome(ids[i], groups[i], baseline[i][0] == targets[i],
                                scores[i][0] == targets[i], scores[i][1]) for i in tested]

            def summary(scores):
                checks = outcomes(scores)
                report = {}
                for group in ("recall", "transfer", "retention"):
                    tests = [o for o in checks if o.group == group]
                    row = dict(questions=len(tests), before=sum(o.before for o in tests),
                               after=sum(o.after for o in tests),
                               confidence=sum(o.probability for o in tests)/len(tests))
                    if len(scores[0]) > 2:
                        # The scorer only receives inputs. Evaluate the log
                        # probability of each withheld token after its forecast.
                        row["nll_gain"] = sum(float(scores[i][2][targets[i]] -
                                                    baseline[i][2][targets[i]])
                                              for i in tested if groups[i] == group)/len(tests)
                    report[group] = row
                return report

            # Promotion uses real retrieval for benefits. For retention the
            # candidate must withstand activation even on unrelated prompts.
            decision = [forced[i] if g == "retention" else after[i] for i,g in enumerate(groups)]
            verdict = decide(kind, learned, outcomes(decision))
            benefit = "recall" if kind == "memory" else "transfer"
            active_gain = any(groups[i] == benefit and hits.get(kind, {}).get("name") == name
                              and after[i][0] == targets[i] and baseline[i][0] != targets[i]
                              for i, (_, hits) in enumerate(choices))
            if verdict.approved and not active_gain:
                verdict = replace(verdict, approved=False, reasons=("no gain from actual retrieval",))
            hits = {g:sum(h.get(kind, {}).get("name")==name for i,(_,h) in enumerate(choices)
                          if groups[i] == g) for g in ("recall", "transfer", "retention")}
            reports[kind] = dict(approved=verdict.approved, reasons=list(verdict.reasons),
                                 version=version if verdict.approved else None,
                                 confidence_source="neural" if self.verifier is not None else "raw",
                                 wrong_control="signed cyclic input permutation",
                                 cue_members=members, retrieved_by_group=hits,
                                 retrieved=hits["recall"] + hits["transfer"],
                                 checks=summary(after), forced=summary(forced), wrong=summary(scrambled))
            if verdict.approved:
                self.library, prior, baseline = branch, selected, after
        return reports

    @torch.no_grad()
    def examine(self, rows, *, batch=8):
        """Final-token exam on new documents. Expose only the prefix to recall."""
        prompts = rows[:, :-1]
        cases = [self.recall(prefix) for prefix in prompts]
        weights = [memory.fast for memory, _ in cases]
        base = self._scores(prompts, [torch.zeros_like(w) for w in weights], batch)
        recalled = self._scores(prompts, weights, batch)
        targets = rows[:, -1].tolist()
        return dict(questions=len(rows), hits={k:sum(k in h for _, h in cases) for k in KINDS},
                    base_correct=sum(p[0] == t for p,t in zip(base, targets, strict=True)),
                    recalled_correct=sum(p[0] == t for p,t in zip(recalled, targets, strict=True)),
                    weight_sha256=_digest(torch.stack(weights)))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.library.save(path)
