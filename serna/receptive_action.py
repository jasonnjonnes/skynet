"""Delayed action practice on previously observed classroom questions only.

The caller supplies the pre-feedback decision and the signed comprehension
margin. The margin is evidence about readiness to answer, not a measurement
of the consequences of all six possible actions.
"""
from copy import deepcopy
import math

import torch
from torch.nn import functional as F

from .custom import Action


def _preference(logits, utility):
    """Soft teaching preference relative to the actual decision distribution.

    These small log-odds shifts are pedagogical choices, not calibrated facts.
    A weak or negative margin favors asking or thinking. Waiting, deferring
    and investigating keep their relative odds. No sampled action is punished.
    """
    bias = torch.zeros_like(logits)
    uncertainty = 1 - utility.clamp_min(0)
    bias[:, Action.SPEAK] = .60 * utility
    bias[:, Action.ASK] = .20 * uncertainty
    bias[:, Action.REFLECT] = .15 * uncertainty
    return (logits + bias).softmax(-1)


@torch.inference_mode(False)
@torch.enable_grad()
def teach_actions(core, examples):
    """Take one sleep step using (single-question Step, utility) training pairs.

    Replay only the action calculation in CustomSerena.observe_inputs. Use
    temporary FP32 leaves so the original dtype, parameter objects, gradient
    flags and any existing gradients survive. Never run the regional model.
    """
    names = ("action_policy", "action_embedding", "monitor")
    if not examples:
        return dict(examples=0, changed=0, changed_by_head=dict.fromkeys(names, 0))
    steps, margins = zip(*examples, strict=True)
    if any(not math.isfinite(u) or not -1 <= u <= 1 for u in margins):
        raise ValueError("Expected finite comprehension margins in [-1, 1]")
    if any(s.hidden.ndim != 3 or s.hidden.shape[0] != 1 or not s.hidden.shape[1]
           or s.state.subconscious.shape != (1, core.config.subconscious_width)
           or s.action_logits.shape != (1, len(Action)) for s in steps):
        raise ValueError("Expected one action decision per classroom question")

    device = core.action_policy.weight.device
    with torch.autocast(device.type, enabled=False):
        def batch(rows):
            return torch.cat([r.detach() for r in rows], 0).to(device=device, dtype=torch.float32)

        current = batch(s.hidden[:, -1] for s in steps)
        context = batch(s.state.subconscious for s in steps)
        original = batch(s.action_logits for s in steps)
        utility = original.new_tensor(margins)
        target = _preference(original, utility)
        features = torch.cat((current, context), -1)
        heads = {k: deepcopy(getattr(core, k)).float().requires_grad_(True) for k in names}
        # Keep the derivative with respect to action embeddings only.
        predictor = {k: p.detach().float() for k, p in core.predictor.named_parameters()}

        def replay(*, contrast=False):
            actions = heads["action_embedding"].weight.expand(len(steps), -1, -1)
            signals = torch.cat((current[:, None].expand(-1, len(Action), -1), actions), -1)
            future = torch.func.functional_call(core.predictor, predictor, (signals,), strict=True)
            history = context[:, None].expand(-1, len(Action), -1)
            monitor = heads["monitor"](torch.cat((future, history), -1)).squeeze(-1)
            logits = heads["action_policy"](features) + monitor.tanh()
            # Reversed histories share their question and the same incentive
            # to ask for help. Project out that common gradient so repeated
            # practice cannot reward a universal ASK bias on every question.
            # Report actual uncentered behavior before and after the update.
            if contrast and len(steps) > 1:
                logits.register_hook(lambda grad: grad - grad.mean(0, keepdim=True))
            return F.kl_div(logits.log_softmax(-1), target, reduction="batchmean"), logits.softmax(-1)

        # The policy's fan-in differs by orders of magnitude between fixtures
        # and the full core. Limit the direct logit movement on this batch.
        policy_lr = .05 / (1 + features.abs().sum(-1).max().item())
        opt = torch.optim.Adam([
            dict(params=heads["action_policy"].parameters(), lr=policy_lr),
            dict(params=heads["action_embedding"].parameters(), lr=.001),
            dict(params=heads["monitor"].parameters(), lr=.0002),
        ], eps=1.e-6)
        loss, before = replay(contrast=True)
        if not loss.isfinite():
            raise FloatingPointError("Invalid action replay")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for h in heads.values() for p in h.parameters()],
                                       1., error_if_nonfinite=True)
        opt.step()

        with torch.no_grad():
            changed, pending = {}, []
            for name in names:
                live = getattr(core, name)
                counts = []
                for param, trial in zip(live.parameters(), heads[name].parameters(), strict=True):
                    rounded = trial.to(param)
                    counts.append((param != rounded).sum())
                    pending.append((param, rounded))
                    trial.copy_(rounded)
                changed[name] = int(torch.stack(counts).sum())
            # Measure the actual rounded update, including BF16 coordinates
            # too small to change. Publish only after checking all three heads.
            final_loss, after = replay()
            if not final_loss.isfinite():
                raise FloatingPointError("Invalid updated action heads")
            for param, rounded in pending:
                param.copy_(rounded)

    def probabilities(scores):
        return {a.name: float(v) for a, v in zip(Action, scores.detach().mean(0).tolist(), strict=True)}

    prior, updated = probabilities(before), probabilities(after)
    return dict(examples=len(steps), mean_utility=float(utility.mean()), changed=sum(changed.values()),
                changed_by_head=changed, loss_before=float(loss.detach()), loss_after=float(final_loss),
                speech_before=prior["SPEAK"], speech_after=updated["SPEAK"],
                probabilities_before=prior, probabilities_after=updated)
