"""Lock fresh world predictions at each generation, without grading them."""
from contextlib import contextmanager

import torch

from .circuit_baselines import fit, predict
from .circuit_exam import local_table
from .circuit_panels import pack, panels
from .learning_curve import save_new
from .subconscious import forecast
from .world_value_exam import answer, histories


@contextmanager
def _evaluate(net):
    core = net.encoder.system.model
    modes = {m: m.training for root in (net, core) for m in root.modules()}
    try:
        net.eval()
        core.eval()
        yield
    finally:
        # Restore mixed train/eval settings, including a frozen policy head.
        for module, mode in modes.items():
            module.training = mode


def _trial(net, table, x, observations, q, *, passive=False, controls=False):
    """One stream per button. Score candidates before revealing the chosen outcome."""
    y, old, cut = observations
    rows = torch.arange(len(x), device=x.device)
    first = (old if old is not None else y)[:, :4]
    state, _ = net.observe(net.empty(len(x)), x[:, :4], first, table)
    result = {"4": answer(net.predict(state, q, table), q)}
    remaining = torch.arange(4, 20, device=x.device).expand(len(x), -1)
    choices, proceed, observed = [], [], [first]
    for t in range(4):
        if passive:
            selected = torch.full_like(rows, t+4)
        else:
            logits, gains = net.options(state, x[rows[:, None], remaining], table)
            if not (logits.isfinite().all() and gains.isfinite().all()):
                raise FloatingPointError("Nonfinite inquiry value")
            proceed.append(logits.argmax(1) != remaining.size(1))
            pick = logits[:, :-1].argmax(1)
            selected = remaining[rows, pick]
            j = torch.arange(remaining.size(1)-1, device=x.device)
            remaining = remaining.gather(1, j+(j >= pick[:, None]).long())
        value = y[rows, selected]
        if old is not None:
            value = torch.where(cut > 4+t, old[rows, selected], value)
        choices.append(selected)
        observed.append(value[:, None])
        state, _ = net.observe(state, x[rows, selected, None], value[:, None], table)
        result[str(5+t)] = answer(net.predict(state, q, table), q)
    slow = state.memory.slow.cpu()
    if passive:
        for n in (12, 16):
            state, _ = net.observe(state, x[:, n-4:n], y[:, n-4:n], table)
        result["16"] = answer(net.predict(state, q, table), q)
    else:
        # The compulsory path is scored separately. Its prefix ending at the
        # first stop is the complete history available to the elective policy.
        result["steps"] = torch.stack(proceed, 1).cumprod(1).sum(1).cpu()
        indices = torch.stack(choices, 1)
        result["choices"] = indices.cpu()
        if controls:
            a = torch.cat((x[:, :4], x[rows[:, None], indices]), 1)
            b = torch.cat(observed, 1)
            result["local"] = pack(predict(local_table(a, b), q)).short().cpu()
            for name in ("nearest", "lookup"):
                result[name] = pack(fit(name, a, b)(q)).short().cpu()
    return result, slow


class Exam:
    def __init__(self, plan, device):
        self.plan = plan
        panel = panels(device, worlds=plan["worlds"], offset=plan["offset"], variable=True)
        self.x = panel.x[:, :, :20].flatten(0, 1)
        self.q = panel.q.flatten(0, 1)
        self.cases = histories(panel, plan["offset"])

    @torch.no_grad()
    def lock(self, net, table, root, seed, arm, cycle, slow=None):
        if ((cycle == 0) != (arm == "initial") or (cycle == 0) != (slow is None)
                or not 0 <= cycle <= self.plan["cycles"]
                or (cycle and arm not in self.plan["arms"]) or seed not in self.plan["seeds"]):
            raise ValueError("Invalid generation or missing original memory")
        tag = f"responses-{seed}-{arm}-{cycle}"
        if (root/f"{tag}.safetensors").exists():
            raise FileExistsError(tag)
        endpoint = cycle in (0, self.plan["cycles"])
        names = ("clean", "noisy", "drift", "passive") if endpoint else ("clean",)
        accumulated, frozen = {}, []
        if slow is not None and len(slow) != len(self.x):
            raise ValueError("Mismatched retained memory")
        with _evaluate(net):
            for name in names:
                case = self.cases["clean" if name == "passive" else name]
                for i in range(0, len(self.x), 144):
                    s = slice(i, i+144)
                    obs = tuple(t[s] if t is not None else None for t in case)
                    q = self.q[s]
                    out, current = _trial(net, table, self.x[s], obs, q,
                                          passive=name == "passive", controls=endpoint and name == "clean")
                    if name == "clean":
                        original = current if slow is None else slow[s]
                        frozen.append(original)
                        cues = net.cues(q, table, table.new_zeros(len(q), 8))
                        out["retained"] = answer(forecast(original.to(cues), cues), q)
                    for key, value in out.items():
                        accumulated.setdefault(f"{name}/{key}", []).append(value)
        save_new(root, tag, {k:torch.cat(parts) for k, parts in accumulated.items()})
        return torch.cat(frozen)
