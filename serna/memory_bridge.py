"""Opt-in recall of a completed passage through the frozen regional speech head."""
import json

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

from .custom import Event
from .language import _precision
from .span_audit import load_writer, panels, write_events
from .span_memory import LIMIT, curriculum, decode, labels, metrics, questions, unique_passages


class RecallBridge(nn.Module):
    """Bounded token-wise mixture of native hidden state and retrieved direction."""
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(4, 12), nn.SiLU(), nn.Linear(12, 1))

    def forward(self, hidden, scores, confidence, table):
        # Both directions use the same speech head. No answer mask, shortlist,
        # hand-selected facts or forced tokens, including for abstention.
        h = hidden.float()
        prob = scores.float().softmax(-1)
        direction = F.normalize(prob @ F.normalize(table.float(), dim=1), dim=-1)
        peaks = prob.topk(2, dim=-1).values
        stats = torch.stack((peaks[..., 0], peaks[..., 1], confidence,
                             F.cosine_similarity(direction, h, dim=-1)), -1)
        mix = self.gate(stats).sigmoid()
        recalled = direction * h.norm(dim=-1, keepdim=True)
        return torch.lerp(h, recalled, mix), mix


def prompts(tok, texts):
    values = tok.encode_batch(["Question: " + q + "\nAnswer:" for q in texts], add_special_tokens=False)
    return [[tok.token_to_id("<bos>")] + item.ids for item in values]


@torch.no_grad()
def native(model, rows, pad):
    device = model.tokens.weight.device
    n = len(rows)
    width = max(map(len, rows))
    x = torch.tensor([r + [pad]*(width-len(r)) for r in rows], device=device)
    with _precision(device):
        event = torch.full((n,), Event.SPEECH, device=device)
        step = model.observe(x, event, model.initial_state(n), update_memory=False,
                             handoff="direct", valid=x.ne(pad))
    return step.hidden.float()


@torch.no_grad()
def calibration(model, writer, tok):
    device = model.tokens.weight.device
    rows = curriculum(32, seed=70913)
    query = [q.question for q in rows]
    bank = write_events(writer, tok, unique_passages(rows), device)
    scores, trust = writer.read(bank, questions(tok, query, device))
    y = labels(tok, rows, device)
    # Teacher forcing is confined to calibration. The hidden at each position
    # sees only the earlier answer tokens. No validation examples enter fit.
    prefixes = prompts(tok, query)
    hs = []
    for i in range(0, len(rows), 8):
        base = prefixes[i:i+8]
        sequence = [p + ys[:-1] for p, ys in zip(base, y[i:i+8].tolist())]
        hidden = native(model, sequence, writer.pad)
        hs.extend(h[len(p)-1:len(p)-1+LIMIT] for p, h in zip(base, hidden))
    valid = y.ne(writer.pad)
    return torch.stack(hs)[valid], scores[valid], trust[:, None].expand_as(y)[valid], y[valid]


def fit_bridge(model, writer, tok):
    torch.manual_seed(44)
    h, scores, trust, y = calibration(model, writer, tok)
    bridge = RecallBridge().to(h.device)
    opt = torch.optim.AdamW(bridge.parameters(), lr=.025)
    table = model.tokens.weight[:tok.get_vocab_size()]
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        fused, _ = bridge(h, scores, trust, table)
        loss = F.cross_entropy(model.speech_logits(fused, len(table)).float(), y)
        loss.backward()
        nn.utils.clip_grad_norm_(bridge.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return bridge.eval().requires_grad_(False)


@torch.no_grad()
def generate(model, tok, bridge, texts, signals=None):
    """Greedy autoregressive generation, with only the question plus stored weights."""
    device = model.tokens.weight.device
    pad, bos, unk, eos = [tok.token_to_id(x) for x in ("<pad>", "<bos>", "<unk>", "<eos>")]
    table = model.tokens.weight[:tok.get_vocab_size()]
    prompts_in = prompts(tok, texts)
    answers, mixtures = [], []
    for i in range(0, len(texts), 12):
        rows = prompts_in[i:i+12]
        starts = list(map(len, rows))
        done = [False]*len(rows)
        for position in range(LIMIT):
            h = native(model, rows, pad)
            current = h[torch.arange(len(rows), device=device),
                        torch.tensor([len(r)-1 for r in rows], device=device)]
            if signals is not None:
                scores, conf = signals
                current, g = bridge(current, scores[i:i+len(rows), position], conf[i:i+len(rows)], table)
                mixtures.extend(v for v, finished in zip(g.flatten().tolist(), done) if not finished)
            logits = model.speech_logits(current, len(table)).float()
            logits[:, [pad, bos, unk]] = -torch.inf
            for k, token in enumerate(logits.argmax(-1).tolist()):
                if token == eos:
                    done[k] = True
                if not done[k]:
                    rows[k].append(token)
            if all(done):
                break
        answers.extend(tok.decode(row[n:]).strip() for row, n in zip(rows, starts))
    return answers, sum(mixtures)/max(1, len(mixtures))


def experiment(model, cache, tok, directory, output):
    # Seed fixed in advance. The adapter has its own bank, leaving the old
    # native writer and its state format untouched.
    device = model.tokens.weight.device
    writer = load_writer(cache, tok, device, directory, "delta-7")
    bridge = fit_bridge(model, writer, tok)
    save_file(bridge.state_dict(), output/"bridge.safetensors")
    data = panels(12, 54017)
    result = {}
    for name in ("standard", "nonce", "rephrased"):
        rows = data[name]
        text = [q.question for q in rows]
        query = questions(tok, text, device)
        mem = write_events(writer, tok, unique_passages(rows), device)
        if mem.shape != model.initial_state(len(mem)).fast_weights.shape:
            raise ValueError("Fast-weight dimensions differ")
        arms = {"correct": mem, "muted": None}
        if name == "standard":
            arms.update(shuffled=mem.roll(1, 0), empty=torch.zeros_like(mem))
            for key in ("stale", "rotated"):
                arms[key] = write_events(writer, tok, unique_passages(data[key]), device)
        result[name] = {}
        for key, matrix in arms.items():
            signals = None if matrix is None else writer.read(matrix, query)
            if key == "correct":
                result[name]["reader_only"] = metrics(rows, decode(tok, signals[0]))
            answers, strength = generate(model, tok, bridge, text, signals)
            summary = metrics(rows, answers)
            summary.update(mean_mix=strength, generated=answers)
            result[name][key] = summary
            if key in ("stale", "rotated"):
                result[name][key+"_vs_stored"] = metrics(data[key], answers)
            print(name, key, summary["exact"], summary["complete"], round(strength, 3), flush=True)
            (output/"bridge.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
