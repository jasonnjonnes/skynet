"""Online, feedback-only memory selection for matched pairs of reports."""
from itertools import combinations
import re

from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from .context_policy import contrast, interaction, projection, select
from .context_trial import LENGTH, STREAMS, TRAIN, get, save_new
from .span_memory import load_source
from .transfer_memory import words


def focus(query, text):
    # Deliberate inductive bias. Match the queried word, with no lamp,
    # polarity, color list, or negation vocabulary built into the reader.
    return " ".join(s for s in re.split(r"[.!?]+", text) if query in words(s))


def lexical_pairs(text):
    return [tuple(sorted(p)) for p in combinations(words(text), 2)]


def windows(query, text):
    # Query-relative windows in a single sentence. No grammatical boundaries
    # beyond punctuation. Pool both sides, and each direction independently.
    for clause in re.split(r"[.!?]+", text):
        tokens = words(clause)
        for i, word in enumerate(tokens):
            if word != query:
                continue
            for radius in (4, 8):
                left, right = tokens[max(0,i-radius):i], tokens[i+1:i+1+radius]
                for group in (left, right, left+right):
                    yield group


def local_pairs(query, text, vocab):
    result = [pair_counts(group, vocab) for group in windows(query, text)]
    return torch.stack(result).flatten() if result else torch.zeros(len(vocab)*6)


def pair_counts(tokens, vocab):
    pos = {term:i for i,term in enumerate(vocab)}
    values = torch.zeros(len(vocab))
    for pair in combinations(tokens, 2):
        j = pos.get(tuple(sorted(pair)))
        if j is not None:
            values[j] += 1
    return values


def features(rows, table, random_table, tok, vocab):
    entries = [(q,t) for q,a,b in rows for t in (a,b)]
    selected = [focus(q,t) for q,t in entries]

    def difference(values):
        return contrast(torch.stack(values).reshape(8,2,-1))

    return {
        "bag":difference([torch.tensor([words(t).count(w) for w in vocab[0]], dtype=torch.float32)
                          for _,t in entries]),
        "unfocused":difference([interaction(t, tok, table) for _,t in entries]),
        "pairs":difference([pair_counts(words(t), vocab[1]) for t in selected]),
        "window":difference([local_pairs(q,t,vocab[1]) for q,t in entries]),
        "focused":difference([interaction(t, tok, table) for t in selected]),
        "random":difference([interaction(t, tok, random_table) for t in selected]),
    }


def combined_features(rows, arms, table, random_table, tok):
    """Prespecified second test. Keep local and whole sentence signals separate."""
    def join(full, local):
        return F.normalize(torch.cat((full, local), dim=1), dim=1)

    def projected(vectors):
        cache = {"":torch.zeros(vectors.size(1))}
        items = []
        for query, a, b in rows:
            for text in (a,b):
                chunks = []
                for group in windows(query, text):
                    line = " ".join(group)
                    if line not in cache:
                        cache[line] = interaction(line, tok, vectors)
                    chunks.append(cache[line])
                if len(chunks) != 6:
                    raise ValueError("Expected exactly one occurrence of the query word")
                items.append(torch.cat(chunks))
        return contrast(torch.stack(items).view(8,2,-1))

    arms["combined"] = join(arms["pairs"], arms["window"])
    arms["projected"] = join(arms["focused"], projected(table))
    arms["noise"] = join(arms["random"], projected(random_table))
    arms["shuffled"] = arms["combined"]


def recursive_fit(z, activity, reward, ridge=0.01):
    """Online ridge regression on activity x situation, updated after each choice.

    The low-rank solve computes a recursive least squares gain using only
    earlier features. Only the final weight matrix persists across sessions.
    """
    streams, length, width = z.shape
    w = z.new_zeros(streams, activity.size(-1), width)
    for t in range(length):
        x, a = z[:,t], activity[:,t]
        estimate = ((a[:,None] @ w).squeeze(1)*x).sum(-1)
        choice = (estimate < 0).long()
        r = reward(t, choice)
        if r.shape != choice.shape or not torch.all((r >= 0) & (r <= 1)):
            raise ValueError("Expected a scalar score per choice")
        residual = (2*r-1)*(1-2*choice) - estimate
        innovation = a[:,:,None] * x[:,None,:]
        denom = ridge + a.square().sum(-1)*x.square().sum(-1)
        if t:
            old, past = activity[:,:t], z[:,:t]
            gram = (old @ old.mT)*(past @ past.mT)
            k = (old*a[:,None]).sum(-1)*(past*x[:,None]).sum(-1)
            alpha = torch.linalg.solve(gram + ridge*torch.eye(t, device=w.device), k.unsqueeze(-1))
            innovation -= old.mT @ (past*alpha)
            denom -= (k*alpha.squeeze(-1)).sum(-1)
        w += innovation*(residual/denom)[:,None,None]
    if not torch.isfinite(w).all():
        raise ArithmeticError("Invalid practice weights")
    return w


def operate(args, training):
    phase = "practice" if training else "exam"
    origin = args.repeat_from or args.store
    inputs = origin if training else args.store
    practice = get(origin, "practice-text")["canonical"]
    corpus = [t for _,a,b in practice for t in (a,b)]
    vocab = (sorted({w for t in corpus for w in words(t)}),
             sorted({k for t in corpus for k in lexical_pairs(t)}))
    cache, tok = load_source(args.cache, "cpu")
    table = projection(cache)
    random_table = torch.randn(table.shape, generator=torch.Generator().manual_seed(27341))
    native = load_file(inputs/(phase+"-native.safetensors"))
    activities = load_file(args.source/"activity.safetensors")
    if training:
        feedback = load_file(origin/"practice.safetensors")
    else:
        saved = load_file(args.store/"policy.safetensors")
    output = {}
    for panel, rows in get(inputs, phase+"-text").items():
        arms = features(rows, table, random_table, tok, vocab)
        for source in ("native","address"):
            arms[source] = contrast(native[panel+"-"+source])
        arms["delta"] = arms["focused"]
        arms["sham"] = arms["focused"]
        if args.repeat_from:
            combined_features(rows, arms, table, random_table, tok)
        for tag, vectors in activities.items():
            seed = tag.split("-")[0]
            act = vectors.unflatten(0, (STREAMS,LENGTH))
            for mode, z in arms.items():
                key = seed+"-"+mode
                if training:
                    def chosen(t, choice):
                        r = feedback[seed][torch.arange(STREAMS),t,choice]
                        if mode in ("sham", "shuffled"):
                            r = r.roll(1+(11*t)%(STREAMS-1))
                        return r
                    x, a = z[feedback["indices"]], act[:,:TRAIN]
                    if mode == "delta":
                        _, w = select(x, a, reward=chosen)
                    else:
                        w = recursive_fit(x, a, chosen)
                    output[key] = w
                else:
                    # Only text and activity are used at test time. The scorer
                    # assigns each choice to the corresponding saved report.
                    logits = (act[:,TRAIN:] @ saved[key]) @ z.T
                    if not torch.isfinite(logits).all():
                        raise ArithmeticError("Nonfinite logits")
                    output[panel+"/"+key] = logits.contiguous()
        print("Locked", phase, panel, flush=True)
    if training and args.repeat_from:
        original = load_file(origin/"policy.safetensors")
        if not all(torch.equal(v, output[k]) for k,v in original.items()):
            raise RuntimeError("Original practice policies did not reproduce")
        print("Verified original weights match exactly", flush=True)
    if not training:
        check = load_file(args.store/"policy.safetensors")
        if not all(torch.equal(v, check[k]) for k,v in saved.items()):
            raise RuntimeError("Policy changed during evaluation")
    save_new(args.store, "policy" if training else "logits", output)
