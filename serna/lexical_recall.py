"""Bounded, session-only recall over completed user turns.

All lexical units from the tokenizer compete, including those in the latest
message. An extra learned outcome leaves generation to the regional model.
The live readout marginalizes matching prefixes, never candidate answers.
"""
from collections import OrderedDict
import math

import torch
from torch import nn
from torch.nn import functional as F

CAPACITY = 64
PIECES = 12
AGE = 6


class Lexicon:
    """Use the checkpoint's own pre-tokenizer and answer-space tokenization."""
    def __init__(self, tokenizer, vocabulary):
        self.tokenizer = tokenizer
        self.vocab = vocabulary
        self.eos = tokenizer.token_to_id("<eos>")
        if tokenizer.token_to_id("<pad>") != 0:
            raise ValueError("Expected padding at zero")
        self.cache = OrderedDict()

    def encode(self, word):
        if word not in self.cache:
            ids = self.tokenizer.encode(" " + word, add_special_tokens=False).ids
            special = {self.tokenizer.token_to_id(t) for t in ("<bos>", "<eos>", "<unk>", "<pad>")}
            if len(ids)>PIECES or any(i in special or i>=self.vocab for i in ids):
                ids = []
            self.cache[word] = (*ids, *([0]*(PIECES-len(ids))))
            if len(self.cache)>8192:
                self.cache.popitem(last=False)
        return self.cache[word]

    def parts(self, text):
        for _, (start, end) in self.tokenizer.pre_tokenizer.pre_tokenize_str(text):
            word = text[start:end].strip()
            if word:
                ids = self.encode(word)
                if ids[0]:
                    yield ids

    def frame(self, messages):
        rows = [(i, *word) for i, message in enumerate(reversed(messages[-AGE:]), 1)
                for word in reversed(list(self.parts(message)))]
        return list(reversed(rows[:CAPACITY])) + [(0,)*(PIECES+1)]*max(0,CAPACITY-len(rows))

    def advance(self, state, message):
        # Expire old items and append the completed turn in observation order.
        past = state[(state[:,0]>0) & (state[:,0]<AGE)]
        past[:,0] += 1
        items = [(1, *row) for row in self.parts(message)]
        if items:
            past = torch.cat([past,state.new_tensor(items[-CAPACITY:])])[-CAPACITY:]
        return F.pad(past, (0,0,0,CAPACITY-len(past)))


class LexicalRecall(nn.Module):
    """Learn an attention distribution over short-term speech memory."""
    def __init__(self, width, hidden=64):
        super().__init__()
        self.project = nn.Linear(width, hidden, bias=False)
        self.age = nn.Embedding(AGE+1, 12, padding_idx=0)
        self.encoder = nn.GRU(hidden+12+1, hidden, batch_first=True, bidirectional=True)
        self.question = nn.Linear(hidden*2, 1)
        self.key = nn.Linear(hidden*2, hidden*2)
        self.query = nn.Linear(hidden*2, hidden*2)
        self.relevance = nn.Linear(hidden*2, 1)
        self.fallback = nn.Sequential(nn.Linear(hidden*2,hidden), nn.SiLU(), nn.Linear(hidden,1))

    def forward(self, table, memory):
        age, ids = memory[:,:,0], memory[:,:,1:]
        present, latest = age.ne(0), age.eq(1)
        lex = self.project(F.layer_norm(table.float(), (table.size(-1),)))
        # The subword representation and embedding table are shared with Serena.
        words = F.embedding_bag(ids.flatten(0,1), lex, mode="mean", padding_idx=0)
        words = F.normalize(words.view(*age.shape,-1), dim=-1)
        match = torch.bmm(words,words.transpose(1,2)).masked_fill(~latest[:,None],-1.)
        alignment = match.max(-1,keepdim=True).values
        observations = torch.cat([words*math.sqrt(lex.shape[-1]), self.age(age), alignment], -1)
        enc,_ = self.encoder(observations*present[:,:,None])
        weights = self.question(enc).squeeze(-1).masked_fill(~latest,-1.e4).softmax(-1)
        summary = torch.bmm(weights[:,None],enc).squeeze(1)
        evidence = (self.key(enc)*self.query(summary)[:,None]).sum(-1)/math.sqrt(enc.size(-1))
        scores = evidence + self.relevance(enc).squeeze(-1)
        scores = scores.masked_fill(~present,-torch.inf)
        return torch.cat((scores,self.fallback(summary)),1)


def marginal_loss(scores, frames, targets):
    """Supervise just the response. Repeated occurrences share probability."""
    fallback = targets[:,0].eq(0)
    matches = (frames[:,:,1:]==targets[:,None]).all(-1) & frames[:,:,0].ne(0)
    allowed = torch.cat((matches & ~fallback[:,None],fallback[:,None]),1)
    return -scores.log_softmax(-1).masked_fill(~allowed,-torch.inf).logsumexp(-1).mean()


class Readout:
    """Causal mixture of one lexical unit with EOS and free regional speech."""
    def __init__(self, memory, scores, eos):
        words = memory[:,1:]
        self.words = F.pad(words, (0,1)).masked_fill(F.pad(words, (0,1)).eq(0),eos)
        prob = scores.float().log_softmax(-1)
        self.pointer = prob[:-1].unsqueeze(0)
        self.free = prob[-1].view(1,1)
        self.index = 0

    def log_probs(self, logits):
        lm = logits.float().log_softmax(-1)
        log_weights = torch.cat((self.pointer,self.free),-1).log_softmax(-1)
        self.lm = lm
        if self.index >= self.words.size(1):
            return lm
        next_ids = self.words[:,self.index].expand(len(log_weights),-1)
        copy = lm.new_zeros(len(log_weights),lm.size(-1))
        copy.scatter_add_(1,next_ids,log_weights[:,:-1].exp())
        return torch.logaddexp(lm+log_weights[:,-1:],copy.log())

    def advance(self, token):
        token = token.reshape(-1,1)
        self.free = self.free + self.lm.expand(len(token),-1).gather(1,token)
        if self.index < self.words.size(1):
            self.pointer = self.pointer.expand(len(token),-1).masked_fill(
                self.words[:,self.index].view(1,-1).ne(token),-torch.inf)
        self.index += 1


def load_recall(path, base):
    from safetensors import safe_open
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        if meta.get("format")!="lexical-recall-1" or meta.get("parent")!=base.identity:
            raise ValueError("Recall weights require their original regional generation")
        tensors = {k:f.get_tensor(k) for k in f.keys()}
    if not all(t.isfinite().all() for t in tensors.values()):
        raise ValueError("Nonfinite recall weights")
    table = base.core.tokens.weight
    with torch.random.fork_rng(devices=[]):
        head = LexicalRecall(table.size(1))
    head.load_state_dict(tensors, strict=True)
    return head.to(table.device).eval().requires_grad_(False)
