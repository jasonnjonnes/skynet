"""Interleaved lessons on reading, everyday conversation and reasoning."""
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import random

import torch

from .language_school_data import lessons
from .language_school_sources import Corpus


@dataclass(frozen=True)
class Example:
    source: str
    topic: str
    prompt: str
    continuation: str
    explanation: str = ""


def encode(tokenizer, example, device):
    def ids(text):
        return tokenizer.encode(text,add_special_tokens=False).ids
    x = ids(example.prompt)
    y = ids(example.continuation)
    if not x or not y or ids(example.prompt+example.continuation)!=x+y:
        raise ValueError("Invalid prompt boundary")
    why = ids("\n"+example.explanation) if example.explanation else []
    row = [tokenizer.token_to_id("<bos>"),*x,*y,*why,tokenizer.token_to_id("<eos>")]
    if len(row)>512 or tokenizer.token_to_id("<unk>") in row:
        raise ValueError("Outside the classroom vocabulary or length limit")
    return torch.tensor(row,device=device),len(x)+1,len(x)+1+len(y)


def panel_digest(panel):
    return sha256(json.dumps([asdict(row) for row in panel],sort_keys=True).encode()).hexdigest()


def scripted(item):
    return Example("lesson",item.topic,item.passage+"\nQuestion: "+item.question+"\nAnswer:",
                   " "+item.answer,item.explanation)


class School:
    def __init__(self, tokenizer, foundation, prose, seed=742921):
        self.seed = seed
        self.tok = tokenizer
        self.corpus = Corpus(tokenizer,foundation,prose,seed)
        self.exam = {}
        for split in ("validation","test"):
            self.exam[split] = lessons(split,seed,36)+self.corpus.exam(split,24)
        self.forbidden = {scripted(q).prompt for panel in self.exam.values() for q in panel}
        if len(self.forbidden) != sum(map(len,self.exam.values())):
            raise RuntimeError("Repeated school exam item")
        self.by_topic = defaultdict(list)
        for item in lessons("train",seed,9000):
            self.by_topic[item.topic].append(scripted(item))
        self.cursor = Counter()
        self.review = deque(maxlen=256)
        self.shown = Counter()

    def next(self, step, progress):
        # Early practice stresses concrete reference. Later rounds preserve
        # earlier topics while increasing authentic text and multi-step items.
        rng = random.Random(f"{self.seed}:schedule:{step}")
        stage = min(int(4*progress),3)
        if self.review and self.review[0][0]<=step and step%5==4:
            _,row = self.review.popleft()
            self.shown["review"] += 1
            return row,True
        weights = ((60,10,0,15,15),(45,15,10,15,15),
                   (35,20,15,15,15),(40,15,15,10,20))[stage]
        source = rng.choices(("lesson","squad","ropes","prose","dialogue"),weights)[0]
        if source=="lesson":
            topics = ("transfer","pronoun","dialogue","synonyms")
            if stage==1:
                topics += ("negation","spatial","temporal")
            if stage>=2:
                topics = tuple(sorted(self.by_topic))
            topic = rng.choice(topics)
            bank = self.by_topic[topic]
            row = bank[self.cursor["generated_"+topic]%len(bank)]
            self.cursor["generated_"+topic]+=1
        else:
            row = Example(source,source,*self.corpus.get(source,self.cursor[source]))
            self.cursor[source]+=1
        if row.prompt in self.forbidden:
            raise RuntimeError("Exam prompt reached training")
        self.shown[row.source+"."+row.topic]+=1
        return row,False

    def respond(self, step, example, review, correct):
        # Every answer gets a correction or confirmation. Mistakes return
        # sooner. Rehearse a sample of earlier successes too.
        if not review and (not correct or step%4==0):
            self.review.append((step+(48 if correct else 16),example))

    def state(self):
        return dict(cursor=dict(self.cursor),shown=dict(self.shown),
                    review=[(due,asdict(ex)) for due,ex in self.review])

    def restore(self, data):
        self.cursor = Counter(data["cursor"])
        self.shown = Counter(data["shown"])
        self.review = deque(((k,Example(**e)) for k,e in data["review"]),maxlen=256)
