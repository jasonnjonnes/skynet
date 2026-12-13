"""Small follow-up checks with real intervening replies, no forced actions."""
import argparse
import json
from pathlib import Path

import torch

from .base import load_base
from .custom import Action
from .studio_regional import RegionalChat


# Each conversation starts empty. Positive answers are for grading only.
CASES = (
    ("dinner",("Hi Serena, how are you?", "I'm making soup for dinner. Any ideas?",
               "What did I say I was making?"),"soup"),
    ("color",("I bought a purple bicycle today.", "What color was the bicycle?"),"purple"),
    ("pet",("My cat is called Pepper.", "What is my cat's name?"),"Pepper"),
    ("location",("I put my wallet in the cupboard.", "Where did I put my wallet?"),"cupboard"),
    ("correction",("I thought my train leaves on Tuesday.", "Sorry, it leaves on Friday.",
                   "Which day does my train leave?"),"Friday"),
    ("transfer",("Sonia gave Malik the guitar.", "Who has the guitar now?"),"Malik"),
    ("passive",("While we were walking, Kira was spotted by Tomas.",
                "Who spotted Kira?"),"Tomas"),
    ("three",("Cora packed a mug, Noah packed a fork and Leif packed a plate.",
              "Who packed the fork?"),"Noah"),
    ("unanswerable",("Omar parked the car near a lake.", "What color is the car?"),None),
    ("topic_change",("The architect moved to Boston.", "Can you tell me a short joke?"),None),
    ("ordinary",("I have the day off tomorrow.", "What could I do for fun?"),None),
    ("new",("What's the weather like?",),None),
)


@torch.no_grad()
def run(args):
    torch.set_num_threads(3)
    torch.manual_seed(919)
    base=load_base(args.base,device=args.device)
    chat=RegionalChat(base,recall=args.fit/"recall.safetensors")
    with args.output.open("x",encoding="utf8") as f:
        for title,turns,answer in CASES:
            entry=dict(case=title,answer=answer)
            for enabled,key in ((False,"regional"),(True,"recall")):
                state=None
                transcript=[]
                for text in turns:
                    step,state,edits=chat._listen(text,state)
                    action=Action(int(step.action)).name
                    reply,state=chat.respond(step,state,edits,max_tokens=12,use_recall=enabled)
                    transcript.append(dict(message=text,action=action,reply=reply))
                entry[key]=transcript
            f.write(json.dumps(entry)+"\n")
            f.flush()
            print(title,repr(entry["regional"][-1]["reply"]),repr(entry["recall"][-1]["reply"]),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--fit",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--device",default="cuda")
    run(cli.parse_args())
