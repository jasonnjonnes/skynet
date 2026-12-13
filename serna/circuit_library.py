"""An optional reading desk in the circuit worlds and a separate regional exam.

The desk only uses visible sensor states. Reading, asking and grading have no
effect on button transitions. The script schedules visits, not autonomous travel.
"""
import argparse
from dataclasses import dataclass
import operator
from pathlib import Path
import random

from safetensors.torch import load_file
import torch

from .circuit_panels import SEED, WORLDS, make, pack
from .circuit_world import ACTIONS, BITS, FAMILIES, CircuitWorld
from .learning_curve import save_new
from .plastic_hierarchy import with_weights
from .retention_probe import dump, versions
from .subconscious import Synapses
from .subconscious_regional import make_reader, _score
from .teacher_exam import broadcast, load
from .teacher_trials import scope


PAGES = {
    "switch": "A switch here copies one bit. Its output equals its input. This is the identity rule.",
    "parity": "For parity, add two bits modulo two. An odd sum gives one. An even sum gives zero.",
    "product": "Multiply two bits for their product. It is one only if both are one, and zero otherwise.",
}
TOPICS = tuple(PAGES)
OFFSET = 9000
ARMS = ("bare", "matched", "swapped", "teacher", "teacher_matched",
        "teacher_matched_open", "teacher_restart", "teacher_matched_restart",
        "worked", "worked_restart")


@dataclass(frozen=True)
class Question:
    world: int
    state: int
    topic: str
    sensors: tuple[int, ...]
    prompt: str

    @property
    def key(self):
        return f"{self.world}/{self.state}/{self.topic}"

    @property
    def bits(self):
        return tuple((self.state >> j) & 1 for j in self.sensors)


class MathLibrary:
    """Choose any page while in the desk area (four high sensors off)."""
    def __init__(self, world_number):
        self.world = operator.index(world_number)
        self.sensors = tuple(random.Random(SEED + self.world).sample(range(BITS-4), 2))

    def topics(self, state):
        if isinstance(state, bool) or not 0 <= operator.index(state) < 1 << BITS:
            raise ValueError("Expected a visible circuit state")
        return TOPICS if state < 1 << (BITS-4) else ()

    def read(self, state, topic):
        if topic not in self.topics(state):
            raise ValueError("Page unavailable here")
        return PAGES[topic]

    def question(self, state, topic, *, wording="practice"):
        if topic not in self.topics(state):
            raise ValueError("Question unavailable here")
        sensors = self.sensors[:1] if topic == "switch" else self.sensors
        inputs = " and ".join(f"sensor {j} reads {(state >> j) & 1}" for j in sensors)
        if wording == "practice":
            prompt = f"Here {inputs}. Find the {topic} output. Answer: "
        elif wording == "exam":
            prompt = f"What is the {topic} bit when {inputs}? Result: "
        elif wording == "exam_alt":
            prompt = f"On the panel, {inputs}. The {topic} rule gives "
        else:
            raise ValueError("Unknown question format")
        return Question(self.world, state, topic, sensors, prompt)


class StudyWorld(CircuitWorld):
    """The ordinary 24 buttons plus a state-dependent library and practice teacher."""
    def __init__(self, number):
        self.desk = MathLibrary(number)
        super().__init__(FAMILIES[number % len(FAMILIES)], SEED + number)
        self._exercise = None

    def topics(self):
        return self.desk.topics(self._state)

    def read(self, topic):
        return self.desk.read(self._state, topic)

    def exercise(self, topic):
        if self._exercise is not None:
            raise ValueError("Finish the open exercise first")
        self._exercise = self.desk.question(self._state, topic)
        return self._exercise

    def submit(self, answer):
        q = self._exercise
        if q is None or type(answer) is not int or answer not in (0, 1):
            raise ValueError("Expected a binary response to an open exercise")
        self._exercise = None
        # Bind feedback to the original state, even if the learner has moved.
        y = grade(q)
        return dict(key=q.key, answer=y, correct=answer == y, explanation=explain(q))


def explain(q):
    if q.topic == "switch":
        return f"Copy sensor {q.sensors[0]}. Its value was {q.bits[0]}."
    if q.topic == "parity":
        return f"{q.bits[0]} + {q.bits[1]} = {sum(q.bits)}. The remainder after division by 2 is {grade(q)}."
    return f"{q.bits[0]} groups of {q.bits[1]} give {grade(q)}."


def study_cases():
    """Use one visible support state per world, never a held-out transition.

    Counterbalance inputs and wordings before asking any model for an answer.
    The same accessible desk supplies all three topics in every family.
    """
    questions = []
    for i in range(WORLDS * len(FAMILIES)):
        world = StudyWorld(OFFSET+i)
        desk = world.desk
        data, _ = make(desk.world, variable=True)
        support = pack(data[0][:, :16]).flatten().tolist()
        pair = (i % 2, (i // 2) % 2)
        state = next(s for s in support if desk.topics(s) and
                     tuple((s >> j) & 1 for j in desk.sensors) == pair)
        wording = ("exam", "exam_alt")[(i // 4) % 2]
        world.reset(state)
        questions.extend(desk.question(state, topic, wording=wording) for topic in world.topics())
    return tuple(questions)


def practice_cases():
    questions = []
    for i in range(4):
        desk = MathLibrary(OFFSET - 4 + i)
        state = sum(((i >> k) & 1) << j for k, j in enumerate(desk.sensors))
        questions.extend(desk.question(state, topic) for topic in TOPICS)
    return tuple(questions)


def grade(q):
    """Arithmetic teacher. The checker below uses independent Boolean rules."""
    if q.topic == "switch":
        return q.bits[0]
    if q.topic == "parity":
        return sum(q.bits) % 2
    if q.topic == "product":
        return q.bits[0] * q.bits[1]
    raise ValueError("Unknown exercise")


def checker(questions):
    allowed = {q.key: q for q in questions}

    def verify(attempt, given):
        q = allowed.get(attempt.key)
        if q is None or type(given) is not int:
            return None
        if q.topic == "switch":
            expected = int(bool(q.state & (1 << q.sensors[0])))
        elif q.topic == "parity":
            expected = int(q.bits[0] != q.bits[1])
        else:
            expected = int(all(q.bits))
        if given == expected:
            return given, "circuit math teacher"
    return verify


def prompt(q, page):
    if page == "bare":
        return q.prompt
    if page not in ("matched", "swapped"):
        raise ValueError("Unknown page control")
    topic = q.topic if page == "matched" else TOPICS[(TOPICS.index(q.topic) + 1) % len(TOPICS)]
    return MathLibrary(q.world).read(q.state, topic) + "\n" + q.prompt


class _Lesson:
    """Four target presentations. In the worked arm two include the teacher's steps."""
    def __init__(self, system, tok, text, token, reader, worked=None):
        self.token = torch.tensor([token], device=system.model.tokens.weight.device)
        texts = [text] if worked is None else [text, worked]
        self.rows = [(reader(system, tok, [t]), self.token) for t in texts]
        self.batch = reader(system, tok, texts*4)

    def __iter__(self):
        return iter(self.rows*(4//len(self.rows)))

    def compare_states(self, states):
        n = len(self.rows)
        batch = Synapses(*(torch.cat([v.repeat(n,1,1) for v in parts])
                           for parts in zip(*(s.tensors() for s in states))))
        scores = _score(self.batch(batch).logits, self.token.repeat(4*n))
        return tuple(scores.view(4, 1, n).repeat(1, 1, 4//n))


def teach(system, tok, space, digits, page, reader, *, worked=False):
    train = practice_cases()
    session = system.experience_session(checker(train), space, "binary mathematics")
    records = []
    for q in train:
        world = StudyWorld(q.world)
        world.reset(q.state)
        if world.exercise(q.topic) != q:
            raise RuntimeError("Practice state changed")
        text = prompt(q, page)
        reading = reader(session.system, tok, [text], capture_draft=True)(session.active)
        attempt = session.predict(q.key, reading.logits[0, digits],
                                  activity=reading.input_activity[0],
                                  previous=reading.draft_logits[0, digits].softmax(0))
        feedback = world.submit(attempt.answer)
        def lesson(mark, _):
            explanation = feedback["explanation"]+"\n"+q.prompt if worked else None
            return _Lesson(session.system, tok, text, digits[mark.target], reader, explanation)
        mark, review = session.correct(attempt.ticket, feedback["answer"], lesson)
        event = session.window[-1]
        records.append(dict(key=q.key, prompt=text, answer=attempt.answer, target=mark.target,
                            confidence=event.confidence, signal=event.signal,
                            accepted=bool(review.accept), used=event.used,
                            teacher_explanation=feedback["explanation"]))
    # Test the temporary candidate. Neither sleep nor promotion sees the exam.
    return session.active, records


@torch.no_grad()
def predict(system, tok, questions, digits, page, memory=None, *, reader=make_reader):
    predictions = []
    for start in range(0, len(questions), 16):
        texts = [prompt(q, page) for q in questions[start:start+16]]
        logits = reader(system, tok, texts)(broadcast(memory, len(texts))).logits
        binary = logits[:, digits].softmax(-1)
        predictions.extend(zip(binary.argmax(1).tolist(), binary[:, 1].tolist(),
                               logits.argmax(1).tolist(), strict=True))
    return predictions


def summarize(questions, predictions, digits):
    """Release exam targets after every arm has locked its answer."""
    cases = []
    for i, q in enumerate(questions):
        target = grade(q)
        answers = {}
        for name in ARMS:
            answer, p, top = predictions[name][i]
            answers[name] = dict(answer=answer, correct=answer == target, probability_one=p,
                                 open_correct=top == digits[target])
        cases.append(dict(**vars(q), target=target, answers=answers))
    summary = {}
    for topic in ("all", *TOPICS):
        rows = [r for r in cases if topic == "all" or r["topic"] == topic]
        summary[topic] = {}
        for name in ARMS:
            answers = [r["answers"][name] for r in rows]
            brier = sum((a["probability_one"]-r["target"])**2 for a, r in zip(answers, rows))
            summary[topic][name] = dict(n=len(rows), correct=sum(a["correct"] for a in answers),
                                       open_correct=sum(a["open_correct"] for a in answers),
                                       brier=brier/len(rows))
    return dict(cases=cases, summary=summary)


def study(model, tok, space, store, questions, *, reader=make_reader):
    frozen = versions(model)
    system = model.verified_learner(tok.get_vocab_size())
    digits = [tok.token_to_id(d) for d in ("0", "1")]
    if None in digits or len(set(digits)) != 2:
        raise ValueError("Need distinct binary digit tokens")
    predictions = {}
    for page in ("bare", "matched", "swapped"):
        predictions[page] = predict(system, tok, questions, digits, page, reader=reader)
        print("Locked", page, flush=True)
    for name, page in (("teacher", "bare"), ("teacher_matched", "matched"), ("worked", "matched")):
        active, records = teach(system, tok, space, digits, page, reader, worked=name=="worked")
        dump(store / (name+".json"), records)
        predictions[name] = predict(system, tok, questions, digits, "bare", active, reader=reader)
        if name == "teacher_matched":
            predictions[name+"_open"] = predict(system, tok, questions, digits, page, active, reader=reader)
        save_new(store, name, {"slow": active.slow.cpu()})
        fresh = model.verified_learner(tok.get_vocab_size())
        saved = load_file(store / (name+".safetensors"))["slow"]
        slow = with_weights(fresh.empty(1), saved)
        predictions[name+"_restart"] = predict(fresh, tok, questions, digits, "bare", slow, reader=reader)
        print("Locked", name, "and slow-only restart", flush=True)
    if frozen != versions(model):
        raise RuntimeError("The source model was modified")
    report = summarize(questions, predictions, digits)
    dump(store/"results.json", report)
    return report


def run(args):
    args.store.mkdir(parents=True, exist_ok=False)
    questions = study_cases()
    dump(args.store/"plan.json", dict(offset=OFFSET, worlds=WORLDS*len(FAMILIES),
         buttons=ACTIONS, pages=PAGES, arms=ARMS, exam=[vars(q) for q in questions],
         practice=[vars(q) for q in practice_cases()], checkpoint=str(args.checkpoint), staged=args.staged))
    reader = make_reader
    if args.staged:
        from .custom_io import load_checkpoint
        from .staged_reader import StagedReader
        from .verified_regional import checkpoint_tokenizer
        torch.cuda.set_per_process_memory_fraction(.16)
        tok = checkpoint_tokenizer(args.checkpoint)
        model, meta = load_checkpoint(args.checkpoint, torch.device("cpu"))
        if meta["active_tokens"] != tok.get_vocab_size():
            raise ValueError("Wrong vocabulary")
        texts = [prompt(q, p) for q in questions for p in ("bare", "matched", "swapped")]
        texts += [prompt(q, p) for q in practice_cases() for p in ("bare", "matched")]
        # Cache only the frozen representation. The worked prompt becomes
        # available to the writer only after that practice answer is checked.
        texts += [explain(q)+"\n"+q.prompt for q in practice_cases()]
        reader = StagedReader(model.eval().requires_grad_(False), tok, texts, torch.device("cuda"))
    else:
        model, tok = load(args)
    space = scope(model.verified_learner(tok.get_vocab_size()), args.checkpoint)
    report = study(model, tok, space, args.store, questions, reader=reader)
    print(report["summary"]["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--staged", action="store_true", help="Stream one frozen block at a time")
    torch.set_num_threads(3)
    run(parser.parse_args())
