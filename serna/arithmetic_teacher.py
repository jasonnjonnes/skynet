"""Arithmetic exercises with feedback available only after an integer attempt."""
from dataclasses import dataclass
from itertools import combinations_with_replacement
import random


@dataclass(frozen=True, slots=True)
class Question:
    op: str
    a: int
    b: int

    def __post_init__(self):
        if self.op not in ("+", "*"):
            raise ValueError("Expected addition or multiplication")
        if type(self.a) is not int or type(self.b) is not int:
            raise TypeError("Operands must be integers")
        if min(self.a, self.b) < 0:
            raise ValueError("Operands must be nonnegative")

    @property
    def prompt(self) -> str:
        verb = "plus" if self.op == "+" else "times"
        return f"What is {self.a} {verb} {self.b}?"

    @property
    def key(self) -> str:
        return f"{self.a}{self.op}{self.b}"


@dataclass(frozen=True, slots=True)
class Correction:
    answer: int
    correct: bool
    explanation: str
    steps: tuple[tuple[Question, int], ...]


def _explain(q, total, steps):
    if q.op == "+":
        return f"Start with {q.a} and add {q.b} to get {total}."
    if q.a == 0:
        return f"With zero groups of {q.b}, the total is 0."
    if q.a == 1:
        return f"One group of {q.b} gives 0 plus {q.b}, which is {total}."
    counts = ", ".join(str(value) for _, value in steps)
    return (f"For {q.a} groups of {q.b}, start at zero and add {q.b} for each group. "
            f"The running totals are {counts}. So {q.a} times {q.b} is {total}.")


def verify(q: Question, prediction: int, correction: Correction) -> bool:
    """Check the final answer, verdict and every link in the addition chain."""
    if type(prediction) is not int or not isinstance(correction, Correction):
        return False
    answer = q.a + q.b if q.op == "+" else q.a * q.b
    if (type(correction.answer) is not int or correction.answer != answer
            or correction.correct is not (prediction == answer)):
        return False
    steps = correction.steps
    if not isinstance(steps, tuple) or len(steps) != (q.a if q.op == "*" else 0):
        return False
    for i, step in enumerate(steps):
        if not isinstance(step, tuple) or len(step) != 2:
            return False
        addition, result = step
        if (addition != Question("+", i * q.b, q.b)
                or type(result) is not int or result != (i + 1) * q.b):
            return False
    return correction.explanation == _explain(q, answer, steps)


def grade(q: Question, prediction: int) -> Correction:
    """Multiplication means a groups of b. Addition itself needs no subproblems."""
    if type(prediction) is not int:
        raise TypeError("Submit an integer prediction before receiving feedback")
    steps = []
    if q.op == "+":
        total = q.a + q.b
    else:
        total = 0
        for _ in range(q.a):
            addition = Question("+", total, q.b)
            total += q.b
            steps.append((addition, total))
    result = Correction(total, prediction == total, _explain(q, total, steps), tuple(steps))
    if not verify(q, prediction, result):
        raise ArithmeticError("Inconsistent teacher correction")
    return result


@dataclass(frozen=True, slots=True)
class LessonSplit:
    train: tuple[Question, ...]
    validation: tuple[Question, ...]
    test: tuple[Question, ...]
    canaries: tuple[Question, ...]


def lesson_split(seed=7291, *, both_orders=False) -> LessonSplit:
    """Split 36 unordered multiplication pairs into 24/6/6 before expanding.

    A worked example exposes all shorter repeated-addition prefixes. Keep
    those pairs in the same or an earlier partition in either orientation.
    This deliberately makes the holdout an extrapolation to larger groups.
    """
    rng = random.Random(seed)
    # Represent every operand during practice and reserve the requested example.
    ordered = [(2, b) for b in range(2, 10)] + [(3, 3), (3, 4), (4, 4)]
    remaining = set(combinations_with_replacement(range(2, 10), 2)) - set(ordered)
    while remaining:
        available = sorted((a, b) for a, b in remaining
                           if (a - 1, b) not in remaining and (a, b - 1) not in remaining)
        pair = rng.choice(available)
        remaining.remove(pair)
        ordered.append(pair)

    def partition(pairs):
        items = [Question("*", a, b) for a, b in pairs]
        if both_orders:
            items.extend(Question("*", b, a) for a, b in pairs if a != b)
        rng.shuffle(items)
        return tuple(items)

    # Neither orientation occurs as a step in a worked multiplication.
    additions = ((1, 1), (2, 1), (1, 4), (7, 1), (11, 2), (13, 3), (17, 5), (19, 8))
    return LessonSplit(partition(ordered[:24]), partition(ordered[24:30]), partition(ordered[30:]),
                       tuple(Question("+", a, b) for a, b in additions))
