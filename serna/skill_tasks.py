"""Checkable language tasks and an in-memory tool environment."""

import ast
from dataclasses import dataclass
import operator
import random
import re


@dataclass(frozen=True)
class Example:
    prompt: str
    answer: str


@dataclass(frozen=True)
class CodingTask:
    example: Example
    cases: tuple[tuple[int, int], ...]


BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
COMPARISONS = {ast.Lt: operator.lt, ast.Gt: operator.gt, ast.Eq: operator.eq}


def evaluate_expression(expression, a, b):
    """Interpret a small integer-expression grammar without executing generated Python."""
    if len(expression) > 120:
        raise ValueError("Expression too long.")
    tree = ast.parse(expression.strip(), mode="eval")
    names = {"a": a, "b": b}

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10000:
            return node.value
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in BINOPS:
            return BINOPS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARISONS:
            return COMPARISONS[type(node.ops[0])](visit(node.left), visit(node.comparators[0]))
        if isinstance(node, ast.IfExp):
            return visit(node.body if visit(node.test) else node.orelse)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            functions = {"abs": abs, "min": min, "max": max}
            if node.func.id in functions:
                return functions[node.func.id](*(visit(arg) for arg in node.args))
        raise ValueError("Unsupported expression.")

    return visit(tree.body)


def code_passes(task, generated):
    try:
        for a, b in task.cases:
            result = evaluate_expression(generated, a, b)
            if type(result) is not int or result != evaluate_expression(task.example.answer, a, b):
                return False
        return True
    except (SyntaxError, ValueError, TypeError, ArithmeticError, RecursionError):
        return False


def coding_tasks(seed, count, *, held_out):
    rng = random.Random(seed)
    tasks = []
    for index in range(count):
        k = rng.choice((3, 5, 7, 9, 11) if held_out else (2, 4, 6, 8, 10, 12))
        specs = (
            ("Add a and b, then add {k}.", "Return {k} plus the sum of a and b.", "a + b + {k}"),
            ("Multiply a by b and add {k}.", "Take the product of a and b, then add {k}.", "a * b + {k}"),
            ("Subtract b and {k} from a.", "Start at a, subtract b, and subtract another {k}.", "a - b - {k}"),
            ("Find the larger argument and add {k}.", "Return {k} more than the greater of a and b.", "max(a, b) + {k}"),
            ("Add {k} to the absolute difference between a and b.",
             "Find the distance between a and b on the number line, then add {k}.", "abs(a - b) + {k}"),
            ("Return the remainder when a plus b is divided by {k}.",
             "Add both inputs, then return the remainder after division by {k}.", "(a + b) % {k}"),
        )
        plain, paraphrase, answer = specs[index % len(specs)]
        instruction = (paraphrase if held_out else rng.choice((plain, paraphrase))).format(k=k)
        prompt = f"Python task: {instruction}\ndef solve(a, b):\n    return"
        pairs = tuple((rng.randint(-9, 21), rng.randint(-9, 21)) for _ in range(8))
        tasks.append(CodingTask(Example(prompt, " " + answer.format(k=k)), pairs))
    return tasks


def math_tasks(seed, count, *, held_out):
    rng = random.Random(seed)
    examples = []
    for index in range(count):
        a, b = rng.randint(2, 18), rng.randint(2, 18)
        while ((a + b + a * b) % 5 == 0) != held_out:
            a, b = rng.randint(2, 18), rng.randint(2, 18)
        c = rng.randint(2, 18)
        cases = (
            (f"A desk has {a} pens and gets {b} more. How many are on it now?",
             f"A box contains {a} cups. Someone adds {b} cups. What is the new total?", a + b),
            (f"There are {a} teams with {b} players each. How many players are there?",
             f"A shelf holds {a} boxes, each with {b} books. How many books are there altogether?", a * b),
            (f"There are {a + b} tickets. After selling {b}, how many are left?",
             f"A shop has {a + b} mugs and sells {b} of them. How many remain?", a),
            (f"A shop sells {a} packs of {b} stickers and {c} loose stickers. How many stickers were sold?",
             f"There are {a} trays of {b} rolls and another {c} rolls on a plate. How many rolls is that?", a * b + c),
        )
        plain, variant, answer = cases[index % len(cases)]
        examples.append(Example(f"Math: {variant if held_out else rng.choice((plain, variant))}\nAnswer:", f" {answer}"))
    return examples


def parse_integer(answer):
    match = re.fullmatch(r"\s*(?:Final:\s*)?([-+]?\d[\d,]*)[.!]?\s*", answer, re.I)
    if match is None:
        match = re.search(r"(?im)^\s*Final:\s*([-+]?\d[\d,]*)[.!]?\s*$", answer)
    return int(match.group(1).replace(",", "")) if match else None


TOOLS = ("list", "read FILE", "find TAG", "add A B", "sub A B", "mul A B",
         "div A B", "count FILE", "check N", "finish N", "help", "noop")
FILES = ("stock.txt", "sales.txt", "orders.txt", "fleet.txt")
TAGS = ("north", "south", "east", "west")
CALCULATORS = {"add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.floordiv}


@dataclass(frozen=True)
class Workflow:
    goal: str
    files: dict[str, tuple[str, int, int]]
    target: str
    tool: str
    find_tag: str | None


def workflows(seed, count, *, held_out):
    rng = random.Random(seed)
    tasks = []
    for index in range(count):
        tags = rng.sample(TAGS, len(TAGS))
        limit = 18 if held_out else 8
        items = {file: (tag, rng.randint(limit, limit + 8), rng.randint(2, 9)) for file, tag in zip(FILES, tags)}
        target = rng.choice(FILES)
        tool = ("add", "mul", "sub")[index % 3]
        phrase = {"add": "add the two values", "mul": "multiply the two values", "sub": "subtract the second value from the first"}[tool]
        find_tag = items[target][0] if index % 2 else None
        source = f"the file tagged {find_tag}" if find_tag else target
        goal = (f"Use {source} to {phrase}. Check the calculator result before finishing." if held_out else
                rng.choice((f"Find {source}, {phrase}, check the result, and finish.",
                            f"Use {source} to {phrase}. Check the calculator result before finishing.")))
        tasks.append(Workflow(goal, items, target, tool, find_tag))
    return tasks


class Session:
    def __init__(self, task):
        self.task = task
        self.found = False
        self.read = False
        self.last_calculation = None
        self.calculation_correct = False
        self.checked = False
        self.done = False
        self.success = False

    def apply(self, text):
        parts = text.split()
        if not parts or self.done:
            return "Invalid command."
        command, *args = parts
        if command == "list" and not args:
            return ", ".join(self.task.files)
        if command == "help" and not args:
            return ", ".join(TOOLS)
        if command == "noop" and not args:
            return "No change."
        if command == "find" and len(args) == 1:
            hits = [name for name, (tag, _, _) in self.task.files.items() if tag == args[0]]
            self.found |= args[0] == self.task.find_tag
            return ", ".join(hits) if hits else "No match."
        if command in ("read", "count") and len(args) == 1 and args[0] in self.task.files:
            tag, first, second = self.task.files[args[0]]
            text = f"Tag: {tag}. First: {first}. Second: {second}."
            if command == "count":
                return str(len(text.split()))
            self.read |= args[0] == self.task.target
            return text
        numbers = [parse_integer(arg) for arg in args]
        if command in CALCULATORS and len(numbers) == 2 and all(value is not None for value in numbers):
            a, b = numbers
            if command == "div" and b == 0:
                return "Cannot divide by zero."
            self.last_calculation = CALCULATORS[command](a, b)
            self.checked = False
            _, expected_a, expected_b = self.task.files[self.task.target]
            expected_operands = (expected_a, expected_b)
            if self.task.tool in ("add", "mul"):
                operands_ok = sorted((a, b)) == sorted(expected_operands)
            else:
                operands_ok = (a, b) == expected_operands
            self.calculation_correct = self.read and command == self.task.tool and operands_ok
            return str(self.last_calculation)
        if command == "check" and len(numbers) == 1 and numbers[0] is not None:
            self.checked = self.last_calculation is not None and numbers[0] == self.last_calculation
            return "Matches the calculator." if self.checked else "Does not match the calculator."
        if command == "finish" and len(numbers) == 1 and numbers[0] is not None:
            self.done = True
            self.success = (self.checked and self.calculation_correct and numbers[0] == self.last_calculation and
                            (self.found or self.task.find_tag is None))
            return "Finished."
        return "Invalid command."


def workflow_prompt(task):
    return f"Goal: {task.goal}\nTools: {', '.join(TOOLS)}\nAction:"


def add_observation(prompt, action, observation):
    return f"{prompt} {action}\nObservation: {observation}\nAction:"


def demonstrations(task):
    _, a, b = task.files[task.target]
    answer = CALCULATORS[task.tool](a, b)
    actions = [f"read {task.target}", f"{task.tool} {a} {b}", f"check {answer}", f"finish {answer}"]
    if task.find_tag:
        actions.insert(0, f"find {task.find_tag}")
    session = Session(task)
    prompt = workflow_prompt(task)
    for action in actions:
        yield Example(prompt, f" {action}")
        prompt = add_observation(prompt, action, session.apply(action))
