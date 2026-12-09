"""Persist a bounded run, its latest checkpoint, and Jev's event log."""

from contextlib import closing
from pathlib import Path
import sqlite3
from typing import Optional

from .experiment import Backend, PHASES, jev_correct, task_step


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    backend TEXT NOT NULL,
    seed INTEGER NOT NULL,
    episodes INTEGER NOT NULL CHECK (episodes > 0),
    condition TEXT NOT NULL CHECK (condition IN ('carry', 'reset')),
    next_step INTEGER NOT NULL DEFAULT 0,
    state BLOB
);
CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL REFERENCES runs(id),
    step INTEGER NOT NULL,
    phase TEXT NOT NULL,
    observation TEXT NOT NULL,
    answer TEXT,
    expected TEXT,
    correct INTEGER CHECK (correct IN (0, 1)),
    PRIMARY KEY (run_id, step)
);
"""


def connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def find_run(connection: sqlite3.Connection, run_id: str) -> sqlite3.Row:
    row = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown run {run_id!r}")
    return row


def initialize(
    connection: sqlite3.Connection,
    run_id: str,
    backend: Backend,
    seed: Optional[int],
    episodes: Optional[int],
    condition: Optional[str],
) -> None:
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "INSERT INTO runs (id, backend, seed, episodes, condition) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO NOTHING",
            (
                run_id, backend.name, 7 if seed is None else seed,
                3 if episodes is None else episodes, "carry" if condition is None else condition,
            ),
        )
        run = find_run(connection, run_id)
        requested_settings = {
            "backend": backend.name, "seed": seed, "episodes": episodes, "condition": condition,
        }
        for key, requested in requested_settings.items():
            if requested is not None and run[key] != requested:
                raise ValueError(f"Run {run_id!r} already has {key}={run[key]!r}; use another run ID")


def advance(connection: sqlite3.Connection, run_id: str, backend: Backend) -> bool:
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        run = find_run(connection, run_id)
        step = run["next_step"]
        if step == run["episodes"] * len(PHASES):
            return False

        observation, expected = task_step(run["seed"], step)
        state = run["state"]
        if run["condition"] == "reset" and observation.phase == "distract":
            state = None
        result = backend.step(observation, state)
        correct = None if expected is None else int(jev_correct(result.answer, expected))
        connection.execute(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, step, observation.phase, observation.text, result.answer, expected, correct),
        )
        connection.execute(
            "UPDATE runs SET next_step = ?, state = ? WHERE id = ?",
            (step + 1, result.state, run_id),
        )
        return True


def run_demo(
    path: Path,
    run_id: str,
    backend: Backend,
    *,
    steps: int,
    seed: Optional[int] = None,
    episodes: Optional[int] = None,
    condition: Optional[str] = None,
) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA)
        initialize(connection, run_id, backend, seed, episodes, condition)
        for _ in range(steps):
            if not advance(connection, run_id, backend):
                break
    return read_status(path, run_id)


def read_status(path: Path, run_id: str, *, include_events: bool = False) -> dict:
    if not path.is_file():
        raise ValueError(f"No run database at {path}")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        with connection:
            connection.execute("BEGIN")
            run = find_run(connection, run_id)
            scores = connection.execute(
                "SELECT COUNT(correct) AS evaluated, COALESCE(SUM(correct), 0) AS correct "
                "FROM events WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            total_steps = run["episodes"] * len(PHASES)
            summary = {
                "run_id": run_id,
                "backend": run["backend"],
                "condition": run["condition"],
                "seed": run["seed"],
                "steps_completed": run["next_step"],
                "total_steps": total_steps,
                "complete": run["next_step"] == total_steps,
                "evaluated": scores["evaluated"],
                "correct": scores["correct"],
            }
            if include_events:
                summary["events"] = [dict(event) for event in connection.execute(
                    "SELECT step, phase, observation, answer, expected, correct "
                    "FROM events WHERE run_id = ? ORDER BY step",
                    (run_id,),
                )]
            return summary


def compare_recall(path: Path, carry_id: str, reset_id: str) -> dict:
    carry = read_status(path, carry_id, include_events=True)
    reset = read_status(path, reset_id, include_events=True)
    if carry["condition"] != "carry" or reset["condition"] != "reset":
        raise ValueError("Supply a carry run first and a reset run second")
    if not carry["complete"] or not reset["complete"]:
        raise ValueError("Complete both runs before comparing them")
    if any(carry[key] != reset[key] for key in ("backend", "seed", "total_steps")):
        raise ValueError("The runs must use the same backend, seed, and episode count")

    labels = {(1, 1): "both_correct", (1, 0): "carry_only",
              (0, 1): "reset_only", (0, 0): "neither_correct"}
    paired = dict.fromkeys(labels.values(), 0)
    for first, second in zip(carry["events"], reset["events"]):
        if first["correct"] is not None:
            if first["expected"] != second["expected"] or second["correct"] is None:
                raise ValueError("The runs have different verification cases")
            paired[labels[first["correct"], second["correct"]]] += 1
    return {
        "carry_run": carry_id,
        "reset_run": reset_id,
        "backend": carry["backend"],
        "seed": carry["seed"],
        "evaluated": carry["evaluated"],
        "carry_correct": carry["correct"],
        "reset_correct": reset["correct"],
        "accuracy_gain_percentage_points": 100 * (carry["correct"] - reset["correct"]) / carry["evaluated"],
        **paired,
    }
