"""Command-line entry points for the demo and optional GPU probe."""

import argparse
import json
from pathlib import Path
import sqlite3

from .experiment import ToyBackend
from .runtime import compare_recall, read_status, run_demo


def positive_int(value: str) -> int:
    number = int(value)
    if not 0 < number < 2**63:
        raise argparse.ArgumentTypeError("expected a positive signed 64-bit integer")
    return number


def seed_int(value: str) -> int:
    number = int(value)
    if not -(2**63) <= number < 2**63:
        raise argparse.ArgumentTypeError("expected a signed 64-bit integer")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m serna", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="start or resume a recall experiment")
    status = commands.add_parser("status", help="read the scorecard for a saved run")
    compare = commands.add_parser("compare", help="compare completed carry and reset runs")
    for command in (run, status, compare):
        command.add_argument("--db", type=Path, default=Path(".serna/runs.sqlite3"))
    for command in (run, status):
        command.add_argument("--run-id", default="demo")
    run.add_argument("--steps", type=positive_int, default=9, help="maximum new steps this command")
    run.add_argument("--episodes", type=positive_int, help="episode count for a new run (default 3)")
    run.add_argument("--seed", type=seed_int, help="seed for a new run (default 7)")
    run.add_argument("--condition", choices=("carry", "reset"), help="state policy (default carry)")
    run.add_argument("--checkpoint", type=Path, help="local MatMul-Free 2.7B checkpoint directory")
    run.add_argument("--controller", choices=("off", "zero"), default="off", help="embedding intervention")
    status.add_argument("--events", action="store_true", help="include Jev's event log")
    compare.add_argument("carry_run")
    compare.add_argument("reset_run")

    probe = commands.add_parser("probe", help="inspect MatMul-Free 2.7B with local weights on CUDA")
    probe.add_argument("--checkpoint", type=Path, required=True, help="local checkpoint directory")

    args = parser.parse_args()
    try:
        if args.command == "run":
            if args.checkpoint is None and args.controller != "off":
                parser.error("run --controller zero requires --checkpoint")
            backend = ToyBackend()
            if args.checkpoint is not None:
                from .controller import ZeroEmbeddingController
                from .mmfree import LocalCheckpoint, MatMulFreeBackend, MatMulFreeCore

                checkpoint = LocalCheckpoint(args.checkpoint)
                controller = ZeroEmbeddingController() if args.controller == "zero" else None
                fingerprint = checkpoint.fingerprint()
                backend = MatMulFreeBackend(MatMulFreeCore(checkpoint), fingerprint, controller)
            report = run_demo(
                args.db, args.run_id, backend, steps=args.steps, seed=args.seed,
                episodes=args.episodes, condition=args.condition,
            )
        elif args.command == "status":
            report = read_status(args.db, args.run_id, include_events=args.events)
        elif args.command == "compare":
            report = compare_recall(args.db, args.carry_run, args.reset_run)
        else:
            from .gpu_probe import probe_checkpoint

            report = probe_checkpoint(args.checkpoint)
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{args.command}: {error}\n")

    print(json.dumps(report, indent=2, allow_nan=False))
    return 1 if report.get("passed") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
