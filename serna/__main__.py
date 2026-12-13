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

    studio = commands.add_parser("studio", help="chat with the current regional Serena base")
    source = studio.add_mutually_exclusive_group()
    source.add_argument("--base", type=Path, help="select a specific Serena base generation")
    source.add_argument("--checkpoint", type=Path, help="explicitly use a legacy MatMul-Free checkpoint")
    studio.add_argument("--db", type=Path, help="override the local chat and memory database")
    studio.add_argument("--recall", type=Path, help="optional short-term recall weights for this regional base")
    studio.add_argument("--port", type=int, default=8765)
    studio.add_argument("--max-tokens", type=positive_int, default=96)

    split = commands.add_parser("split", help="run the matched experiments for the two Serena tracks")
    split_commands = split.add_subparsers(dest="split_command", required=True)
    train_split = split_commands.add_parser("train", help="train a track and save the weights from held-out experiences")
    train_split.add_argument("track", choices=("scratch", "pretrained"))
    train_split.add_argument("--output", type=Path, required=True)
    train_split.add_argument("--steps", type=positive_int, default=300)
    train_split.add_argument("--test-episodes", type=positive_int, default=48)
    train_split.add_argument("--seed", type=seed_int, default=7)
    train_split.add_argument("--core", type=Path, default=Path("models/mmfreelm-2.7b"))
    train_split.add_argument("--controller", type=Path, default=Path("models/smollm2-360m"))
    evaluate_split = split_commands.add_parser("evaluate", help="load saved weights in a fresh process and score transfer")
    evaluate_split.add_argument("checkpoints", type=Path, nargs="+")

    custom = commands.add_parser("custom", help="build and verify the from-scratch Serena model")
    custom_commands = custom.add_subparsers(dest="custom_command", required=True)
    inspect_custom = custom_commands.add_parser("inspect", help="count parameters without allocating the model")
    inspect_custom.add_argument("--size", choices=("full", "tiny"), default="full")
    init_custom = custom_commands.add_parser("init", help="write a randomly initialized custom checkpoint")
    init_custom.add_argument("--size", choices=("full", "tiny"), default="full")
    init_custom.add_argument("--seed", type=seed_int, default=7)
    init_custom.add_argument("--output", type=Path, required=True)
    probe_custom = custom_commands.add_parser("probe", help="check real weights, action outputs, and snapshot restore")
    probe_custom.add_argument("--checkpoint", type=Path, help="defaults to the active Serena base")
    probe_custom.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    tokenizer = custom_commands.add_parser("tokenizer", help="fit a byte-level tokenizer from local text")
    tokenizer.add_argument("files", type=Path, nargs="+")
    tokenizer.add_argument("--output", type=Path, required=True)
    tokenizer.add_argument("--vocab-size", type=positive_int, default=32768)
    train_language = custom_commands.add_parser("train-language", help="teach the custom speech path from local text")
    train_language.add_argument("--checkpoint", type=Path, help="defaults to the active Serena base")
    train_language.add_argument("--train", type=Path, required=True)
    train_language.add_argument("--validation", type=Path, required=True)
    train_language.add_argument("--output", type=Path, required=True)
    language_budget = train_language.add_mutually_exclusive_group()
    language_budget.add_argument("--steps", type=positive_int, help="training updates (default 600)")
    language_budget.add_argument("--hours", type=float, help="wall-clock hours of training updates")
    train_language.add_argument("--checkpoint-minutes", type=float, default=30, help="weight checkpoint interval for timed training")
    train_language.add_argument("--length", type=positive_int, default=64)
    train_language.add_argument("--batch-size", type=positive_int, default=8)
    train_language.add_argument("--vocab-size", type=positive_int, default=1024)
    train_language.add_argument("--learning-rate", type=float, default=0.00035)
    train_language.add_argument("--seed", type=seed_int, default=7)
    train_language.add_argument("--evaluation-windows", type=positive_int, default=128)
    train_language.add_argument("--continue-from", type=Path, help="resume with the saved weights and tokenizer")
    train_language.add_argument("--reading-train", type=Path, help="SQuAD JSON or foundation reading JSONL")
    train_language.add_argument("--reading-validation", type=Path, help="held-out SQuAD JSON or foundation reading JSONL")
    train_language.add_argument("--reading-length", type=positive_int, default=128)
    train_language.add_argument("--plastic-groups", type=int, default=4)
    train_language.add_argument("--rotation-interval", type=positive_int, default=8)
    train_language.add_argument("--sleep-every", type=int, default=64)
    train_language.add_argument("--fused-scan", action="store_true",
                                help="Experimental CUDA recurrence with different floating-point rounding")
    train_language.add_argument("--event-bank", type=Path,
                                help="Experimental training-only contrastive bank from serna.event_cache")
    train_language.add_argument("--event-length", type=positive_int, default=0,
                                help="Carry differentiable state across consecutive parts of each prose or dialogue window")
    train_language.add_argument("--token-limit", type=positive_int, default=128)
    train_language.add_argument("--quick-eval", action="store_true", help="only score held-out next-token predictions")
    train_language.add_argument("--lookahead", action="store_true", help="experimental second-token training objective")
    train_language.add_argument("--dialogue", type=Path, nargs=2, metavar=("TRAIN", "VALIDATION"))
    train_language.add_argument("--writer-every", type=positive_int, help="add a writer update after this many language steps")
    train_language.add_argument("--writer-learning-rate", type=float, default=0.003)
    sample_language = custom_commands.add_parser("sample-language", help="generate text with saved custom language weights")
    sample_language.add_argument("--checkpoint", type=Path, help="defaults to the active Serena base")
    sample_language.add_argument("--language", type=Path, help="optional legacy language overlay")
    sample_language.add_argument("--new-tokens", type=positive_int, default=24)
    sample_language.add_argument("--use-editor", action="store_true", help="let the trained subconscious choose a core edit")
    sample_language.add_argument("prompts", nargs="*")
    writer_probe = custom_commands.add_parser("probe-writer", help="compare a runtime memory write against exact rollback")
    writer_probe.add_argument("--checkpoint", type=Path, required=True)
    writer_probe.add_argument("--language", type=Path, required=True)
    writer_probe.add_argument("--pairs", type=positive_int, default=24)
    writer_probe.add_argument("--min-gain", type=float, default=0.001)
    writer_probe.add_argument("--seed", type=seed_int, default=7)
    writer_train = custom_commands.add_parser("train-writer", help="teach the writer which live edits improve later answers")
    writer_train.add_argument("--checkpoint", type=Path, required=True)
    writer_train.add_argument("--language", type=Path, required=True)
    writer_train.add_argument("--output", type=Path, required=True)
    writer_train.add_argument("--steps", type=positive_int, default=500)
    writer_train.add_argument("--batch-size", type=positive_int, default=8)
    writer_train.add_argument("--learning-rate", type=float, default=0.003)
    writer_train.add_argument("--seed", type=seed_int, default=7)
    experience = custom_commands.add_parser("experience", help="record experiences or test open-ended recall in a fresh process")
    experience.add_argument("phase", choices=("record", "test"))
    experience.add_argument("--checkpoint", type=Path, required=True)
    experience.add_argument("--language", type=Path, required=True)
    experience.add_argument("--artifact", type=Path, required=True)
    skills = custom_commands.add_parser("train-skills", help="continue Serena on prose, Python, math, and tool workflows")
    skills.add_argument("--checkpoint", type=Path, required=True)
    skills.add_argument("--language", type=Path, required=True)
    skills.add_argument("--data", type=Path, required=True)
    skills.add_argument("--output", type=Path, required=True)
    skills.add_argument("--steps", type=positive_int, default=1200)
    skills.add_argument("--batch-size", type=positive_int, default=8)
    skills.add_argument("--learning-rate", type=float, default=0.00035)
    skills.add_argument("--seed", type=seed_int, default=19)
    editor = custom_commands.add_parser("train-editor", help="train the subconscious to choose reversible core edits")
    editor.add_argument("--checkpoint", type=Path, required=True)
    editor.add_argument("--language", type=Path, required=True)
    editor.add_argument("--data", type=Path, required=True)
    editor.add_argument("--output", type=Path, required=True)
    editor.add_argument("--minutes", type=float, default=30.0)
    editor.add_argument("--batch-size", type=positive_int, default=4)
    editor.add_argument("--seed", type=seed_int, default=19)
    for command in (train_language, sample_language, writer_probe, writer_train, experience, skills, editor):
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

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
        elif args.command == "probe":
            from .gpu_probe import probe_checkpoint

            report = probe_checkpoint(args.checkpoint)
        elif args.command == "studio":
            from .studio import serve

            if not 0 <= args.port <= 65535 or args.max_tokens > 256:
                parser.error("studio expects a valid port and at most 256 output tokens")
            if args.recall is not None and args.checkpoint is not None:
                parser.error("--recall requires a regional base")
            serve(args.checkpoint, args.db, args.port, args.max_tokens, base_path=args.base, recall=args.recall)
            return 0
        elif args.command == "split":
            from .split import evaluate, train

            if args.split_command == "train":
                report = train(
                    args.track, args.output, seed=args.seed, steps=args.steps, episodes=args.test_episodes,
                    core_checkpoint=args.core, controller_checkpoint=args.controller,
                )
            else:
                tracks = [evaluate(path) for path in args.checkpoints]
                if len({(track["seed"], track["test_episodes"]) for track in tracks}) != 1:
                    raise ValueError("Evaluate checkpoints with matching seeds and test episode counts.")
                report = {"tracks": tracks}
        else:
            from .custom_io import fit_tokenizer, initialize, inspect, smoke

            if args.custom_command == "inspect":
                report = inspect(args.size)
            elif args.custom_command == "init":
                report = initialize(args.output, size=args.size, seed=args.seed)
            elif args.custom_command == "probe":
                if args.checkpoint is None or (args.checkpoint / "base.json").is_file():
                    from .base import load_base
                    report = load_base(args.checkpoint, device=args.device).status()
                else:
                    report = smoke(args.checkpoint, device=args.device)
            elif args.custom_command == "tokenizer":
                report = fit_tokenizer(args.files, args.output, vocab_size=args.vocab_size)
            elif args.custom_command == "train-language":
                from .language import train_language as train

                if args.checkpoint is None:
                    from .base import default_path
                    args.checkpoint = default_path()
                if bool(args.reading_train) != bool(args.reading_validation):
                    parser.error("train-language requires both --reading-train and --reading-validation together")
                report = train(
                    args.checkpoint, args.train, args.validation, args.output,
                    steps=(args.steps or 600) if args.hours is None else None, hours=args.hours,
                    checkpoint_minutes=args.checkpoint_minutes, dialogue_paths=args.dialogue,
                    plastic_groups=args.plastic_groups, rotation_interval=args.rotation_interval,
                    sleep_every=args.sleep_every, token_limit=args.token_limit, fused_scan=args.fused_scan,
                    event_length=args.event_length, event_bank=args.event_bank,
                    quick_eval=args.quick_eval, lookahead=args.lookahead,
                    length=args.length, batch_size=args.batch_size, vocab_size=args.vocab_size,
                    learning_rate=args.learning_rate, device=args.device, seed=args.seed,
                    evaluation_windows=args.evaluation_windows,
                    continue_from=args.continue_from, reading_length=args.reading_length,
                    reading_paths=(args.reading_train, args.reading_validation) if args.reading_train else None,
                    writer_every=args.writer_every, writer_learning_rate=args.writer_learning_rate,
                )
            elif args.custom_command == "sample-language":
                from .language import sample_language as sample

                if args.checkpoint is None:
                    from .base import default_path
                    args.checkpoint = default_path()
                report = sample(args.checkpoint, args.language, args.prompts,
                                new_tokens=args.new_tokens, device=args.device, use_editor=args.use_editor)
            elif args.custom_command == "probe-writer":
                from .writer_probe import run_writer_probe

                report = run_writer_probe(args.checkpoint, args.language, cases=args.pairs,
                                          min_gain=args.min_gain, device=args.device, seed=args.seed)
            elif args.custom_command == "train-writer":
                from .writer_training import train_writer

                report = train_writer(args.checkpoint, args.language, args.output, steps=args.steps,
                                      batch_size=args.batch_size, learning_rate=args.learning_rate,
                                      device=args.device, seed=args.seed)
            elif args.custom_command == "experience":
                from .experience import record_experience, test_experience

                run = record_experience if args.phase == "record" else test_experience
                report = run(args.checkpoint, args.language, args.artifact, device=args.device)
            elif args.custom_command == "train-skills":
                from .skill_training import train_skills

                report = train_skills(args.checkpoint, args.language, args.data, args.output, steps=args.steps,
                                      batch_size=args.batch_size, learning_rate=args.learning_rate,
                                      device=args.device, seed=args.seed)
            else:
                from .edit_training import train_editor

                report = train_editor(args.checkpoint, args.language, args.data, args.output, minutes=args.minutes,
                                      batch_size=args.batch_size, device=args.device, seed=args.seed)
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{args.command}: {error}\n")

    print(json.dumps(report, indent=2, allow_nan=False))
    return 1 if report.get("passed") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
