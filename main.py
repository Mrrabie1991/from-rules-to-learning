"""Command-line entry point: ``python main.py --help`` lists every demo."""

from __future__ import annotations

import argparse
import sys
from importlib import import_module
from pathlib import Path

from rules_to_learning.cartpole.config import DEFAULT_MODEL, MODELS_DIR, TrainSettings

DEMOS = {
    "regression": "supervised learning: predict a house price",
    "classification": "supervised learning: separate two classes",
    "clustering": "unsupervised learning: find customer groups with K-Means",
    "overfitting": "the main trap: memorising instead of learning",
}


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    defaults = TrainSettings()
    parser = argparse.ArgumentParser(
        description="From rules to learning: offline ML demos",
        epilog="Example: python main.py app",
    )
    commands = parser.add_subparsers(dest="command", metavar="command")

    commands.add_parser("app", help="reinforcement learning: open the cart-pole desktop app")
    for name, description in DEMOS.items():
        demo = commands.add_parser(name, help=description)
        demo.add_argument("--save", type=Path, metavar="FILE", help="save the figure instead")

    train = commands.add_parser("train", help="train a new cart-pole agent without a window")
    train.add_argument("--episodes", type=int, default=defaults.episodes)
    train.add_argument("--seed", type=int, default=defaults.seed)
    train.add_argument("--output", type=Path, default=MODELS_DIR / "trained_agent.pt")

    evaluate = commands.add_parser("evaluate", help="compare the agent with hand-written rules")
    evaluate.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    evaluate.add_argument("--episodes", type=int, default=100)

    figure = commands.add_parser("training-figure", help="plot the learning curve of a model")
    figure.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    figure.add_argument("--save", type=Path, metavar="FILE", help="save the figure instead")
    return parser


def clean_command(arguments: list[str]) -> list[str]:
    """Remove invisible characters from the command name.

    Some terminals and keyboard layouts insert them while typing or pasting.
    """
    if not arguments:
        return []
    command = "".join(char for char in arguments[0] if char.isprintable())
    return [command, *arguments[1:]] if command else arguments[1:]


def main(arguments: list[str] | None = None) -> int:
    """Run the selected command. Modules are imported late to keep the start fast."""
    parser = build_parser()
    args = parser.parse_args(clean_command(sys.argv[1:] if arguments is None else arguments))
    if args.command is None:
        parser.print_help()
        return 0
    if args.command in DEMOS:
        import_module(f"rules_to_learning.demos.{args.command}").run(args.save)
    elif args.command == "app":
        return import_module("rules_to_learning.cartpole.app").run()
    else:
        commands = import_module("rules_to_learning.cartpole.commands")
        if args.command == "train":
            commands.train_command(args.output, args.episodes, args.seed)
        elif args.command == "evaluate":
            commands.evaluate_command(args.model, args.episodes)
        else:
            commands.figure_command(args.model, args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
