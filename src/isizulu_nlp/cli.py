"""Command-line entry point: `uv run isizulu-nlp <command>`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from isizulu_nlp.config import MODELS, Paths


def _cmd_info(_: argparse.Namespace) -> None:
    paths = Paths()
    print(f"Data folder:    {paths.data_dir}")
    print(f"Outputs folder: {paths.output_dir}")
    print("Models:")
    for key, model_id in MODELS.items():
        print(f"  {key:<10} {model_id}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="isizulu-nlp", description="isiZulu NER and topic classification with LoRA."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    info = commands.add_parser("info", help="Show configured folders and models")
    info.set_defaults(func=_cmd_info)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
