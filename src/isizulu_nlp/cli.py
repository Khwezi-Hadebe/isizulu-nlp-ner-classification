"""Command-line entry point: `uv run isizulu-nlp <command>`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from isizulu_nlp.config import MODELS, Paths, Task, TrainConfig


def _cmd_info(_: argparse.Namespace) -> None:
    paths = Paths()
    print(f"Data folder:    {paths.data_dir}")
    print(f"Outputs folder: {paths.output_dir}")
    print("Models:")
    for key, model_id in MODELS.items():
        print(f"  {key:<10} {model_id}")


def _cmd_download(args: argparse.Namespace) -> None:
    from isizulu_nlp.download import download_all

    downloaded = download_all(Paths(), force=args.force)
    for path in downloaded:
        print(f"Downloaded {path}")
    if not downloaded:
        print("All files already present (use --force to re-download).")


def _cmd_profile(_: argparse.Namespace) -> None:
    from isizulu_nlp.data import SPLITS, read_ner_split, read_topic_split
    from isizulu_nlp.profile import format_ner_profile, profile_ner, profile_topics

    paths = Paths()
    print("MasakhaNER 2.0 (isiZulu)")
    for split in SPLITS:
        print("  " + format_ner_profile(split, profile_ner(read_ner_split(paths.ner_split(split)))))
    print("SIB-200 (isiZulu)")
    for split in SPLITS:
        counts = profile_topics(read_topic_split(paths.topic_split(split)))
        detail = ", ".join(f"{label} {n}" for label, n in sorted(counts.items()))
        print(f"  {split:<6} {sum(counts.values()):>4} sentences ({detail})")


def _cmd_train(args: argparse.Namespace) -> None:
    from isizulu_nlp.train import primary_metric, run_training

    task = Task(args.task)
    for model_key in args.models:
        config = TrainConfig.from_env(task, model_key)
        print(f"Training {task.value} with {config.model_id} (LoRA r={config.lora_r})")
        summary = run_training(config, Paths())
        metric = primary_metric(task)
        print(f"  test {metric}: {summary['test'][metric]:.4f}")


def _cmd_report(_: argparse.Namespace) -> None:
    from isizulu_nlp.report import write_reports

    for path in write_reports(Paths()):
        print(f"Wrote {path}")


def _cmd_predict(args: argparse.Namespace) -> None:
    from isizulu_nlp.predict import NerTagger, TopicClassifier, adapter_dir

    paths = Paths()
    entities = NerTagger(adapter_dir(paths, Task.NER, args.model)).entities(args.text)
    print(f"Entities ({args.model}):")
    for entity in entities:
        prefix = f"  (attached prefix '{entity.prefix}')" if entity.prefix else ""
        print(f"  {entity.label:<5} {entity.text}{prefix}")
    if not entities:
        print("  none found")
    topic_dir = adapter_dir(paths, Task.TOPIC, args.model)
    if topic_dir.exists():
        topic = TopicClassifier(topic_dir).classify(args.text)
        print(f"Topic: {topic.label} ({topic.probabilities[topic.label]:.0%})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="isizulu-nlp", description="isiZulu NER and topic classification with LoRA."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    info = commands.add_parser("info", help="Show configured folders and models")
    info.set_defaults(func=_cmd_info)

    download = commands.add_parser("download", help="Download MasakhaNER 2.0 and SIB-200 (zul)")
    download.add_argument("--force", action="store_true", help="Re-download existing files")
    download.set_defaults(func=_cmd_download)

    profile = commands.add_parser("profile", help="Summarise the downloaded data")
    profile.set_defaults(func=_cmd_profile)

    train = commands.add_parser("train", help="Fine-tune with LoRA and evaluate on test")
    train.add_argument("task", choices=[t.value for t in Task])
    train.add_argument(
        "--models", nargs="+", choices=sorted(MODELS), default=list(MODELS), help="Models to train"
    )
    train.set_defaults(func=_cmd_train)

    predict = commands.add_parser("predict", help="Tag entities and topic in isiZulu text")
    predict.add_argument("text", help="isiZulu text, in quotes")
    predict.add_argument("--model", choices=sorted(MODELS), default="afroxlmr")
    predict.set_defaults(func=_cmd_predict)

    report = commands.add_parser("report", help="Write reports/results.json and results.md")
    report.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
