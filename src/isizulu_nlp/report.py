"""Collect the trained runs into `reports/results.json` and `reports/results.md`.

The JSON file is small and committed, so the README tables and the demo app can show results
without anyone having to retrain. Large artefacts (adapters, full predictions) stay in
`outputs/`, which is git-ignored.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from isizulu_nlp.config import MODELS, Paths, Task
from isizulu_nlp.errors import EntityError, ErrorSummary, ErrorType, NerExample, analyse
from isizulu_nlp.spans import extract_spans

EXAMPLES_PER_TYPE = 6
TYPES = ("PER", "ORG", "LOC", "DATE")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_ner_examples(run_dir: Path) -> list[NerExample]:
    return [
        NerExample(r["tokens"], r["gold"], r["predicted"])
        for r in read_jsonl(run_dir / "test_predictions.jsonl")
    ]


def error_to_dict(error: EntityError, examples: list[NerExample]) -> dict[str, Any]:
    return {
        "type": error.error_type.value,
        "sentence": " ".join(examples[error.sentence_index].tokens),
        "gold": error.gold_text,
        "gold_label": error.gold.label if error.gold else None,
        "predicted": error.predicted_text,
        "predicted_label": error.predicted.label if error.predicted else None,
        "prefixed": error.prefixed,
    }


def summarise_errors(summary: ErrorSummary, examples: list[NerExample]) -> dict[str, Any]:
    by_type: dict[str, list[dict[str, Any]]] = {t.value: [] for t in ErrorType}
    for error in summary.errors:
        bucket = by_type[error.error_type.value]
        if len(bucket) < EXAMPLES_PER_TYPE:
            bucket.append(error_to_dict(error, examples))
    return {
        "gold_entities": summary.gold_entities,
        "correct": summary.correct,
        "counts": {t.value: summary.counts.get(t, 0) for t in ErrorType},
        "gold_prefixed": summary.gold_prefixed,
        "recall_prefixed": summary.recall_prefixed,
        "recall_bare": summary.recall_bare,
        "recall_by_type": {
            label: {
                "prefixed": summary.recall(label, prefixed=True),
                "bare": summary.recall(label, prefixed=False),
                "prefixed_count": summary.gold_by_group[(label, True)],
                "bare_count": summary.gold_by_group[(label, False)],
            }
            for label in TYPES
        },
        "type_confusions": [
            {"gold": g, "predicted": p, "count": n}
            for (g, p), n in summary.type_confusions().most_common(8)
        ],
        "examples": by_type,
    }


def correct_entities(examples: list[NerExample]) -> set[tuple[int, int, int, str]]:
    """(sentence, start, end, label) of every exactly-correct gold entity."""
    found: set[tuple[int, int, int, str]] = set()
    for index, example in enumerate(examples):
        predicted = set(extract_spans(example.predicted))
        for span in extract_spans(example.gold):
            if span in predicted:
                found.add((index, span.start, span.end, span.label))
    return found


def model_disagreements(
    afro: list[NerExample], xlmr: list[NerExample], limit: int = 8
) -> dict[str, Any]:
    """Entities exactly one of the two models gets right, with a few examples of each."""
    afro_right, xlmr_right = correct_entities(afro), correct_entities(xlmr)

    def describe(keys: set[tuple[int, int, int, str]]) -> list[dict[str, str]]:
        rows = []
        for index, start, end, label in sorted(keys)[:limit]:
            tokens = afro[index].tokens
            rows.append(
                {
                    "entity": " ".join(tokens[start : end + 1]),
                    "label": label,
                    "sentence": " ".join(tokens),
                }
            )
        return rows

    only_afro, only_xlmr = afro_right - xlmr_right, xlmr_right - afro_right
    return {
        "only_afroxlmr": len(only_afro),
        "only_xlmr": len(only_xlmr),
        "only_afroxlmr_examples": describe(only_afro),
        "only_xlmr_examples": describe(only_xlmr),
    }


def topic_confusions(run_dir: Path) -> list[dict[str, Any]]:
    records = read_jsonl(run_dir / "test_predictions.jsonl")
    pairs = Counter((r["gold"], r["predicted"]) for r in records if r["gold"] != r["predicted"])
    return [{"gold": g, "predicted": p, "count": n} for (g, p), n in pairs.most_common(8)]


def collect_results(paths: Paths) -> dict[str, Any]:
    """Gather metrics and analyses for every run found in `outputs/`."""
    results: dict[str, Any] = {"ner": {}, "topic": {}}
    ner_examples: dict[str, list[NerExample]] = {}
    for task in Task:
        for model_key in MODELS:
            run_dir = paths.run_dir(task, model_key)
            if not (run_dir / "metrics.json").exists():
                continue
            entry = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            if task is Task.NER:
                examples = load_ner_examples(run_dir)
                ner_examples[model_key] = examples
                entry["errors"] = summarise_errors(analyse(examples), examples)
            else:
                entry["confusions"] = topic_confusions(run_dir)
            results[task.value][model_key] = entry
    if {"afroxlmr", "xlmr"} <= ner_examples.keys():
        results["ner_disagreements"] = model_disagreements(
            ner_examples["afroxlmr"], ner_examples["xlmr"]
        )
    return results


def _pct(value: float) -> str:
    return f"{100 * value:.1f}"


def render_markdown(results: dict[str, Any]) -> str:
    """A compact Markdown summary of the results (copied into the README by hand)."""
    lines = ["# Results", "", "Generated by `make report` from `outputs/`.", ""]
    ner = results.get("ner", {})
    if ner:
        lines += [
            "## NER (MasakhaNER 2.0 isiZulu test set, strict entity-level)",
            "",
            "| Model | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 | DATE F1 "
            "| Recall, prefixed | Recall, bare | Train examples | Epochs | Train time |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for key, run in ner.items():
            test, per_type, errors = run["test"], run["test"].get("per_type", {}), run["errors"]
            type_f1 = [_pct(per_type[t]["f1"]) if t in per_type else "n/a" for t in TYPES]
            lines.append(
                f"| {key} | {_pct(test['precision'])} | {_pct(test['recall'])} "
                f"| {_pct(test['f1'])} | {' | '.join(type_f1)} "
                f"| {_pct(errors['recall_prefixed'])} | {_pct(errors['recall_bare'])} "
                f"| {run['train_examples']} | {run['config']['epochs']:g} "
                f"| {run['train_seconds'] / 60:.0f} min |"
            )
        lines += ["", "### Error categories (test set)", ""]
        lines += ["| Model | " + " | ".join(t.value for t in ErrorType) + " |"]
        lines += ["| --- |" + " --- |" * len(ErrorType)]
        for key, run in ner.items():
            counts = run["errors"]["counts"]
            lines.append(f"| {key} | " + " | ".join(str(counts[t.value]) for t in ErrorType) + " |")
        lines += [
            "",
            "### Recall on prefixed vs bare names, within each entity type",
            "",
            "| Model | Type | Prefixed (n) | Recall, prefixed | Bare (n) | Recall, bare | Gap |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for key, run in ner.items():
            for label, row in run["errors"]["recall_by_type"].items():
                gap = 100 * (row["bare"] - row["prefixed"])
                lines.append(
                    f"| {key} | {label} | {row['prefixed_count']} | {_pct(row['prefixed'])} "
                    f"| {row['bare_count']} | {_pct(row['bare'])} | {gap:+.1f} |"
                )
    disagreements = results.get("ner_disagreements")
    if disagreements:
        lines += [
            "",
            f"Entities only AfroXLMR gets right: {disagreements['only_afroxlmr']}. "
            f"Only XLM-R: {disagreements['only_xlmr']}.",
        ]
    topic = results.get("topic", {})
    if topic:
        lines += [
            "",
            "## Topic classification (SIB-200 isiZulu test set)",
            "",
            "| Model | Accuracy | Macro F1 | Train examples | Epochs | Train time |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for key, run in topic.items():
            test = run["test"]
            lines.append(
                f"| {key} | {_pct(test['accuracy'])} | {_pct(test['macro_f1'])} "
                f"| {run['train_examples']} | {run['config']['epochs']:g} "
                f"| {run['train_seconds'] / 60:.0f} min |"
            )
    return "\n".join(lines) + "\n"


def write_reports(paths: Paths) -> list[Path]:
    results = collect_results(paths)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = paths.reports_dir / "results.json"
    md_path = paths.reports_dir / "results.md"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", "utf-8")
    md_path.write_text(render_markdown(results), encoding="utf-8")
    return [json_path, md_path]
