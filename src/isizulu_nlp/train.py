"""Fine-tune one model on one task with LoRA, then evaluate on the held-out test split.

Each run writes to `outputs/<task>-<model>/`:

* `adapter/`                 the LoRA adapter, classification head and tokenizer
* `metrics.json`             config, dev and test scores, parameter counts, run time
* `test_predictions.jsonl`   one line per test example with gold and predicted labels

The test split is used once, after training, with the checkpoint that scored best on dev.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset, DatasetDict
from transformers import (
    DataCollatorForTokenClassification,
    DataCollatorWithPadding,
    EvalPrediction,
    Trainer,
    TrainingArguments,
    set_seed,
)

from isizulu_nlp.config import Paths, Task, TrainConfig
from isizulu_nlp.data import labels_for, load_splits
from isizulu_nlp.metrics import classification_scores, logits_to_tag_sequences, ner_scores
from isizulu_nlp.modeling import build_model, load_tokenizer, trainable_parameter_counts
from isizulu_nlp.preprocessing import tokenize_ner_batch, tokenize_topic_batch


def cap_training_set(splits: DatasetDict, max_samples: int | None, seed: int) -> DatasetDict:
    """Optionally keep a random subset of the training split (for quick CPU smoke runs)."""
    if max_samples is None or max_samples >= len(splits["train"]):
        return splits
    capped = DatasetDict(splits)
    capped["train"] = splits["train"].shuffle(seed=seed).select(range(max_samples))
    return capped


def tokenize_splits(splits: DatasetDict, config: TrainConfig, tokenizer: Any) -> DatasetDict:
    function = tokenize_ner_batch if config.task is Task.NER else tokenize_topic_batch
    return splits.map(
        partial(function, tokenizer=tokenizer, max_length=config.max_length),
        batched=True,
        remove_columns=splits["train"].column_names,
    )


def make_compute_metrics(task: Task, labels: list[str]) -> Any:
    """Return the `compute_metrics` callback the Trainer calls after each evaluation."""

    def compute(prediction: EvalPrediction) -> dict[str, float]:
        logits = np.asarray(prediction.predictions)
        label_ids = np.asarray(prediction.label_ids)
        if task is Task.NER:
            gold, predicted = logits_to_tag_sequences(logits, label_ids, labels)
            scores = ner_scores(gold, predicted)
            return {k: float(scores[k]) for k in ("precision", "recall", "f1")}
        scores = classification_scores(label_ids, logits.argmax(axis=-1), labels)
        return {"accuracy": scores["accuracy"], "macro_f1": scores["macro_f1"]}

    return compute


def primary_metric(task: Task) -> str:
    return "f1" if task is Task.NER else "macro_f1"


def training_arguments(config: TrainConfig, checkpoint_dir: Path) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(checkpoint_dir),
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size * 2,
        num_train_epochs=config.epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=primary_metric(config.task),
        greater_is_better=True,
        logging_steps=25,
        report_to=[],
        seed=config.seed,
        dataloader_num_workers=0,
    )


def test_prediction_records(
    task: Task, raw_test: Dataset, logits: np.ndarray[Any, Any], label_ids: np.ndarray[Any, Any]
) -> list[dict[str, Any]]:
    """Pair every raw test example with its gold and predicted labels, as JSON-ready dicts."""
    labels = labels_for(task)
    if task is Task.NER:
        _, predicted = logits_to_tag_sequences(logits, label_ids, labels)
        records = []
        for example, pred_tags in zip(raw_test, predicted, strict=True):
            # Words cut off by truncation get no prediction; count them as "O".
            pad = len(example["tokens"]) - len(pred_tags)
            records.append(
                {
                    "tokens": example["tokens"],
                    "gold": [labels[i] for i in example["ner_tags"]],
                    "predicted": pred_tags + ["O"] * pad,
                    "truncated_words": pad,
                }
            )
        return records
    predicted_ids = logits.argmax(axis=-1)
    return [
        {"text": example["text"], "gold": labels[example["label"]], "predicted": labels[int(p)]}
        for example, p in zip(raw_test, predicted_ids, strict=True)
    ]


def detailed_test_scores(
    task: Task, logits: np.ndarray[Any, Any], label_ids: np.ndarray[Any, Any]
) -> dict[str, Any]:
    """Full test scores, including per entity type or per class, for `metrics.json`."""
    labels = labels_for(task)
    if task is Task.NER:
        return ner_scores(*logits_to_tag_sequences(logits, label_ids, labels))
    return classification_scores(label_ids, logits.argmax(axis=-1), labels)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_training(config: TrainConfig, paths: Paths) -> dict[str, Any]:
    """Train, pick the best dev checkpoint, evaluate on test and save everything."""
    set_seed(config.seed)
    labels = labels_for(config.task)
    run_dir = paths.run_dir(config.task, config.model_key)
    checkpoint_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)

    raw = cap_training_set(load_splits(config.task, paths), config.max_train_samples, config.seed)
    tokenizer = load_tokenizer(config.model_id)
    tokenized = tokenize_splits(raw, config, tokenizer)
    model = build_model(config, labels)
    trainable, total = trainable_parameter_counts(model)

    collator = (
        DataCollatorForTokenClassification(tokenizer)
        if config.task is Task.NER
        else DataCollatorWithPadding(tokenizer)
    )
    trainer = Trainer(
        model=model,
        args=training_arguments(config, checkpoint_dir),
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["dev"],
        data_collator=collator,
        compute_metrics=make_compute_metrics(config.task, labels),
    )

    started = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - started

    dev_metrics = trainer.evaluate()
    test_output = trainer.predict(tokenized["test"])
    test_logits = np.asarray(test_output.predictions)
    test_label_ids = np.asarray(test_output.label_ids)
    records = test_prediction_records(config.task, raw["test"], test_logits, test_label_ids)

    model.save_pretrained(str(run_dir / "adapter"))
    tokenizer.save_pretrained(run_dir / "adapter")
    shutil.rmtree(checkpoint_dir, ignore_errors=True)

    summary: dict[str, Any] = {
        "config": asdict(config) | {"model_id": config.model_id},
        "train_examples": len(raw["train"]),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "train_seconds": round(train_seconds, 1),
        "dev": {k.removeprefix("eval_"): v for k, v in dev_metrics.items()},
        "test": detailed_test_scores(config.task, test_logits, test_label_ids),
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_jsonl(run_dir / "test_predictions.jsonl", records)
    return summary
