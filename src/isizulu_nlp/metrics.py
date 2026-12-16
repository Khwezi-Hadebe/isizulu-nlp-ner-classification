"""Evaluation metrics: entity-level seqeval scores for NER, accuracy and macro F1 for topics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

from isizulu_nlp.preprocessing import IGNORE_INDEX


def logits_to_tag_sequences(
    logits: NDArray[np.floating[Any]], label_ids: NDArray[np.integer[Any]], labels: Sequence[str]
) -> tuple[list[list[str]], list[list[str]]]:
    """Convert token logits and aligned label ids into word-level (gold, predicted) tags.

    Only positions with a real label (the first sub-word of each word) are kept, so the output
    has one tag per word, exactly like the original CoNLL data.
    """
    predicted_ids = logits.argmax(axis=-1)
    gold: list[list[str]] = []
    predicted: list[list[str]] = []
    for pred_row, gold_row in zip(predicted_ids, label_ids, strict=True):
        keep = gold_row != IGNORE_INDEX
        gold.append([labels[i] for i in gold_row[keep]])
        predicted.append([labels[i] for i in pred_row[keep]])
    return gold, predicted


def ner_scores(gold: list[list[str]], predicted: list[list[str]]) -> dict[str, Any]:
    """Strict entity-level precision, recall and F1 (an entity counts only if type and both
    boundaries are right), overall and per entity type."""
    kwargs: dict[str, Any] = {"mode": "strict", "scheme": IOB2, "zero_division": 0}
    report = classification_report(gold, predicted, output_dict=True, **kwargs)
    per_type = {
        label: {"precision": v["precision"], "recall": v["recall"], "f1": v["f1-score"]}
        | {"support": int(v["support"])}
        for label, v in report.items()
        if not label.endswith("avg")
    }
    return {
        "precision": precision_score(gold, predicted, **kwargs),
        "recall": recall_score(gold, predicted, **kwargs),
        "f1": f1_score(gold, predicted, **kwargs),
        "per_type": per_type,
    }


def classification_scores(
    gold: ArrayLike, predicted: ArrayLike, labels: Sequence[str]
) -> dict[str, Any]:
    """Accuracy, macro F1 and per-class F1 for single-label classification."""
    gold_arr = np.asarray(gold)
    pred_arr = np.asarray(predicted)
    per_class: dict[str, float] = {}
    for index, label in enumerate(labels):
        true_pos = int(np.sum((pred_arr == index) & (gold_arr == index)))
        pred_pos = int(np.sum(pred_arr == index))
        actual_pos = int(np.sum(gold_arr == index))
        precision = true_pos / pred_pos if pred_pos else 0.0
        recall = true_pos / actual_pos if actual_pos else 0.0
        denominator = precision + recall
        per_class[label] = 2 * precision * recall / denominator if denominator else 0.0
    return {
        "accuracy": float(np.mean(gold_arr == pred_arr)) if len(gold_arr) else 0.0,
        "macro_f1": float(np.mean(list(per_class.values()))),
        "per_class_f1": per_class,
    }
