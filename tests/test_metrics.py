from typing import Any

import numpy as np
import pytest

from isizulu_nlp.data import NER_LABELS
from isizulu_nlp.metrics import classification_scores, logits_to_tag_sequences, ner_scores
from isizulu_nlp.preprocessing import IGNORE_INDEX


def one_hot(ids: list[int], width: int) -> np.ndarray[Any, Any]:
    return np.eye(width)[ids]


def test_logits_to_tags_keeps_only_labelled_positions() -> None:
    b_per, i_per, o = NER_LABELS.index("B-PER"), NER_LABELS.index("I-PER"), 0
    logits = one_hot([o, b_per, o, i_per, o], len(NER_LABELS))[None, :, :]
    labels = np.array([[IGNORE_INDEX, b_per, IGNORE_INDEX, i_per, IGNORE_INDEX]])
    gold, predicted = logits_to_tag_sequences(logits, labels, NER_LABELS)
    assert gold == [["B-PER", "I-PER"]]
    assert predicted == [["B-PER", "I-PER"]]


def test_ner_scores_are_strict_about_boundaries() -> None:
    gold = [["B-PER", "I-PER", "O", "B-LOC"]]
    predicted = [["B-PER", "O", "O", "B-LOC"]]  # PER boundary wrong, LOC right
    scores = ner_scores(gold, predicted)
    assert scores["precision"] == pytest.approx(0.5)
    assert scores["recall"] == pytest.approx(0.5)
    assert scores["per_type"]["LOC"]["f1"] == pytest.approx(1.0)
    assert scores["per_type"]["PER"]["f1"] == pytest.approx(0.0)
    assert scores["per_type"]["PER"]["support"] == 1


def test_classification_scores() -> None:
    labels = ["a", "b", "c"]
    scores = classification_scores([0, 0, 1, 2], [0, 1, 1, 2], labels)
    assert scores["accuracy"] == pytest.approx(0.75)
    # a: P=1, R=0.5 -> 0.667; b: P=0.5, R=1 -> 0.667; c: 1.0
    assert scores["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
