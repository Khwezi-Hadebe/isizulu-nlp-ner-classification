from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from isizulu_nlp.config import Paths, Task, TrainConfig
from isizulu_nlp.data import TOPIC_LABELS
from isizulu_nlp.predict import (
    Entity,
    NerTagger,
    TopicClassifier,
    adapter_dir,
    entities_from_tags,
    tags_from_logits,
    words_from_text,
)
from isizulu_nlp.train import run_training


def test_words_from_text_keeps_hyphenated_prefixes_and_splits_punctuation() -> None:
    assert words_from_text("UNomvula uzalwe ngo-1994 eSoweto, e-Gauteng.") == [
        "UNomvula",
        "uzalwe",
        "ngo-1994",
        "eSoweto",
        ",",
        "e-Gauteng",
        ".",
    ]


def test_tags_from_logits_reads_first_subword_of_each_word() -> None:
    labels = ["O", "B-PER", "I-PER"]
    # <s> uSi fiso Sibisi </s>: word 0 has two pieces, word 1 has one.
    logits = np.array([[9, 0, 0], [0, 9, 0], [9, 0, 0], [0, 0, 9], [9, 0, 0]], dtype=float)
    assert tags_from_logits(logits, [None, 0, 0, 1, None], labels) == ["B-PER", "I-PER"]


def test_entities_from_tags_records_attached_prefix() -> None:
    words = ["Bazodlala", "neMamelodi", "Sundowns", "ngoMgqibelo", "."]
    tags = ["O", "B-ORG", "I-ORG", "B-DATE", "O"]
    assert entities_from_tags(words, tags) == [
        Entity("neMamelodi Sundowns", "ORG", 1, 2, "ne"),
        Entity("ngoMgqibelo", "DATE", 3, 3, "ngo"),
    ]


def test_missing_adapter_gives_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make train"):
        NerTagger(tmp_path / "nothing-here")


def test_trained_tiny_adapters_load_and_predict(tiny_env: Paths) -> None:
    for task in Task:
        config = replace(TrainConfig(task=task, model_key="tiny"), epochs=1, batch_size=2)
        run_training(config, tiny_env)

    tagger = NerTagger(adapter_dir(tiny_env, Task.NER, "tiny"))
    words, tags = tagger.tag("uZuma ukhulume eGoli.")
    assert words == ["uZuma", "ukhulume", "eGoli", "."]
    assert len(tags) == len(words)
    assert tagger.tag("   ") == ([], [])

    topic = TopicClassifier(adapter_dir(tiny_env, Task.TOPIC, "tiny")).classify("IChiefs iwine.")
    assert topic.label in TOPIC_LABELS
    assert sum(topic.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
