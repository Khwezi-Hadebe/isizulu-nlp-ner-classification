"""Run a trained LoRA adapter on new isiZulu text.

Used by the `predict` CLI command and the Streamlit demo. Loading is separated from the pure
post-processing functions (`words_from_text`, `tags_from_logits`, `entities_from_tags`) so the
latter can be unit-tested without a model.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from peft import PeftModel

from isizulu_nlp.config import Paths, Task
from isizulu_nlp.data import labels_for
from isizulu_nlp.modeling import load_base_model, load_tokenizer
from isizulu_nlp.morphology import attached_prefix
from isizulu_nlp.preprocessing import first_subword_positions
from isizulu_nlp.spans import extract_spans

# A word is letters/digits, optionally joined by hyphens or apostrophes (keeps "i-Aegean" and
# "ngo-2010" whole, as in MasakhaNER). Any other non-space character is its own token.
_WORD = re.compile(r"\w+(?:[-'\u2019]\w+)*|[^\w\s]")


@dataclass(frozen=True)
class Entity:
    text: str
    label: str
    start: int  # first word index
    end: int  # last word index, inclusive
    prefix: str | None  # attached isiZulu prefix on the first word, if any


@dataclass(frozen=True)
class TopicPrediction:
    label: str
    probabilities: dict[str, float]


def words_from_text(text: str) -> list[str]:
    """Split raw text into words and punctuation the way the CoNLL training data is split."""
    return _WORD.findall(text)


def tags_from_logits(
    logits: NDArray[np.floating[Any]], word_ids: Sequence[int | None], labels: Sequence[str]
) -> list[str]:
    """One BIO tag per word, read from the first sub-word of each word."""
    return [labels[int(logits[p].argmax())] for p in first_subword_positions(word_ids)]


def entities_from_tags(words: Sequence[str], tags: Sequence[str]) -> list[Entity]:
    return [
        Entity(
            text=" ".join(words[span.start : span.end + 1]),
            label=span.label,
            start=span.start,
            end=span.end,
            prefix=attached_prefix(words[span.start]),
        )
        for span in extract_spans(tags)
    ]


def adapter_dir(paths: Paths, task: Task, model_key: str) -> Path:
    return paths.run_dir(task, model_key) / "adapter"


def load_adapter(task: Task, directory: Path) -> tuple[Any, Any]:
    """Load the base model named in the adapter config, attach the adapter, set eval mode."""
    if not (directory / "adapter_config.json").exists():
        raise FileNotFoundError(f"No trained adapter in {directory}. Run `make train` first.")
    base_id = json.loads((directory / "adapter_config.json").read_text())["base_model_name_or_path"]
    base = load_base_model(task, base_id, labels_for(task))
    model = PeftModel.from_pretrained(base, str(directory))
    model.eval()
    return model, load_tokenizer(str(directory))


class NerTagger:
    """Tag isiZulu text with PER, ORG, LOC and DATE entities."""

    def __init__(self, directory: Path) -> None:
        self.model, self.tokenizer = load_adapter(Task.NER, directory)
        self.labels = labels_for(Task.NER)

    def tag(self, text: str) -> tuple[list[str], list[str]]:
        """Return (words, BIO tags) for the text."""
        words = words_from_text(text)
        if not words:
            return [], []
        encoded = self.tokenizer(
            words, is_split_into_words=True, truncation=True, return_tensors="pt"
        )
        with torch.no_grad():
            logits = self.model(**encoded).logits[0].numpy()
        tags = tags_from_logits(logits, encoded.word_ids(0), self.labels)
        return words, tags + ["O"] * (len(words) - len(tags))

    def entities(self, text: str) -> list[Entity]:
        return entities_from_tags(*self.tag(text))


class TopicClassifier:
    """Assign one of SIB-200's seven topics to an isiZulu sentence."""

    def __init__(self, directory: Path) -> None:
        self.model, self.tokenizer = load_adapter(Task.TOPIC, directory)
        self.labels = labels_for(Task.TOPIC)

    def classify(self, text: str) -> TopicPrediction:
        encoded = self.tokenizer(text, truncation=True, return_tensors="pt")
        with torch.no_grad():
            probabilities = torch.softmax(self.model(**encoded).logits[0], dim=-1).numpy()
        ranked = {label: float(p) for label, p in zip(self.labels, probabilities, strict=True)}
        return TopicPrediction(label=max(ranked, key=ranked.__getitem__), probabilities=ranked)
