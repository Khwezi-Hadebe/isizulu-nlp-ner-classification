"""Read the raw dataset files into plain Python records and Hugging Face datasets.

Parsing is kept separate from tokenisation (see `preprocessing.py`) so it can be tested
without downloading a tokenizer.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value

from isizulu_nlp.config import Paths, Task

# MasakhaNER 2.0 uses four entity types in the BIO scheme.
NER_LABELS: list[str] = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
    "B-DATE",
    "I-DATE",
]

# SIB-200's seven topic categories.
TOPIC_LABELS: list[str] = [
    "entertainment",
    "geography",
    "health",
    "politics",
    "science/technology",
    "sports",
    "travel",
]

SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class NerSentence:
    tokens: list[str]
    tags: list[str]


@dataclass(frozen=True)
class TopicExample:
    text: str
    label: str


def parse_conll(lines: Iterable[str]) -> list[NerSentence]:
    """Parse CoNLL lines ("token TAG", blank line between sentences) into sentences.

    The token is everything before the last space, the tag is the last field, so tokens are
    taken verbatim. Unknown tags raise, because a silent typo in a tag would quietly corrupt
    the training data.
    """
    sentences: list[NerSentence] = []
    tokens: list[str] = []
    tags: list[str] = []
    for line_number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            if tokens:
                sentences.append(NerSentence(tokens, tags))
                tokens, tags = [], []
            continue
        token, _, tag = line.rpartition(" ")
        if not token or tag not in NER_LABELS:
            raise ValueError(f"Line {line_number}: expected 'token TAG', got {line!r}")
        tokens.append(token)
        tags.append(tag)
    if tokens:
        sentences.append(NerSentence(tokens, tags))
    return sentences


def read_ner_split(path: Path) -> list[NerSentence]:
    with path.open(encoding="utf-8") as handle:
        return parse_conll(handle)


def read_topic_split(path: Path) -> list[TopicExample]:
    """Read a SIB-200 TSV file (columns: index_id, category, text)."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        examples = [TopicExample(text=row["text"], label=row["category"]) for row in rows]
    unknown = {e.label for e in examples} - set(TOPIC_LABELS)
    if unknown:
        raise ValueError(f"{path}: unknown topic labels {sorted(unknown)}")
    return examples


def ner_to_dataset(sentences: list[NerSentence]) -> Dataset:
    features = Features(
        {
            "tokens": Sequence(Value("string")),
            "ner_tags": Sequence(ClassLabel(names=NER_LABELS)),
        }
    )
    label_to_id = {label: i for i, label in enumerate(NER_LABELS)}
    return Dataset.from_dict(
        {
            "tokens": [s.tokens for s in sentences],
            "ner_tags": [[label_to_id[t] for t in s.tags] for s in sentences],
        },
        features=features,
    )


def topic_to_dataset(examples: list[TopicExample]) -> Dataset:
    features = Features({"text": Value("string"), "label": ClassLabel(names=TOPIC_LABELS)})
    label_to_id = {label: i for i, label in enumerate(TOPIC_LABELS)}
    return Dataset.from_dict(
        {
            "text": [e.text for e in examples],
            "label": [label_to_id[e.label] for e in examples],
        },
        features=features,
    )


def load_splits(task: Task, paths: Paths) -> DatasetDict:
    """Load train/dev/test for a task from `data/raw`, with a clear hint if not downloaded."""
    split_path = paths.ner_split if task is Task.NER else paths.topic_split
    missing = [str(split_path(s)) for s in SPLITS if not split_path(s).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {', '.join(missing)}. Run `make download` first.")
    if task is Task.NER:
        return DatasetDict({s: ner_to_dataset(read_ner_split(split_path(s))) for s in SPLITS})
    return DatasetDict({s: topic_to_dataset(read_topic_split(split_path(s))) for s in SPLITS})


def labels_for(task: Task) -> list[str]:
    return NER_LABELS if task is Task.NER else TOPIC_LABELS
