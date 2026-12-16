"""Turn word-level examples into model inputs.

The tricky part for NER is that a tokenizer splits one isiZulu word into several sub-word
pieces (AfroXLMR turns `neStellenbosch` into `▁ne`, `S`, `tellen`, `bo`, `sch`, while
`Stellenbosch` on its own is a single piece). The label is put
on the first piece of each word and the rest are masked with -100, which the loss and the
metrics both ignore. Predictions are later read back from those same first pieces.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

IGNORE_INDEX = -100


def align_labels_to_subwords(
    word_ids: Sequence[int | None], word_labels: Sequence[int]
) -> list[int]:
    """Label the first sub-word of each word; mask special tokens and continuation pieces."""
    aligned: list[int] = []
    previous: int | None = None
    for word_id in word_ids:
        if word_id is None or word_id == previous:
            aligned.append(IGNORE_INDEX)
        else:
            aligned.append(word_labels[word_id])
        previous = word_id
    return aligned


def first_subword_positions(word_ids: Sequence[int | None]) -> list[int]:
    """Positions of the first sub-word of every word, in word order."""
    positions: list[int] = []
    previous: int | None = None
    for position, word_id in enumerate(word_ids):
        if word_id is not None and word_id != previous:
            positions.append(position)
        previous = word_id
    return positions


def tokenize_ner_batch(batch: dict[str, Any], tokenizer: Any, max_length: int) -> Any:
    """`datasets.map` function: tokenise pre-split words and align their BIO labels."""
    encoded = tokenizer(
        batch["tokens"], is_split_into_words=True, truncation=True, max_length=max_length
    )
    encoded["labels"] = [
        align_labels_to_subwords(encoded.word_ids(i), labels)
        for i, labels in enumerate(batch["ner_tags"])
    ]
    return encoded


def tokenize_topic_batch(batch: dict[str, Any], tokenizer: Any, max_length: int) -> Any:
    """`datasets.map` function: tokenise sentences for topic classification."""
    encoded = tokenizer(batch["text"], truncation=True, max_length=max_length)
    encoded["labels"] = batch["label"]
    return encoded
