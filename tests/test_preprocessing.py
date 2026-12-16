from typing import Any

from isizulu_nlp.preprocessing import (
    IGNORE_INDEX,
    align_labels_to_subwords,
    first_subword_positions,
    tokenize_ner_batch,
)

# <s> ▁ne S tellen bo sch . </s>: the word "neStellenbosch" plus "." as word 1.
WORD_IDS = [None, 0, 0, 0, 0, 0, 1, None]


def test_only_first_subword_of_each_word_is_labelled() -> None:
    assert align_labels_to_subwords(WORD_IDS, [3, 0]) == [
        IGNORE_INDEX,
        3,
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        0,
        IGNORE_INDEX,
    ]


def test_first_subword_positions_match_labelled_positions() -> None:
    assert first_subword_positions(WORD_IDS) == [1, 6]


class FakeEncoding(dict[str, Any]):
    def __init__(self, word_ids: list[list[int | None]]) -> None:
        super().__init__(input_ids=[[0] * len(w) for w in word_ids])
        self._word_ids = word_ids

    def word_ids(self, index: int) -> list[int | None]:
        return self._word_ids[index]


def test_tokenize_ner_batch_adds_aligned_labels() -> None:
    def tokenizer(words: list[list[str]], **_: Any) -> FakeEncoding:
        return FakeEncoding([WORD_IDS for _ in words])

    batch = {"tokens": [["neStellenbosch", "."]], "ner_tags": [[3, 0]]}
    encoded = tokenize_ner_batch(batch, tokenizer, max_length=16)
    assert encoded["labels"] == [align_labels_to_subwords(WORD_IDS, [3, 0])]
