from pathlib import Path

import pytest

from isizulu_nlp.config import Paths, Task
from isizulu_nlp.data import (
    NER_LABELS,
    TOPIC_LABELS,
    load_splits,
    ner_to_dataset,
    parse_conll,
    read_topic_split,
)

CONLL = """\
Umdlalo O
wokugcina O
neStellenbosch B-ORG
. O

uSifiso B-PER
Sibisi I-PER
"""


def test_parse_conll_splits_sentences_on_blank_lines() -> None:
    sentences = parse_conll(CONLL.splitlines())
    assert [s.tokens for s in sentences] == [
        ["Umdlalo", "wokugcina", "neStellenbosch", "."],
        ["uSifiso", "Sibisi"],
    ]
    assert sentences[1].tags == ["B-PER", "I-PER"]


def test_parse_conll_tolerates_trailing_blank_lines_and_crlf() -> None:
    sentences = parse_conll(["eGoli B-LOC\r\n", "\n", "\n"])
    assert len(sentences) == 1


def test_parse_conll_rejects_unknown_tags() -> None:
    with pytest.raises(ValueError, match="Line 1"):
        parse_conll(["Thekwini B-CITY"])


def test_ner_dataset_stores_tag_ids() -> None:
    dataset = ner_to_dataset(parse_conll(CONLL.splitlines()))
    assert dataset.features["ner_tags"].feature.names == NER_LABELS
    assert dataset[1]["ner_tags"] == [NER_LABELS.index("B-PER"), NER_LABELS.index("I-PER")]


def test_read_topic_split_handles_quoted_fields(tmp_path: Path) -> None:
    tsv = tmp_path / "train.tsv"
    tsv.write_text(
        'index_id\tcategory\ttext\n1\tsports\t"""Siwinile,"" kusho umqeqeshi."\n',
        encoding="utf-8",
    )
    [example] = read_topic_split(tsv)
    assert example.label == "sports"
    assert example.text == '"Siwinile," kusho umqeqeshi.'
    assert "sports" in TOPIC_LABELS


def test_read_topic_split_rejects_unknown_labels(tmp_path: Path) -> None:
    tsv = tmp_path / "train.tsv"
    tsv.write_text("index_id\tcategory\ttext\n1\tweather\tKuyana.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="weather"):
        read_topic_split(tsv)


def test_load_splits_explains_missing_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ISIZULU_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="make download"):
        load_splits(Task.NER, Paths())
