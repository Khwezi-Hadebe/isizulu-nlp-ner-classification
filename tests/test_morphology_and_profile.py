import pytest

from isizulu_nlp.data import NerSentence
from isizulu_nlp.morphology import attached_prefix
from isizulu_nlp.profile import profile_ner
from isizulu_nlp.spans import Span, extract_spans


@pytest.mark.parametrize(
    ("token", "prefix"),
    [
        ("uSibisi", "u"),
        ("neStellenbosch", "ne"),
        ("eThekwini", "e"),
        ("kumaPSL", "kuma"),
        ("i-Aegean", "i"),
        ("ngo-2010", "ngo"),
        ("EBuhleni", "e"),
        ("UMongameli", "u"),
        ("ANC", None),
        ("KwaZulu", None),
        ("Sibisi", None),
        ("umdlalo", None),
        ("2010", None),
    ],
)
def test_attached_prefix(token: str, prefix: str | None) -> None:
    assert attached_prefix(token) == prefix


def test_extract_spans_uses_bio_boundaries() -> None:
    tags = ["B-PER", "I-PER", "O", "B-LOC", "B-LOC"]
    assert extract_spans(tags) == [Span(0, 1, "PER"), Span(3, 3, "LOC"), Span(4, 4, "LOC")]


def test_span_overlap() -> None:
    assert Span(0, 2, "PER").overlaps(Span(2, 3, "ORG"))
    assert not Span(0, 1, "PER").overlaps(Span(2, 3, "PER"))


def test_profile_counts_prefixed_entities() -> None:
    sentences = [
        NerSentence(["uSifiso", "Sibisi", "useThekwini"], ["B-PER", "I-PER", "O"]),
        NerSentence(["Durban", "neStellenbosch"], ["B-LOC", "B-ORG"]),
    ]
    profile = profile_ner(sentences)
    assert profile.total_entities == 3
    assert profile.prefixed_entities == 2
    assert profile.entities["ORG"] == 1
    assert profile.prefixed_share == pytest.approx(2 / 3)
