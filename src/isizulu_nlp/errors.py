"""Entity-level error analysis for NER predictions.

Every gold entity the model did not get exactly right, and every predicted entity with no
gold counterpart, is put into one category:

* type        right boundaries, wrong entity type      (ORG predicted as PER)
* boundary    right type, wrong boundaries             (only "Sifiso" of "Sifiso Sibisi")
* both        overlaps a prediction, wrong type and boundaries
* missed      no predicted entity overlaps it at all
* spurious    predicted entity that overlaps no gold entity

Each record also notes whether the gold entity's first word carries an attached isiZulu
prefix (`uSibisi`, `eThekwini`), so recall can be compared between prefixed and bare names.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from isizulu_nlp.morphology import has_attached_prefix
from isizulu_nlp.spans import Span, extract_spans


class ErrorType(StrEnum):
    TYPE = "type"
    BOUNDARY = "boundary"
    BOTH = "both"
    MISSED = "missed"
    SPURIOUS = "spurious"


@dataclass(frozen=True)
class NerExample:
    tokens: list[str]
    gold: list[str]
    predicted: list[str]


@dataclass(frozen=True)
class EntityError:
    sentence_index: int
    error_type: ErrorType
    gold: Span | None
    predicted: Span | None
    gold_text: str
    predicted_text: str
    prefixed: bool  # whether the gold entity (or the spurious prediction) starts with a prefix


@dataclass
class ErrorSummary:
    """Totals for one model's test predictions.

    Gold entities are counted per (entity type, has attached prefix) group, because the mix
    of types differs a lot between prefixed and bare names: most DATEs are bare ("izolo",
    "14 May") while most LOCs are prefixed ("eThekwini"). Comparing prefixed with bare recall
    only makes sense within one type.
    """

    gold_by_group: Counter[tuple[str, bool]] = field(default_factory=Counter)
    correct_by_group: Counter[tuple[str, bool]] = field(default_factory=Counter)
    errors: list[EntityError] = field(default_factory=list)

    @property
    def gold_entities(self) -> int:
        return sum(self.gold_by_group.values())

    @property
    def correct(self) -> int:
        return sum(self.correct_by_group.values())

    @property
    def gold_prefixed(self) -> int:
        return sum(n for (_, prefixed), n in self.gold_by_group.items() if prefixed)

    @property
    def counts(self) -> Counter[ErrorType]:
        return Counter(e.error_type for e in self.errors)

    def recall(self, label: str | None = None, prefixed: bool | None = None) -> float:
        """Exact-match recall, optionally restricted to one type and/or prefix status."""

        def selected(group: tuple[str, bool]) -> bool:
            return (label is None or group[0] == label) and (
                prefixed is None or group[1] == prefixed
            )

        gold = sum(n for g, n in self.gold_by_group.items() if selected(g))
        correct = sum(n for g, n in self.correct_by_group.items() if selected(g))
        return correct / gold if gold else 0.0

    @property
    def recall_prefixed(self) -> float:
        return self.recall(prefixed=True)

    @property
    def recall_bare(self) -> float:
        return self.recall(prefixed=False)

    def type_confusions(self) -> Counter[tuple[str, str]]:
        """(gold type, predicted type) pairs for errors where both spans exist."""
        return Counter(
            (e.gold.label, e.predicted.label)
            for e in self.errors
            if e.gold and e.predicted and e.gold.label != e.predicted.label
        )


def _text(tokens: Sequence[str], span: Span | None) -> str:
    return " ".join(tokens[span.start : span.end + 1]) if span else ""


def classify_gold_error(gold: Span, predicted: Sequence[Span]) -> tuple[ErrorType, Span | None]:
    """Categorise a gold entity that has no exact match among the predictions."""
    overlapping = [p for p in predicted if p.overlaps(gold)]
    if not overlapping:
        return ErrorType.MISSED, None
    for candidate in overlapping:
        if (candidate.start, candidate.end) == (gold.start, gold.end):
            return ErrorType.TYPE, candidate
    same_type = [p for p in overlapping if p.label == gold.label]
    if same_type:
        return ErrorType.BOUNDARY, same_type[0]
    return ErrorType.BOTH, overlapping[0]


def analyse_sentence(index: int, example: NerExample, summary: ErrorSummary) -> None:
    gold_spans = extract_spans(example.gold)
    pred_spans = extract_spans(example.predicted)
    exact = set(gold_spans) & set(pred_spans)

    for gold in gold_spans:
        prefixed = has_attached_prefix(example.tokens[gold.start])
        summary.gold_by_group[(gold.label, prefixed)] += 1
        if gold in exact:
            summary.correct_by_group[(gold.label, prefixed)] += 1
            continue
        error_type, matched = classify_gold_error(gold, pred_spans)
        summary.errors.append(
            EntityError(
                index,
                error_type,
                gold,
                matched,
                _text(example.tokens, gold),
                _text(example.tokens, matched),
                prefixed,
            )
        )

    for pred in pred_spans:
        if not any(pred.overlaps(g) for g in gold_spans):
            summary.errors.append(
                EntityError(
                    index,
                    ErrorType.SPURIOUS,
                    None,
                    pred,
                    "",
                    _text(example.tokens, pred),
                    has_attached_prefix(example.tokens[pred.start]),
                )
            )


def analyse(examples: Iterable[NerExample]) -> ErrorSummary:
    summary = ErrorSummary()
    for index, example in enumerate(examples):
        analyse_sentence(index, example, summary)
    return summary
