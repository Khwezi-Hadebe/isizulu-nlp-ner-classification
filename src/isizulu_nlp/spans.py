"""Entity spans from BIO tag sequences.

seqeval's own span extractor is used so that the error analysis counts entities exactly the
way the reported F1 score does.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from seqeval.metrics.sequence_labeling import get_entities


@dataclass(frozen=True, order=True)
class Span:
    """An entity covering words `start` to `end` inclusive."""

    start: int
    end: int
    label: str

    def overlaps(self, other: Span) -> bool:
        return self.start <= other.end and other.start <= self.end


def extract_spans(tags: Sequence[str]) -> list[Span]:
    return sorted(Span(start, end, label) for label, start, end in get_entities(list(tags)))
