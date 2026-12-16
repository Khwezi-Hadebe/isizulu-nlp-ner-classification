"""Describe the downloaded data: split sizes, label balance and attached-prefix entities."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from isizulu_nlp.data import NerSentence, TopicExample
from isizulu_nlp.morphology import has_attached_prefix
from isizulu_nlp.spans import extract_spans


@dataclass
class NerProfile:
    sentences: int = 0
    tokens: int = 0
    entities: Counter[str] = field(default_factory=Counter)
    prefixed_entities: int = 0

    @property
    def total_entities(self) -> int:
        return sum(self.entities.values())

    @property
    def prefixed_share(self) -> float:
        return self.prefixed_entities / self.total_entities if self.total_entities else 0.0


def profile_ner(sentences: list[NerSentence]) -> NerProfile:
    """Count entities by type, and how many start with a prefix glued to the name."""
    result = NerProfile(sentences=len(sentences))
    for sentence in sentences:
        result.tokens += len(sentence.tokens)
        for span in extract_spans(sentence.tags):
            result.entities[span.label] += 1
            if has_attached_prefix(sentence.tokens[span.start]):
                result.prefixed_entities += 1
    return result


def profile_topics(examples: list[TopicExample]) -> Counter[str]:
    return Counter(e.label for e in examples)


def format_ner_profile(split: str, profile: NerProfile) -> str:
    by_type = ", ".join(f"{label} {n}" for label, n in sorted(profile.entities.items()))
    return (
        f"{split:<6} {profile.sentences:>5} sentences, {profile.tokens:>6} tokens, "
        f"{profile.total_entities:>5} entities ({by_type}); "
        f"{profile.prefixed_share:.0%} start with an attached prefix"
    )
