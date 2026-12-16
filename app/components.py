"""Small HTML building blocks for the demo app. Pure functions, so they are unit-tested."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

from app.theme import ENTITY_COLOURS
from isizulu_nlp.predict import Entity


def entity_chip(words: Sequence[str], entity: Entity) -> str:
    """One highlighted entity; an attached prefix is shown in italics before the name."""
    background, text = ENTITY_COLOURS.get(entity.label, ENTITY_COLOURS["ORG"])
    first = words[entity.start]
    rest = " ".join(words[entity.start + 1 : entity.end + 1])
    if entity.prefix:
        stem = first[len(entity.prefix) :].lstrip("-")
        head = f'<span class="prefix">{escape(entity.prefix)}</span>{escape(stem)}'
    else:
        head = escape(first)
    body = f"{head} {escape(rest)}" if rest else head
    return (
        f'<span class="ent" style="background:{background};color:{text}">'
        f'{body}<span class="tag">{escape(entity.label)}</span></span>'
    )


def highlight_entities(words: Sequence[str], entities: Sequence[Entity]) -> str:
    """The whole sentence with entities replaced by coloured chips."""
    starts = {e.start: e for e in entities}
    parts: list[str] = []
    index = 0
    while index < len(words):
        entity = starts.get(index)
        if entity:
            parts.append(entity_chip(words, entity))
            index = entity.end + 1
        else:
            parts.append(escape(words[index]))
            index += 1
    return f'<div class="tagged">{" ".join(parts)}</div>'


def metric_card(label: str, value: str, caption: str = "", accent: bool = False) -> str:
    value_class = "metric-value metric-accent" if accent else "metric-value"
    return (
        f'<div class="glass"><div class="metric-label">{escape(label)}</div>'
        f'<div class="{value_class}">{escape(value)}</div>'
        f'<div class="metric-caption">{escape(caption)}</div></div>'
    )


def empty_state(message: str, command: str) -> str:
    return f'<div class="empty">{escape(message)} Run <code>{escape(command)}</code>.</div>'
