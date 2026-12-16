"""isiZulu-specific checks used by the data profile and the error analysis.

isiZulu is agglutinative: prepositions, possessives and the noun-class prefix are written as
part of the word. With a proper noun this shows up as lower-case letters glued to a capital:

    uSibisi      (u- personal prefix)          -> "Sibisi"
    neStellenbosch (na- + i- "and/with")       -> "and Stellenbosch"
    eThekwini    (e- locative "in/at")         -> "in Durban"
    kwiMadrid, kumaPSL, ngoMashi, i-Aegean ...

The entity therefore starts in the middle of a word. Models pre-trained mostly on English see
"Sibisi" far more often than "uSibisi", so I expect these forms to be harder.
"""

from __future__ import annotations

import re

# One to six lower-case letters, an optional hyphen, then an upper-case letter or digit.
# Six letters covers the longest common prefix chains (e.g. "ngase", "ezase").
_ATTACHED_PREFIX = re.compile(r"^([a-z]{1,6})-?(?=[A-Z0-9])")


def attached_prefix(token: str) -> str | None:
    """Return the lower-case prefix glued to a capitalised stem, or None if there is none.

    >>> attached_prefix("neStellenbosch")
    'ne'
    >>> attached_prefix("i-Aegean")
    'i'
    >>> attached_prefix("Stellenbosch") is None
    True
    """
    match = _ATTACHED_PREFIX.match(token)
    return match.group(1) if match else None


def has_attached_prefix(token: str) -> bool:
    return attached_prefix(token) is not None
