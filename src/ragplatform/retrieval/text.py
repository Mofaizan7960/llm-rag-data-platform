"""Text normalisation shared by BM25, the hashing embedder and the mock LLM."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from has have how i if in into is it its
    me my no not of on or our so that the their then there these this to was we what when
    where which who why will with you your am been being did had he her him his she they them
    us would could should about after again all any because before both each few more most
    other some such than too very just also get got""".split()
)


def _stem(token: str) -> str:
    """Tiny suffix stripper (keeps "refunds" ~ "refund", "syncing" ~ "sync")."""
    for suffix in ("ing", "es", "s", "ed"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [_stem(t) for t in tokens]
