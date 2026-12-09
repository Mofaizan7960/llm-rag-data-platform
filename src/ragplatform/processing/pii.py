"""PII detection and redaction.

Free text is redacted in the silver layer, *before* any data reaches an LLM, an embedding
model or the vector store. This is a data-governance requirement: the gold layer, prompts
and the knowledge base never contain raw personal data.

The detector is rule-based (regex + Luhn checksum for card numbers) plus *contextual*
redaction of names we already know from structured columns. A production system would add
an NER model (e.g. Microsoft Presidio) for names and addresses that are not known upfront.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

SECRET_RE = re.compile(r"\b(?:acme|sk|pk|ghp|xox[bp])_[A-Za-z0-9_\-]{16,}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}\b")
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")


@dataclass
class RedactionResult:
    text: str
    counts: Counter = field(default_factory=Counter)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def luhn_valid(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


def redact(text: str | None, known_names: Iterable[str] = ()) -> RedactionResult:
    """Replace PII with typed placeholders such as ``[EMAIL]`` and count what was found."""
    if not isinstance(text, str) or not text:
        return RedactionResult("")
    counts: Counter = Counter()

    def _sub(pattern: re.Pattern, label: str, value: str, check=None) -> str:
        def repl(m: re.Match) -> str:
            if check is not None and not check(m.group(0)):
                return m.group(0)
            counts[label] += 1
            return f"[{label}]"

        return pattern.sub(repl, value)

    # Order matters: secrets and emails first so their digits are not mistaken for phones.
    out = _sub(SECRET_RE, "SECRET", text)
    out = _sub(EMAIL_RE, "EMAIL", out)
    out = _sub(CARD_RE, "CARD", out, check=luhn_valid)
    out = _sub(IPV4_RE, "IP", out)
    out = _sub(PHONE_RE, "PHONE", out)

    for name in known_names:
        if not name or len(name.strip()) < 3:
            continue
        parts = [re.escape(p) for p in name.split() if len(p) >= 3]
        # Full name first, then individual parts (e.g. a signature with the first name only).
        for token in [re.escape(name.strip()), *parts]:
            pattern = re.compile(rf"\b{token}\b", re.IGNORECASE)
            out, n = pattern.subn("[NAME]", out)
            if n:
                counts["NAME"] += n
    return RedactionResult(out, counts)


def contains_pii(text: str | None) -> bool:
    if not isinstance(text, str) or not text:
        return False
    if EMAIL_RE.search(text) or SECRET_RE.search(text) or PHONE_RE.search(text):
        return True
    return any(luhn_valid(m.group(0)) for m in CARD_RE.finditer(text))
