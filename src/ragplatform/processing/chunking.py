"""Structure-aware chunking for RAG.

Strategy
--------
1. **Split by markdown headings** so a chunk never straddles two topics, and remember the
   heading path (``"Plans and Billing > Refund policy"``).
2. **Recursive character splitting** inside long sections, trying the most meaningful
   separator first (paragraph -> line -> sentence -> word), so splits land on natural
   boundaries.
3. **Overlap** between consecutive chunks of the same section so facts that span a boundary
   are retrievable from either side.
4. **Contextual chunk headers**: the text that gets embedded is prefixed with
   ``"<doc title> > <section>"``. Short chunks such as a table row then still carry their
   topic, which noticeably improves retrieval.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source_type: str  # "doc" | "case"
    title: str
    section: str
    text: str
    embed_text: str
    chunk_index: int
    char_count: int

    def to_dict(self) -> dict:
        return asdict(self)


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Return ``[(heading_path, body), ...]``; the H1 is the document title, not a section."""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            path = " > ".join(h for lvl, h in stack if lvl > 1) or "Overview"
            sections.append((path, body))
        buf.clear()

    for line in markdown.splitlines():
        m = HEADING_RE.match(line)
        if m:
            flush()
            level, heading = len(m.group(1)), m.group(2)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            buf.append(line)
    flush()
    return sections


def _merge(parts: list[str], sep: str, size: int) -> list[str]:
    chunks, current = [], ""
    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = part
    if current:
        chunks.append(current)
    return chunks


def recursive_split(text: str, size: int, separators: list[str] | None = None) -> list[str]:
    """Split ``text`` into pieces of at most ``size`` characters on natural boundaries."""
    separators = SEPARATORS if separators is None else separators
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    for i, sep in enumerate(separators):
        if sep in text:
            pieces: list[str] = []
            for part in _merge(text.split(sep), sep, size):
                if len(part) > size:
                    pieces.extend(recursive_split(part, size, separators[i + 1:]))
                else:
                    pieces.append(part.strip())
            return [p for p in pieces if p]
    # No separator left: hard split.
    return [text[i:i + size] for i in range(0, len(text), size)]


def _with_overlap(pieces: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(pieces) < 2:
        return pieces
    out = [pieces[0]]
    for prev, cur in zip(pieces, pieces[1:], strict=False):
        tail = prev[-overlap:]
        if " " in tail:  # start the overlap on a word boundary
            tail = tail[tail.index(" ") + 1:]
        out.append(f"{tail} {cur}".strip())
    return out


def chunk_markdown(doc_id: str, title: str, markdown: str, size: int = 800,
                   overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, body in split_sections(markdown):
        for piece in _with_overlap(recursive_split(body, size), overlap):
            idx = len(chunks)
            header = f"{title} > {section}"
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::{idx:03d}",
                    doc_id=doc_id,
                    source_type="doc",
                    title=title,
                    section=section,
                    text=piece,
                    embed_text=f"{header}\n\n{piece}",
                    chunk_index=idx,
                    char_count=len(piece),
                )
            )
    return chunks


def case_chunk(ticket_id: str, subject: str, category: str, summary: str,
               resolution: str) -> Chunk:
    """A resolved support ticket as a knowledge-base entry ("similar past cases")."""
    text = f"Issue: {summary}\nResolution: {resolution}"
    title = f"Past case {ticket_id}: {subject}"
    return Chunk(
        chunk_id=f"case::{ticket_id}",
        doc_id=ticket_id,
        source_type="case",
        title=title,
        section=category,
        text=text,
        embed_text=f"Support case ({category}) > {subject}\n\n{text}",
        chunk_index=0,
        char_count=len(text),
    )
