"""Chunking.

**M1 baseline: paragraph windows.** This is deliberately not the final chunker — M2
replaces it with tree-sitter so that a function is never split across chunks. It is
kept because it is the honest baseline the book measures against: most tutorials stop
here, and chapter 5 needs the numbers that show why stopping here is not enough.

Rules (all deterministic, all covered by tests):

* A chunk boundary prefers a blank line, then a line, never inside a line.
* A paragraph larger than ``max_chars`` is split on line boundaries.
* Small consecutive paragraphs are merged while the result stays under ``max_chars``
  and until it reaches ``min_chars``.
* Line numbers are 1-based and inclusive, so a chunk maps back to ``file:line``.
"""

from __future__ import annotations

import hashlib

DEFAULT_MAX_CHARS = 1200
DEFAULT_MIN_CHARS = 120


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_paragraphs(text: str) -> list[tuple[int, int, str]]:
    """Split on blank lines. Returns ``(start_line, end_line, body)``, 1-based."""
    paragraphs: list[tuple[int, int, str]] = []
    buf: list[str] = []
    start = 0

    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            if buf:
                paragraphs.append((start, idx - 1, "\n".join(buf)))
                buf = []
            continue
        if not buf:
            start = idx
        buf.append(line)

    if buf:
        # the last content line, not "count of newlines + 1": a file ending in a
        # trailing newline would otherwise claim one line more than it has
        paragraphs.append((start, len(text.splitlines()), "\n".join(buf)))
    return paragraphs


def _hard_split(start_line: int, body: str, max_chars: int) -> list[tuple[int, int, str]]:
    """Split an oversized paragraph on line boundaries."""
    out: list[tuple[int, int, str]] = []
    cur: list[str] = []
    cur_len = 0
    line_no = start_line

    for line in body.splitlines():
        if cur and cur_len + len(line) + 1 > max_chars:
            out.append((line_no, line_no + len(cur) - 1, "\n".join(cur)))
            line_no += len(cur)
            cur, cur_len = [], 0
        cur.append(line)
        cur_len += len(line) + 1

    if cur:
        out.append((line_no, line_no + len(cur) - 1, "\n".join(cur)))
    return out


def chunk_text(
    text: str,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[tuple[int, int, str, str]]:
    """Chunk ``text``; returns ``(start_line, end_line, body, sha256)`` tuples."""
    if not text.strip():
        return []

    paragraphs: list[tuple[int, int, str]] = []
    for start, end, body in _split_paragraphs(text):
        if len(body) > max_chars:
            paragraphs.extend(_hard_split(start, body, max_chars))
        else:
            paragraphs.append((start, end, body))

    chunks: list[tuple[int, int, str, str]] = []
    cur_start: int | None = None
    cur_end = 0
    cur: list[str] = []
    cur_len = 0

    def flush() -> None:
        nonlocal cur_start, cur_end, cur, cur_len
        if cur_start is not None and cur:
            body = "\n".join(cur)
            chunks.append((cur_start, cur_end, body, _sha256(body)))
        cur_start, cur_end, cur, cur_len = None, 0, [], 0

    for start, end, body in paragraphs:
        if cur_start is None:
            cur_start, cur_end = start, end
            cur, cur_len = [body], len(body)
            continue
        if cur_len + len(body) + 1 <= max_chars and cur_len < min_chars:
            cur.append(body)
            cur_end = end
            cur_len += len(body) + 1
        else:
            flush()
            cur_start, cur_end = start, end
            cur, cur_len = [body], len(body)

    flush()
    return chunks


def chunk_file(path: str, text: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> list[tuple[int, int, str, str]]:
    """Convenience wrapper kept for the teaching implementation in ``docs/naive``."""
    return chunk_text(text, max_chars=max_chars)
