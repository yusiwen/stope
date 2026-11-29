"""Retrieval.

M1 ships the lexical signal only — FTS5 BM25. That is not a placeholder: it is the
baseline every later signal has to beat, and on code it is a strong baseline because
identifier matching carries a lot of the signal that embeddings are asked to recover.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from .models import Hit

_TERM_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d{2,}|[\u4e00-\u9fff]+")


def terms_of(query: str) -> list[str]:
    """Tokenise a query the way the book describes: identifiers first, then CJK runs.

    FTS5's ``unicode61`` tokeniser treats a whole CJK run as one token, so a Chinese
    query term is kept intact and will not match a substring — a limitation recorded in
    every benchmark emitted from this engine (``limitations.cjk``).
    """
    return [t for t in _TERM_RE.findall(query) if t]


def build_match_query(query: str) -> str:
    """Turn free text into a safe FTS5 expression: every term quoted, joined with OR.

    OR rather than AND on purpose: BM25 already rewards documents containing more terms,
    while an AND drops every result that misses one word of a natural-language question.
    """
    terms = terms_of(query)
    if not terms:
        return ""
    return " OR ".join(f'"{t}"' for t in terms)


def search(
    conn: sqlite3.Connection,
    query: str,
    *,
    k: int = 10,
    explain: bool = False,
) -> list[Hit]:
    """Return the top-``k`` chunks for ``query``, best first."""
    match = build_match_query(query)
    if not match:
        return []

    sql = (
        "SELECT c.id AS chunk_id, f.path AS path, c.start_line, c.end_line,"
        "       c.symbol AS symbol, c.symbol_kind AS symbol_kind, c.ord AS ord,"
        "       c.text AS text, bm25(chunks_fts) AS raw"
        " FROM chunks_fts"
        " JOIN chunks c ON c.id = chunks_fts.rowid"
        " JOIN files  f ON f.id = c.file_id"
        " WHERE chunks_fts MATCH ?"
        " ORDER BY raw"
        " LIMIT ?"
    )
    try:
        rows = conn.execute(sql, (match, k)).fetchall()
    except sqlite3.OperationalError:
        # Malformed FTS expression after sanitisation: return nothing rather than crash
        # the caller. The eval harness records this as a zero, which is the honest score.
        return []

    q_terms = {t.lower() for t in terms_of(query)}
    hits: list[Hit] = []
    for rank, row in enumerate(rows, start=1):
        detail: dict[str, Any] = {}
        if explain:
            text_lower = (row["text"] or "").lower()
            matched = sorted(t for t in q_terms if t in text_lower)
            detail = {
                "rank": rank,
                "bm25_raw": round(row["raw"], 6),
                "matched_terms": matched,
                "terms_in_query": len(q_terms),
                "chunk_ord": row["ord"],
                "score_margin": None,
            }
        hits.append(
            Hit(
                path=row["path"],
                start_line=row["start_line"],
                end_line=row["end_line"],
                score=round(-row["raw"], 6),
                chunk_id=row["chunk_id"],
                symbol=row["symbol"],
                source="bm25",
                explain=detail,
            )
        )

    if explain and hits:
        best = hits[0].score
        for hit in hits:
            if hit.explain:
                hit.explain["score_margin"] = round(best - hit.score, 6)
    return hits
