"""Retrieval: three signals behind one entry point.

| signal | what it is | cost |
|---|---|---|
| `bm25` | FTS5 lexical scoring | free, offline |
| `dense` | cosine over chunk embeddings (path + symbol + body) | one embed call per query |
| `fused` | weighted reciprocal rank fusion of the two | one embed call + both searches |

A second stage (`rerank=`) can reorder the top of any of those lists; see `stope.rerank`.

Fusion is rank-based (RRF) rather than score-based on purpose: BM25 scores and cosine similarities have
incompatible scales, and every attempt to normalise them introduces a parameter that has to be tuned per
corpus. Ranks are comparable by construction.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any, Sequence

import numpy as np

from . import vectors
from .embed import Embedder, get_embedder
from .models import Hit
from .rerank import Candidate, apply_stage1_floor, get_reranker

SIGNALS = ("bm25", "dense", "fused")

#: RRF damping constant. 60 is the value from the original TREC work and, usefully here, a value that
#: makes "appears in both lists" count for more than the gap between rank 1 and rank 2.
RRF_K = 60

_TERM_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d{2,}|[\u4e00-\u9fff]+")


def indexed_repos(conn: sqlite3.Connection) -> list[str]:
    """Every repository in this index, so callers can render multi-repo hits unambiguously."""
    return [row["name"] for row in conn.execute("SELECT name FROM repos ORDER BY name")]


def terms_of(query: str) -> list[str]:
    """Tokenise a query: identifiers stay whole, CJK runs stay whole (FTS5 splits neither).

    FTS5's ``unicode61`` tokeniser treats a whole CJK run as one token, so a Chinese query term is kept
    intact and will not match a substring — recorded in every benchmark as ``limitations.cjk``.
    """
    return [t for t in _TERM_RE.findall(query) if t]


def build_match_query(query: str) -> str:
    """Free text -> safe FTS5 expression: every term quoted, joined with OR.

    OR rather than AND: BM25 already rewards chunks containing more terms, while an AND drops every
    result missing one word of a natural-language question.
    """
    terms = terms_of(query)
    return " OR ".join(f'"{t}"' for t in terms) if terms else ""


def _row_to_hit(row: Any, score: float, source: str, explain: dict[str, Any] | None = None) -> Hit:
    return Hit(
        repo=row["repo"] if "repo" in row.keys() else "",
        path=row["path"],
        start_line=row["start_line"],
        end_line=row["end_line"],
        score=round(float(score), 6),
        chunk_id=row["chunk_id"],
        symbol=row["symbol"],
        source=source,
        explain=explain or {},
    )


def _rows_for(conn: sqlite3.Connection, ids: Sequence[int]) -> dict[int, Any]:
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT c.id AS chunk_id, f.path AS path, r.name AS repo, c.start_line, c.end_line,"
        f" c.symbol, c.ord"
        f" FROM chunks c JOIN files f ON f.id = c.file_id JOIN repos r ON r.id = f.repo_id"
        f" WHERE c.id IN ({placeholders})",
        tuple(ids),
    ).fetchall()
    return {row["chunk_id"]: row for row in rows}


def _repo_clause(repos: Sequence[str] | None, column: str = "r.name") -> tuple[str, tuple[str, ...]]:
    """`AND r.name IN (?, ?)` for a repo filter, or nothing.

    Multi-repo search has to be explicit about this: without a filter, a query about `adapters` returns
    hits from every repository that has a file by that name, which is correct but rarely what the caller
    meant.
    """
    if not repos:
        return "", ()
    placeholders = ", ".join("?" for _ in repos)
    return f" AND {column} IN ({placeholders})", tuple(repos)


def search_bm25(
    conn: sqlite3.Connection, query: str, *, k: int = 10, repos: Sequence[str] | None = None
) -> list[Hit]:
    match = build_match_query(query)
    if not match:
        return []
    sql = (
        "SELECT c.id AS chunk_id, f.path AS path, r.name AS repo, c.start_line, c.end_line,"
        "       c.symbol, c.ord, c.text AS text, bm25(chunks_fts) AS raw"
        " FROM chunks_fts"
        " JOIN chunks c ON c.id = chunks_fts.rowid"
        " JOIN files  f ON f.id = c.file_id"
        " JOIN repos  r ON r.id = f.repo_id"
        " WHERE chunks_fts MATCH ?"
    )
    clause, clause_args = _repo_clause(repos)
    sql += clause + " ORDER BY raw LIMIT ?"
    try:
        rows = conn.execute(sql, (match, *clause_args, k)).fetchall()
    except sqlite3.OperationalError:
        # a query that does not survive FTS5 parsing scores zero rather than crashing the caller
        return []
    return [_row_to_hit(row, -row["raw"], "bm25") for row in rows]


def search_dense(
    conn: sqlite3.Connection,
    query: str,
    *,
    k: int = 10,
    embedder: Embedder | None = None,
    matrix: np.ndarray | None = None,
    ids: np.ndarray | None = None,
    repos: Sequence[str] | None = None,
    ann: object | None = None,
) -> list[Hit]:
    # Nothing embedded yet: the dense list is empty by definition, so returning it before loading the
    # embedder is not an optimisation of the *answer*, it is the same answer without a 600 ms model load.
    # A deferred index is the normal case for the first minutes of a repository's life, not an edge case.
    if vectors.vector_count(conn) == 0:
        return []

    embedder = embedder or get_embedder()
    query_vec = embedder.embed([query])[0]
    # Over-fetch when a repo filter is applied: the exact sweep has no reason to know about repos, so the
    # filter is applied after the ids are resolved and the pool has to be larger to stay full.
    fetch = k * 4 if repos else k
    hits = vectors.search_vectors(conn, query_vec, k=fetch, ids=ids, matrix=matrix, ann=ann)
    rows = _rows_for(conn, [h.chunk_id for h in hits])
    wanted = set(repos or ())
    out: list[Hit] = []
    for hit in hits:
        row = rows.get(hit.chunk_id)
        if row is None:
            continue
        if wanted and row["repo"] not in wanted:
            continue
        out.append(_row_to_hit(row, hit.score, "dense"))
        if len(out) >= k:
            break
    return out


def fuse(
    bm25_hits: list[Hit],
    dense_hits: list[Hit],
    *,
    alpha: float = 0.5,
    k: int = 10,
    rrf_k: int = RRF_K,
) -> list[Hit]:
    """Weighted reciprocal rank fusion. ``alpha`` is the dense weight; BM25 gets ``1 - alpha``."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be within [0, 1]")

    weights = {"bm25": 1.0 - alpha, "dense": alpha}
    scores: dict[int, float] = {}
    ranks: dict[int, dict[str, int]] = {}
    meta: dict[int, Hit] = {}

    for source, hits in (("bm25", bm25_hits), ("dense", dense_hits)):
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + weights[source] / (rrf_k + rank)
            ranks.setdefault(hit.chunk_id, {})[source] = rank
            meta.setdefault(hit.chunk_id, hit)

    ordered = sorted(scores.items(), key=lambda item: -item[1])[:k]
    fused: list[Hit] = []
    for chunk_id, score in ordered:
        base = meta[chunk_id]
        fused.append(
            Hit(
                repo=base.repo,
                path=base.path,
                start_line=base.start_line,
                end_line=base.end_line,
                score=round(score, 8),
                chunk_id=chunk_id,
                symbol=base.symbol,
                source="fused",
                explain={
                    "bm25_rank": ranks.get(chunk_id, {}).get("bm25"),
                    "dense_rank": ranks.get(chunk_id, {}).get("dense"),
                    "rrf": round(score, 8),
                    "weight_bm25": round(weights["bm25"], 3),
                    "weight_dense": round(weights["dense"], 3),
                },
            )
        )
    return fused


def load_candidates(conn: sqlite3.Connection, hits: Sequence[Hit]) -> list[Candidate]:
    """Fetch the text and metadata a reranker needs for stage-1 hits, preserving stage-1 order."""
    if not hits:
        return []
    placeholders = ", ".join("?" for _ in hits)
    rows = conn.execute(
        f"SELECT c.id AS chunk_id, c.text, c.symbol_kind, f.language"
        f" FROM chunks c JOIN files f ON f.id = c.file_id JOIN repos r ON r.id = f.repo_id"
        f" WHERE c.id IN ({placeholders})",
        tuple(hit.chunk_id for hit in hits),
    ).fetchall()
    by_id = {row["chunk_id"]: row for row in rows}
    candidates: list[Candidate] = []
    for hit in hits:
        row = by_id.get(hit.chunk_id)
        if row is None:  # the index changed under us; the hit cannot be reranked
            continue
        candidates.append(
            Candidate(hit=hit, text=row["text"], language=row["language"], symbol_kind=row["symbol_kind"])
        )
    return candidates


def search(
    conn: sqlite3.Connection,
    query: str,
    *,
    k: int = 10,
    signal: str = "bm25",
    alpha: float = 0.5,
    explain: bool = False,
    embedder: Embedder | None = None,
    pool: int = 50,
    rerank: str | None = None,
    rerank_pool: int | None = None,
    rerank_floor: bool = True,
    repos: Sequence[str] | None = None,
    ann: object | None = None,
) -> list[Hit]:
    """Retrieve top-``k`` chunks with the chosen signal, optionally reranked by a second stage.

    Two stages, two jobs: ``signal`` decides what is *reachable* (recall), ``rerank`` decides what comes
    *first* (precision at rank 1). The reranker only sees ``rerank_pool`` candidates (default ``pool``), so
    it can promote something the first stage ranked tenth but never invent a chunk the first stage missed —
    which is why the M5 gate checks both MRR and hit@5, and why the pool size is a first-class setting:
    it is the ceiling on what reranking can fix.
    """
    if signal not in SIGNALS:
        raise ValueError(f"unknown signal {signal!r}; expected one of {SIGNALS}")

    reranking = bool(rerank) and rerank != "none"
    if not reranking:
        stage_k = k
    elif rerank_pool is not None:
        stage_k = max(1, rerank_pool)
    else:
        stage_k = max(k, pool)

    if signal == "bm25":
        hits = (
            _bm25_with_explain(conn, query, k=stage_k, repos=repos)
            if explain
            else search_bm25(conn, query, k=stage_k, repos=repos)
        )
    elif signal == "dense":
        hits = search_dense(conn, query, k=stage_k, embedder=embedder, repos=repos, ann=ann)
    else:
        hits = fuse(
            search_bm25(conn, query, k=pool, repos=repos),
            search_dense(conn, query, k=pool, embedder=embedder, repos=repos, ann=ann),
            alpha=alpha,
            k=max(pool, stage_k),
        )

    if not reranking:
        return hits[:k]
    candidates = load_candidates(conn, hits[:stage_k])
    reranked = get_reranker(rerank).rerank(query, candidates)
    if rerank_floor:
        # `within` is 5 even when the caller asked for fewer: the promise is about the first five positions
        # of the ordering, not about the returned slice. Shrinking it to k made the floor keep stage-1's top
        # three inside a three-slot window, which forces the reranker's improvements out of a k=3 request —
        # observed as `find should_strip_auth -k 3` returning tests while `-k 10` returned the definition.
        reranked = apply_stage1_floor(reranked, [hit.chunk_id for hit in hits[:stage_k]], within=5)
    return reranked[:k]


def _bm25_with_explain(
    conn: sqlite3.Connection, query: str, *, k: int, repos: Sequence[str] | None = None
) -> list[Hit]:
    """BM25 with per-hit reasons: which query terms matched, and how far behind the leader it sits."""
    hits = search_bm25(conn, query, k=k, repos=repos)
    if not hits:
        return hits
    q_terms = {t.lower() for t in terms_of(query)}
    best = hits[0].score
    for rank, hit in enumerate(hits, start=1):
        row = conn.execute("SELECT text, ord FROM chunks WHERE id = ?", (hit.chunk_id,)).fetchone()
        body = (row["text"] if row else "").lower()
        hit.explain.update(
            {
                "rank": rank,
                "matched_terms": sorted(t for t in q_terms if t in body),
                "terms_in_query": len(q_terms),
                "chunk_ord": row["ord"] if row else None,
                "score_margin": round(best - hit.score, 6),
            }
        )
    return hits
