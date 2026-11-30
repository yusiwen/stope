"""Vector storage and brute-force cosine search.

No ANN index at M3, deliberately. At 1,734 chunks a full cosine sweep over a 384-dim matrix is
sub-millisecond and has zero failure modes; an approximate index would add a dependency, a tuning
parameter and a new class of "why did it miss" bug in exchange for speed nobody needs yet. The
interface is the thing: `search_vectors` is what an ANN backend would also implement, so swapping it at
M7 is a local change.

Vectors are stored normalised, so cosine similarity is a dot product and the query path is one matmul.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

import numpy as np

DDL = """
CREATE TABLE IF NOT EXISTS chunk_vectors (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    dim      INTEGER NOT NULL,
    vec      BLOB    NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class VectorHit:
    chunk_id: int
    score: float


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(DDL)


def store_vectors(conn: sqlite3.Connection, rows: list[tuple[int, np.ndarray]]) -> None:
    """Replace the vectors for the given chunk ids (idempotent)."""
    if not rows:
        return
    conn.executemany(
        "INSERT INTO chunk_vectors(chunk_id, dim, vec) VALUES (?, ?, ?)"
        " ON CONFLICT(chunk_id) DO UPDATE SET dim=excluded.dim, vec=excluded.vec",
        [(chunk_id, int(vec.shape[0]), vec.astype(np.float32).tobytes()) for chunk_id, vec in rows],
    )


def load_matrix(conn: sqlite3.Connection) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(ids, matrix)`` with shape ``(n,)`` and ``(n, dim)``."""
    rows = conn.execute("SELECT chunk_id, dim, vec FROM chunk_vectors").fetchall()
    if not rows:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
    dim = rows[0]["dim"]
    ids = np.empty(len(rows), dtype=np.int64)
    matrix = np.empty((len(rows), dim), dtype=np.float32)
    for i, row in enumerate(rows):
        ids[i] = row["chunk_id"]
        matrix[i] = np.frombuffer(row["vec"], dtype=np.float32)
    return ids, matrix


def search_vectors(
    conn: sqlite3.Connection,
    query_vec: np.ndarray,
    *,
    k: int = 10,
    ids: np.ndarray | None = None,
    matrix: np.ndarray | None = None,
    ann: Any = None,
) -> list[VectorHit]:
    """Top-k by cosine similarity — exact by default, approximate when an index is passed.

    ``ann`` is deliberately a parameter and not a global setting: an approximate result must be something a
    caller asked for, because it is a different answer. See ``stope.ann``.
    """
    if ann is not None:
        return [VectorHit(hit.chunk_id, hit.score) for hit in ann.search(query_vec, k)]
    if ids is None or matrix is None:
        ids, matrix = load_matrix(conn)
    if ids.size == 0 or matrix.size == 0:
        return []

    scores = matrix @ query_vec.astype(np.float32)
    top = np.argsort(-scores)[:k]
    return [VectorHit(int(ids[i]), float(scores[i])) for i in top]


def count_pending(conn: sqlite3.Connection) -> int:
    """Chunks with no vector yet — the work `embed_pending` has left to do."""
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM chunks c"
        " LEFT JOIN chunk_vectors v ON v.chunk_id = c.id WHERE v.chunk_id IS NULL"
    ).fetchone()
    return int(row["n"] if row else 0)


def vector_count(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COUNT(*) AS n FROM chunk_vectors").fetchone()["n"])


def dim_of(conn: sqlite3.Connection) -> int | None:
    row = conn.execute("SELECT dim FROM chunk_vectors LIMIT 1").fetchone()
    return int(row["dim"]) if row else None
