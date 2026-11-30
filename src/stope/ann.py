"""An approximate index behind the dense signal, and the numbers that decide whether it is worth it.

The exact sweep is the honest baseline: `vector_count x dim` multiply-adds per query, no recall loss, no
build step, no dependency. ADR-0014 measured where that stops being acceptable and M9 exists to answer it.

The rule this module is written under: **an approximate index is a recall trade, so it reports its own recall.**
It never replaces the exact sweep silently — `search_vectors` takes the index as an argument, the CLI requires
a flag, and every measurement here pairs the ANN result with the exact one on the same queries.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import vectors

#: HNSW parameters. M is the graph degree; ef_construction the build-time search width; ef the query-time
#: width. The first two are baked into the graph, the third is tunable per query without rebuilding.
DEFAULT_M = 16
DEFAULT_EF_CONSTRUCTION = 200
DEFAULT_EF = 64


@dataclass(frozen=True, slots=True)
class AnnHit:
    chunk_id: int
    score: float


class AnnIndex:
    """A thin wrapper over hnswlib that keeps the chunk-id mapping, because hnswlib knows only row numbers."""

    def __init__(self, index: Any, ids: np.ndarray, dim: int, ef: int = DEFAULT_EF) -> None:
        self.index = index
        self.ids = ids
        self.dim = dim
        self.count = int(len(ids))
        self.ef = ef

    # ── lifecycle ────────────────────────────────────────────────────────────────────────────────
    @classmethod
    def build(
        cls,
        ids: np.ndarray,
        matrix: np.ndarray,
        *,
        m: int = DEFAULT_M,
        ef_construction: int = DEFAULT_EF_CONSTRUCTION,
        ef: int = DEFAULT_EF,
        threads: int = -1,
    ) -> "AnnIndex":
        import hnswlib

        dim = int(matrix.shape[1]) if matrix.ndim == 2 and matrix.shape[0] else 1
        index = hnswlib.Index(space="cosine", dim=dim)
        index.init_index(max_elements=max(1, len(ids)), ef_construction=ef_construction, M=m)
        if len(ids):
            index.add_items(matrix, np.arange(len(ids)), num_threads=threads)
        index.set_ef(ef)
        return cls(index=index, ids=ids, dim=dim, ef=ef)

    @classmethod
    def from_conn(cls, conn: sqlite3.Connection, **kwargs: Any) -> "AnnIndex":
        ids, matrix = vectors.load_matrix(conn)
        return cls.build(ids, matrix, **kwargs)

    def set_ef(self, ef: int) -> None:
        self.ef = int(ef)
        self.index.set_ef(self.ef)

    # ── query ────────────────────────────────────────────────────────────────────────────────────
    def search(self, query_vec: np.ndarray, k: int) -> list[AnnHit]:
        if self.count == 0:
            return []
        labels, distances = self.index.knn_query(query_vec.reshape(1, -1), k=min(k, self.count))
        # hnswlib returns cosine *distance*; the rest of the engine ranks by similarity.
        return [
            AnnHit(chunk_id=int(self.ids[label]), score=float(1.0 - dist))
            for label, dist in zip(labels[0], distances[0])
        ]

    # ── persistence ─────────────────────────────────────────────────────────────────────────────
    def save(self, path: str | Path, *, model: str | None = None) -> dict[str, Any]:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.index.save_index(str(path))
        np.save(path.with_suffix(".ids.npy"), self.ids)
        meta = {
            "count": self.count,
            "dim": self.dim,
            "ef": self.ef,
            "model": model,
            "built_at": int(time.time() * 1000),
        }
        path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
        return meta

    @classmethod
    def load(cls, path: str | Path, *, ef: int | None = None) -> "AnnIndex":
        import hnswlib

        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        index = hnswlib.Index(space="cosine", dim=int(meta["dim"]))
        index.load_index(str(path), max_elements=int(meta["count"]))
        ids = np.load(path.with_suffix(".ids.npy"))
        resolved_ef = int(ef if ef is not None else meta.get("ef", DEFAULT_EF))
        index.set_ef(resolved_ef)
        return cls(index=index, ids=ids, dim=int(meta["dim"]), ef=resolved_ef)


def sidecar_path(db_path: str | Path) -> Path:
    return Path(str(db_path) + ".hnsw")


def load_for_db(
    db_path: str | Path,
    conn: sqlite3.Connection,
    *,
    ef: int | None = None,
) -> tuple[AnnIndex | None, str]:
    """Load the sidecar index if it is still valid for this database. Returns (index, reason)."""
    path = sidecar_path(db_path)
    if not path.exists():
        return None, "no ann index (run `stope ann --build`)"
    try:
        index = AnnIndex.load(path, ef=ef)
    except Exception as error:  # corrupt or unreadable sidecar must not take the query down
        return None, f"ann index unreadable ({type(error).__name__}); using the exact sweep"

    expected = vectors.vector_count(conn)
    if index.count != expected:
        return None, f"ann index covers {index.count} vectors, the table has {expected}; using the exact sweep"
    return index, f"ann index loaded ({index.count} vectors, ef={index.ef})"


def recall_at_k(
    conn: sqlite3.Connection,
    queries: list[np.ndarray],
    *,
    k: int = 10,
    ann: AnnIndex | None = None,
    ef: int | None = None,
) -> dict[str, Any]:
    """ANN recall against the exact sweep, on the same query vectors.

    This is the number the M9 gate is allowed to demand, and the reason the ANN cannot ship as a silent
    default: a fast index that finds nine of the ten right answers is a different product, and the difference
    is measurable here rather than discovered by a user.
    """
    import time as _time

    ids, matrix = vectors.load_matrix(conn)
    index = ann or AnnIndex.build(ids, matrix)
    if ef is not None:
        index.set_ef(ef)

    hits = 0
    ann_ms: list[float] = []
    exact_ms: list[float] = []
    for query in queries:
        started = _time.perf_counter()
        approx = [hit.chunk_id for hit in index.search(query, k)]
        ann_ms.append((_time.perf_counter() - started) * 1000)

        started = _time.perf_counter()
        exact_hits = vectors.search_vectors(conn, query, k=k, ids=ids, matrix=matrix)
        exact_ms.append((_time.perf_counter() - started) * 1000)

        exact = [hit.chunk_id for hit in exact_hits]
        overlap = len(set(approx[:k]) & set(exact))
        hits += overlap / max(1, len(exact))

    return {
        "queries": len(queries),
        "k": k,
        "ef": index.ef,
        "recall": round(hits / max(1, len(queries)), 4),
        "ann_p50_ms": round(float(np.percentile(ann_ms, 50)), 3) if ann_ms else 0.0,
        "ann_p95_ms": round(float(np.percentile(ann_ms, 95)), 3) if ann_ms else 0.0,
        "exact_p50_ms": round(float(np.percentile(exact_ms, 50)), 3) if exact_ms else 0.0,
        "exact_p95_ms": round(float(np.percentile(exact_ms, 95)), 3) if exact_ms else 0.0,
        "vectors": int(len(ids)),
    }
