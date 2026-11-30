"""M9: does the approximate index earn its recall loss, and is the loss measured?

The gate has two halves and both are measurements, not assertions:

* **latency**: p95 at 1M vectors, measured (not projected);
* **recall**: recall@10 against the exact sweep, on the same query vectors, plus what it does to the golden
  set — because "the same answers, faster" is a claim about *answers*, not about milliseconds.

A third part is deliberately not part of the pass condition: dense indexing at ~15k characters/s. M9 may make
that cheaper (quantisation, batching), but that changes the vectors and therefore every ranking published in
chapters 8-18, so it is a separate decision with its own re-measurement, not a row in this gate.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from ..ann import DEFAULT_M, AnnIndex, recall_at_k
from ..embed import get_embedder
from ..index import connect
from ..vectors import load_matrix


def _ann_at_scale(
    ids: np.ndarray,
    matrix: np.ndarray,
    *,
    count: int,
    dim: int,
    ef_values: tuple[int, ...],
    queries: int = 50,
    seed: int = 11,
) -> dict[str, Any]:
    """Build a large index from the corpus's own embedding distribution and measure recall and latency.

    The vectors are sampled from real chunks with a small perturbation, which keeps the neighbourhood
    structure a graph index exploits. Uniform noise would be a worst case and would overstate the problem;
    real repositories have a longer tail than this and would understate it. Both directions are named in the
    report rather than hidden behind a single number.
    """
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(matrix), size=count)
    big = matrix[picks] + rng.normal(scale=0.02, size=(count, dim)).astype(np.float32)
    big /= np.linalg.norm(big, axis=1, keepdims=True)
    big_ids = np.arange(1, count + 1, dtype=np.int64)

    started = time.perf_counter()
    index = AnnIndex.build(big_ids, big, ef=max(ef_values))
    build_s = round(time.perf_counter() - started, 2)

    query_vecs = [big[i] for i in rng.integers(0, count, size=queries)]
    rows: dict[str, Any] = {}
    for ef in ef_values:
        index.set_ef(ef)
        latencies: list[float] = []
        recalled = 0.0
        for query_vec in query_vecs:
            started = time.perf_counter()
            approx = [hit.chunk_id for hit in index.search(query_vec, 10)]
            latencies.append((time.perf_counter() - started) * 1000)

            scores = big @ query_vec
            exact = [int(big_ids[i]) for i in np.argsort(-scores)[:10]]
            recalled += len(set(approx) & set(exact)) / 10.0
        rows[f"ef_{ef}"] = {
            "recall_at_10": round(recalled / len(query_vecs), 4),
            "p50_ms": round(float(np.percentile(latencies, 50)), 2),
            "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        }
    return {"count": count, "dim": dim, "build_s": build_s, "m": DEFAULT_M, "by_ef": rows}


def run(args: Any) -> dict[str, Any]:
    from .golden import load_golden, score  # noqa: PLC0415

    conn = connect(args.db)
    try:
        ids, matrix = load_matrix(conn)
    finally:
        conn.close()

    embedder = get_embedder(getattr(args, "embed_backend", None), getattr(args, "embed_model", None))
    golden = load_golden(args.golden)
    query_vecs = [embedder.embed([row["query"]])[0] for row in golden]

    conn = connect(args.db)
    try:
        recall = recall_at_k(conn, query_vecs, k=10, ef=getattr(args, "ann_ef", 64))
        exact_score = score(conn, golden, k=10, signal="fused", alpha=0.6, rerank="structural")
        approx_index = AnnIndex.from_conn(conn, ef=getattr(args, "ann_ef", 64))
        ann_score = score(
            conn, golden, k=10, signal="fused", alpha=0.6, rerank="structural", ann=approx_index
        )
    finally:
        conn.close()

    scale = _ann_at_scale(
        ids,
        matrix,
        count=getattr(args, "ann_scale", 1_000_000),
        dim=int(matrix.shape[1]),
        ef_values=(32, 64, 128),
    )
    return {"recall": recall, "exact": exact_score, "ann": ann_score, "scale": scale}
