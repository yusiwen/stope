"""`stope doctor` — measure *this* machine against the acceptance table.

A benchmark answers "how did the engine do on the machine and corpus it was recorded on". That is the wrong
question at the moment a user asks "should I use this on my repository". Doctor answers the local one: it
measures this index, on this CPU, right now, and prints the number next to the bar it is being judged against.

Three rules it inherits from the rest of the project:

* **Measure, do not quote.** Nothing here reads a recorded benchmark. Latency, embedding rate and disk cost
  are measured in-process; the only quoted numbers are the bars themselves.
* **Say when a number is noisy.** Query latency varies with what else the machine is doing, so the report
  carries p50 *and* p95 over repeated queries, and labels the 1M figure as a projection from the measured
  slope — not a measurement.
* **A red row is not a failure of the tool.** An index with half its vectors embedded, on a repository large
  enough to project past 300 ms, is a correct report — the point is that the user learns it here rather than
  after an hour of guessing.
"""

from __future__ import annotations

import platform
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

from .embed import embedding_text, get_embedder
from .index import dense_coverage, verify as verify_index
from .search import search

#: Bars, from CHARTER §4. Kept in one place so the report cannot drift from the gate.
BARS = {
    "query_latency_1m_ms": 300.0,
    "embed_10k_minutes": 60.0,
}

LATENCY_QUERIES = 12
LATENCY_REPS = 5
EMBED_SAMPLE = 64


def _row(row_id: str, label: str, value: str, bar: str, ok: bool, hint: str = "") -> dict[str, Any]:
    return {"id": row_id, "label": label, "value": value, "bar": bar, "ok": ok, "hint": hint}


def _p(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def _sample_queries(conn: sqlite3.Connection, count: int) -> list[str]:
    """Queries a user would plausibly type: real symbol names from this index, one per distinct symbol."""
    rows = conn.execute(
        "SELECT DISTINCT symbol FROM chunks WHERE symbol IS NOT NULL AND symbol != ''"
        " ORDER BY RANDOM() LIMIT ?",
        (count,),
    ).fetchall()
    return [row["symbol"] for row in rows]


def _cache_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
    return round(total / (1024 * 1024), 1)


def environment(backend: str | None = None, model: str | None = None) -> dict[str, Any]:
    conn = sqlite3.connect(":memory:")
    try:
        sqlite_version = sqlite3.sqlite_version
        fts5 = True
        try:
            conn.execute("CREATE VIRTUAL TABLE probe USING fts5(x)")
        except sqlite3.OperationalError:
            fts5 = False
    finally:
        conn.close()

    from .embed import default_model_cache

    cache = default_model_cache()
    embedder = get_embedder(backend, model)
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "sqlite": sqlite_version,
        "fts5": fts5,
        "embed_backend": embedder.name,
        "model_cache": str(cache),
        "model_cache_mb": _cache_size_mb(cache),  # every model in the cache, not just the one in use
        "on_path": bool(sys.version_info >= (3, 11)),
    }


def measure_embedding(
    conn: sqlite3.Connection,
    *,
    backend: str | None = None,
    model: str | None = None,
    sample: int = EMBED_SAMPLE,
) -> dict[str, Any]:
    """Embed a sample of this index's own chunks and report characters per second.

    Characters, not chunks: chunk size is a property of the chunker, and a rate quoted in chunks/s moves by
    a factor of two between a Go corpus and a Python one on the same machine (ADR-0014 Revision).
    """
    rows = conn.execute(
        "SELECT f.path AS path, c.symbol AS symbol, c.text AS text FROM chunks c"
        " JOIN files f ON f.id = c.file_id ORDER BY RANDOM() LIMIT ?",
        (sample,),
    ).fetchall()
    if not rows:
        return {"measured": False, "reason": "the index has no chunks"}

    texts = [embedding_text(row["path"], row["symbol"], row["text"]) for row in rows]
    chars = sum(len(text) for text in texts)
    embedder = get_embedder(backend, model)
    embedder.embed(texts[:8])  # warm: model load is a fixed cost, not a throughput property

    started = time.perf_counter()
    embedder.embed(texts)
    elapsed = max(time.perf_counter() - started, 1e-9)
    return {
        "measured": True,
        "sample_chunks": len(texts),
        "sample_chars": chars,
        "elapsed_ms": round(elapsed * 1000, 1),
        "chars_per_s": round(chars / elapsed, 0),
        "chunks_per_s": round(len(texts) / elapsed, 1),
    }


def measure_latency(
    conn: sqlite3.Connection,
    *,
    queries: int = LATENCY_QUERIES,
    reps: int = LATENCY_REPS,
    signal: str = "fused",
    rerank: str | None = "structural",
) -> dict[str, Any]:
    samples = _sample_queries(conn, queries)
    if not samples:
        return {"measured": False, "reason": "no symbols in the index to use as queries"}

    timings: list[float] = []
    for query in samples:
        for _ in range(reps):
            started = time.perf_counter()
            search(conn, query, k=10, signal=signal, alpha=0.6, rerank=rerank)
            timings.append((time.perf_counter() - started) * 1000)

    checks = verify_index(conn)
    chunks = int(checks["chunks"])
    p95 = _p(timings, 0.95)
    per_100k = p95 / max(1.0, chunks / 100_000)
    return {
        "measured": True,
        "signal": signal,
        "rerank": rerank,
        "queries": len(samples),
        "reps": reps,
        "samples": len(timings),
        "p50_ms": round(_p(timings, 0.50), 2),
        "p95_ms": round(p95, 2),
        "chunks": chunks,
        "projected_1m_ms": round(per_100k * 10, 1),
    }


def run(
    conn: sqlite3.Connection,
    *,
    root: str | None = None,
    backend: str | None = None,
    model: str | None = None,
    probe_embedding: bool = True,
    probe_latency: bool = True,
) -> dict[str, Any]:
    """Build the report. Every field is measured on this connection or this process."""
    checks = verify_index(conn)
    coverage = dense_coverage(conn)
    repos = [row["name"] for row in conn.execute("SELECT name FROM repos ORDER BY name")]
    db_bytes = 0
    db_file = conn.execute("PRAGMA database_list").fetchone()
    if db_file and db_file["file"]:
        path = Path(db_file["file"])
        db_bytes = path.stat().st_size if path.exists() else 0

    index_block = {
        "repo": root,
        "repos": repos,
        "files": checks["files"],
        "chunks": checks["chunks"],
        "kinds": checks["chunks_by_kind"],
        "parse_status": checks["parse_status"],
        "schema_version": checks["schema_version"],
        "db_bytes": db_bytes,
        "bytes_per_chunk": round(db_bytes / checks["chunks"], 1) if checks["chunks"] else 0.0,
    }

    embedding = measure_embedding(conn, backend=backend, model=model) if probe_embedding else {"measured": False}
    embedding.update(
        {
            "embedded": coverage["embedded"],
            "chunks": coverage["chunks"],
            "ratio": round(coverage["ratio"], 4),
            "complete": coverage["complete"],
            "pending": coverage["missing"],
        }
    )
    if embedding.get("measured") and coverage["missing"]:
        # pending chunks x this index's mean chunk size / measured char rate
        # AVG is a float; str() in the middle because sqlite3.Row values are typed `object`.
        mean_chunk = float(
            str(conn.execute("SELECT COALESCE(AVG(LENGTH(text)), 0) AS n FROM chunks").fetchone()["n"])
        )
        embedding["eta_s"] = round(
            (coverage["missing"] * mean_chunk) / max(embedding["chars_per_s"], 1.0), 1
        )

    latency = measure_latency(conn) if probe_latency else {"measured": False}
    environment_block = environment(backend, model)

    rows: list[dict[str, Any]] = []
    rows.append(
        _row(
            "integrity",
            "index integrity",
            "clean" if checks["ok"] else f"{checks['orphan_chunks']} orphan / {checks['missing_fts_rows']} fts gap",
            "no corruption",
            bool(checks["ok"]),
            "run `stope verify --json` for the full check set" if not checks["ok"] else "",
        )
    )
    rows.append(
        _row(
            "dense_coverage",
            "dense signal",
            f"{coverage['embedded']}/{coverage['chunks']} chunks ({coverage['ratio']:.0%})",
            "100% for fused search",
            bool(coverage["complete"]),
            f"`stope embed` finishes {coverage['missing']} pending chunk(s)" if not coverage["complete"] else "",
        )
    )
    if latency.get("measured"):
        bar = BARS["query_latency_1m_ms"]
        projected = latency["projected_1m_ms"]
        ok = projected <= bar
        # Within 20% of the bar the verdict is decided by machine load, not by the engine: query p95 moved
        # between 36 and 58 ms across runs of the same benchmark on the same host (ADR-0014 Revision). Say so
        # rather than reporting a threshold crossing as a fact.
        marginal = abs(projected - bar) <= 0.2 * bar
        hint = ""
        if not ok:
            hint = "exact dense sweep: cost is linear in chunks (ADR-0014) — an ANN index is M9"
        if not coverage["complete"]:
            # A partly embedded index makes the sweep cheaper, so this row would flatter the machine exactly
            # when the index is least useful. Say which number it is.
            hint = (hint + " · " if hint else "") + (
                "measured with the dense signal incomplete, so the sweep is doing less work than it will"
            )
        if marginal:
            hint = (hint + " · " if hint else "") + (
                f"within 20% of the bar, so this can flip between runs — treat it as 'at the limit', not as a number"
            )
        rows.append(
            _row(
                "query_latency_1m",
                "query latency at 1M chunks",
                f"p95 {latency['p95_ms']} ms here -> {projected} ms projected",
                f"< {bar:.0f} ms",
                ok,
                hint,
            )
        )
    if embedding.get("measured"):
        rows.append(
            _row(
                "embedding_rate",
                "embedding throughput",
                f"{int(embedding['chars_per_s']):,} chars/s"
                + (f", {embedding['eta_s'] / 60:.0f} min to finish this index" if embedding.get("eta_s") else ""),
                "informational",
                True,
                "characters, not chunks: chunk size moves the per-chunk rate by 2x (ADR-0014 Revision)",
            )
        )

    return {
        "index": index_block,
        "integrity": {k: checks[k] for k in ("ok", "schema_ok", "orphan_chunks", "missing_fts_rows", "duplicate_ord")},
        "embedding": embedding,
        "latency": latency,
        "environment": environment_block,
        "rows": rows,
        "verdict": "ok" if all(row["ok"] for row in rows) else "attention",
    }
