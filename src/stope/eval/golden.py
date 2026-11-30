"""The golden set: 30-ish symbol-level queries with the span that answers them.

The unit of correctness for code retrieval is a **location**, not a sentence: a row
names the file and the line span a human would open. A hit counts when a returned chunk
lands in that file and shares at least one line with the span, and its ``rank`` is the
position of the first such chunk.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable

from ..models import Hit, hit_at_k
from ..search import search, terms_of

REQUIRED_FIELDS = ("id", "query", "path", "start_line", "end_line")


def load_golden(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        row = json.loads(line)
        missing = [f for f in REQUIRED_FIELDS if f not in row]
        if missing:
            raise ValueError(f"{path}:{line_no} missing fields {missing}")
        row.setdefault("kind", "factual")
        rows.append(row)
    return rows


def _rank_of(rows: Iterable[Hit], path: str, start_line: int, end_line: int) -> int | None:
    for rank, hit in enumerate(rows, start=1):
        if hit.path == path and hit.overlaps(start_line, end_line):
            return rank
    return None


def score(
    conn: Any,
    golden: list[dict[str, Any]],
    *,
    k: int = 10,
    source: str = "bm25",
    signal: str | None = None,
    alpha: float = 0.5,
    embedder: Any = None,
    rerank: str | None = None,
    rerank_pool: int | None = None,
    rerank_floor: bool = True,
    repos: list[str] | None = None,
    ann: object | None = None,
) -> dict[str, Any]:
    """Score every row; return per-row detail plus the aggregate numbers.

    ``signal`` defaults to ``source`` so an older caller keeps working; ``alpha`` only matters when the
    signal is ``fused``; ``rerank`` names a second stage (``none``/``structural``/``ce``).
    """
    signal = signal or source
    results: list[dict[str, Any]] = []
    for row in golden:
        hits = search(
            conn,
            row["query"],
            k=k,
            signal=signal,
            alpha=alpha,
            embedder=embedder,
            rerank=rerank,
            rerank_pool=rerank_pool,
            rerank_floor=rerank_floor,
            repos=repos,
            ann=ann,
        )
        rank = _rank_of(hits, row["path"], int(row["start_line"]), int(row["end_line"]))
        results.append(
            {
                "id": row["id"],
                "kind": row.get("kind", "factual"),
                "query": row["query"],
                "expected": f"{row['path']}:{row['start_line']}-{row['end_line']}",
                "rank": rank,
                "top1": hits[0].ref() if hits else None,
            }
        )

    ranks = [r["rank"] for r in results if r["rank"] is not None]
    return {
        "source": f"{signal}+{rerank}" if rerank and rerank != "none" else signal,
        "rows": len(results),
        "k": k,
        "hit_at_1": round(hit_at_k(results, 1), 4),
        "hit_at_5": round(hit_at_k(results, 5), 4),
        "hit_at_10": round(hit_at_k(results, k), 4),
        "mrr": round(sum(1.0 / r for r in ranks) / len(results), 4) if results else 0.0,
        "misses": [r["id"] for r in results if r["rank"] is None],
        "detail": results,
    }


def rg_baseline(
    root: str | Path,
    golden: list[dict[str, Any]],
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Ripgrep baseline: the rank of the expected file in ripgrep's own file order.

    ripgrep does no ranking — it lists files in traversal order — so this measures the
    number of files a human would have to open before reaching the right one. It is the
    baseline the retrieval layer has to beat, not a strawman: on code, most queries are
    answered by grep sooner than people expect.
    """
    rg = shutil.which("rg")
    if rg is None:
        return {"source": "rg", "available": False, "reason": "ripgrep not installed"}

    results: list[dict[str, Any]] = []
    for row in golden:
        terms = terms_of(row["query"])
        if not terms:
            results.append({"id": row["id"], "rank": None})
            continue
        cmd = [rg, "--no-heading", "--line-number", "--ignore-case", "--max-count", "1", "-F"]
        for term in terms[:4]:
            cmd.extend(["-e", term])
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        files: list[str] = []
        for line in proc.stdout.splitlines():
            path = line.split(":", 1)[0]
            if path not in files:
                files.append(path)
        rank = files.index(row["path"]) + 1 if row["path"] in files else None
        results.append({"id": row["id"], "rank": rank, "files_listed": len(files), "found": rank is not None})

    ranks = [r["rank"] for r in results if r["rank"] is not None]
    found = [r for r in results if r.get("found")]
    return {
        "source": "rg",
        "available": True,
        "k": k,
        "rows": len(results),
        # `found_rate` is the number ripgrep can legitimately claim: it lists every file
        # that matches, in traversal order. It has no ranking, so hit@k against it
        # measures "did the file happen to appear early in its listing" — reported, but
        # always next to found_rate so the comparison is not a strawman.
        "found_rate": round(len(found) / len(results), 4) if results else 0.0,
        "mean_files_listed": round(sum(r.get("files_listed", 0) for r in results) / len(results), 1) if results else 0.0,
        "hit_at_1": round(hit_at_k(results, 1), 4),
        "hit_at_5": round(hit_at_k(results, 5), 4),
        "mrr": round(sum(1.0 / r for r in ranks) / len(results), 4) if results else 0.0,
        "detail": results,
    }


def holdout_split(rows: list[dict[str, Any]], ratio: float = 0.2) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic tune/holdout split: every ``1/ratio``-th row goes to the holdout.

    Deterministic rather than random so two people running the book's commands get the same split; a
    stride rather than "the last N" so the holdout is not just the last corner of the corpus.
    """
    stride = max(2, round(1 / ratio))
    holdout = [row for i, row in enumerate(rows) if i % stride == 0]
    tune = [row for i, row in enumerate(rows) if i % stride != 0]
    return tune, holdout


def weight_curve(
    conn: Any,
    golden: list[dict[str, Any]],
    *,
    alphas: list[float] | None = None,
    k: int = 10,
    embedder: Any = None,
) -> list[dict[str, Any]]:
    """hit@k and MRR for ``fused`` across dense weights — the M3 gate asks for this curve."""
    alphas = alphas if alphas is not None else [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    curve: list[dict[str, Any]] = []
    for alpha in alphas:
        result = score(conn, golden, k=k, signal="fused", alpha=alpha, embedder=embedder)
        curve.append(
            {
                "alpha": alpha,
                "hit_at_5": result["hit_at_5"],
                "hit_at_1": result["hit_at_1"],
                "mrr": result["mrr"],
            }
        )
    return curve


def best_alpha(curve: list[dict[str, Any]]) -> float:
    """Pick the dense weight from the tune-split curve.

    Rule: take the **smallest** alpha inside the plateau of maximum hit@5. The curve is usually flat over
    a range (two rankers that both work), and the edges of a plateau are where overfitting lives — the
    inner point is the one most likely to survive a corpus change. Preferring the smaller alpha also
    biases toward the signal that is free and stable (BM25), which is the right default when the
    measurement cannot tell the two apart.
    """
    best = max(point["hit_at_5"] for point in curve)
    plateau = [point for point in curve if point["hit_at_5"] == best]
    return float(min(point["alpha"] for point in plateau))


def union_coverage(
    conn: Any,
    golden: list[dict[str, Any]],
    *,
    alpha: float = 0.5,
    k: int = 10,
    embedder: Any = None,
) -> dict[str, Any]:
    """Does fusion keep what each signal found?

    The M3 gate uses this instead of a fixed "+N points" delta, because a delta between two signals of
    very different strength is not a meaningful target: if one signal is 30 points ahead, the weaker one
    can only contribute its unique hits, and the fusion ceiling is their union.

    ``lost`` is the honest failure list — queries a single signal answered at rank<=5 and the fused
    ranker did not. ``gained`` is the reverse: fused found something neither signal did at that depth
    (RRF can promote a chunk both rankers placed just outside the cut).
    """
    bm25 = {row["id"]: row["rank"] for row in score(conn, golden, k=k, signal="bm25", embedder=embedder)["detail"]}
    dense = {row["id"]: row["rank"] for row in score(conn, golden, k=k, signal="dense", embedder=embedder)["detail"]}
    fused = {row["id"]: row["rank"] for row in score(conn, golden, k=k, signal="fused", alpha=alpha, embedder=embedder)["detail"]}

    def covered(ranks: dict[str, int | None]) -> set[str]:
        return {row_id for row_id, rank in ranks.items() if rank and rank <= 5}

    h_bm25, h_dense, h_fused = covered(bm25), covered(dense), covered(fused)
    union = h_bm25 | h_dense
    return {
        "alpha": alpha,
        "rows": len(golden),
        "hit_at_5.bm25": len(h_bm25),
        "hit_at_5.dense": len(h_dense),
        "hit_at_5.fused": len(h_fused),
        "hit_at_5.union": len(union),
        "lost": sorted(union - h_fused),
        "gained": sorted(h_fused - union),
        "unreachable": sorted({row_id for row_id in bm25} - union),
        "union_ratio": round(len(h_fused) / len(union), 4) if union else 0.0,
    }
