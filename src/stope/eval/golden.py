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

from ..models import hit_at_k
from ..search import search, terms_of
from ..models import Hit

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
) -> dict[str, Any]:
    """Score every row; return per-row detail plus the aggregate numbers."""
    results: list[dict[str, Any]] = []
    for row in golden:
        hits = search(conn, row["query"], k=k)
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
        "source": source,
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
