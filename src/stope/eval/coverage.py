"""Parse/scan coverage: the table that explains a hit@k drop better than any model.

Reported per language: files seen, files chunked, files skipped and why. A retrieval
number is meaningless without it — an engine that silently ignores a third of the
repository can still look good on the third it indexed.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from ..scan import scan_repo


def coverage_report(
    conn: sqlite3.Connection,
    root: str,
    *,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    kwargs = {"max_bytes": max_bytes} if max_bytes else {}
    refs, skipped = scan_repo(root, **kwargs)

    by_language: dict[str, dict[str, int]] = {}
    for ref in refs:
        slot = by_language.setdefault(ref.language, {"files": 0, "chunked": 0, "chunks": 0})
        slot["files"] += 1

    indexed = {
        row["language"]: row["n"]
        for row in conn.execute(
            "SELECT f.language AS language, COUNT(DISTINCT f.id) AS n FROM files f GROUP BY f.language"
        )
    }
    chunk_counts = {
        row["language"]: row["n"]
        for row in conn.execute(
            "SELECT f.language AS language, COUNT(c.id) AS n"
            " FROM files f JOIN chunks c ON c.file_id = f.id GROUP BY f.language"
        )
    }
    for language, slot in by_language.items():
        slot["chunked"] = indexed.get(language, 0)
        slot["chunks"] = chunk_counts.get(language, 0)
        slot["ratio"] = round(slot["chunked"] / slot["files"], 4) if slot["files"] else 0.0

    total = sum(slot["files"] for slot in by_language.values())
    chunked_total = sum(slot["chunked"] for slot in by_language.values())
    return {
        "root": root,
        "languages": dict(sorted(by_language.items())),
        "files_scanned": total,
        "files_chunked": chunked_total,
        "chunked_ratio": round(chunked_total / total, 4) if total else 0.0,
        "skipped": dict(sorted(skipped.items())),
    }
