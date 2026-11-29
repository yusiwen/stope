"""Parse/scan coverage, plus the boundary-integrity check that backs the M2 gate.

Reported per language: files seen, files chunked, files skipped and why. A retrieval
number is meaningless without it — an engine that silently ignores a third of the
repository can still look good on the third it indexed.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from ..chunk_ast import GRAMMARS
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

    status_counts = {
        row["parse_status"]: row["n"]
        for row in conn.execute("SELECT parse_status, COUNT(*) AS n FROM files GROUP BY parse_status")
    }
    # the M2 denominator: files whose language has a grammar, i.e. files we claim to parse
    supported = sum(slot["files"] for language, slot in by_language.items() if language in GRAMMARS)
    parsed = status_counts.get("parsed", 0)
    total = sum(slot["files"] for slot in by_language.values())
    chunked_total = sum(slot["chunked"] for slot in by_language.values())
    return {
        "root": root,
        "languages": dict(sorted(by_language.items())),
        "files_scanned": total,
        "files_chunked": chunked_total,
        "chunked_ratio": round(chunked_total / total, 4) if total else 0.0,
        "parse_status": dict(sorted(status_counts.items())),
        "files_in_parsed_languages": supported,
        # the M2 gate: of the files whose language has a grammar, how many parsed cleanly
        "coverage.files": round(parsed / supported, 4) if supported else 0.0,
        "skipped": dict(sorted(skipped.items())),
    }


def boundary_integrity(conn: sqlite3.Connection, root: str) -> dict[str, Any]:
    """Every line of a parsed file must be inside exactly one chunk, or be blank.

    This is the machine form of "chunk boundaries land on syntax nodes and nothing is lost":
    overlaps mean text is counted twice (and will occupy two top-k slots), holes mean text is
    unreachable by any query. Blank lines are allowed to fall outside chunks — the chunker
    deliberately drops blank-only runs rather than indexing whitespace.
    """
    from pathlib import Path

    rows = conn.execute(
        "SELECT f.path AS path, c.start_line AS s, c.end_line AS e"
        " FROM files f JOIN chunks c ON c.file_id = f.id"
        " WHERE f.parse_status IN ('parsed','degraded')"
        " ORDER BY f.path, c.start_line"
    ).fetchall()

    by_file: dict[str, list[tuple[int, int]]] = {}
    for row in rows:
        by_file.setdefault(row["path"], []).append((row["s"], row["e"]))

    root_path = Path(root)
    overlaps: list[str] = []
    holes: list[str] = []
    checked = 0

    for path, spans in by_file.items():
        spans.sort()
        checked += 1
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            if s2 <= e1:
                overlaps.append(f"{path}:{e1}/{s2}")

        try:
            lines = (root_path / path).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue

        covered = set()
        for start, end in spans:
            covered.update(range(start, end + 1))
        missing = [n for n in range(1, len(lines) + 1) if n not in covered and lines[n - 1].strip()]
        if missing:
            holes.append(f"{path}:{missing[0]}..{missing[-1]} ({len(missing)} non-blank lines)")

    return {
        "files_checked": checked,
        "overlaps": overlaps[:10],
        "holes": holes[:10],
        "overlap_count": len(overlaps),
        "hole_count": len(holes),
        "ok": not overlaps and not holes,
    }
