"""Parse/scan coverage, plus the boundary-integrity check that backs the M2 gate.

Reported per language: files seen, files chunked, files skipped and why. A retrieval
number is meaningless without it — an engine that silently ignores a third of the
repository can still look good on the third it indexed.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from pathlib import Path

from ..chunk_ast import GRAMMARS
from ..scan import scan_repo


def repo_scope(conn: sqlite3.Connection, root: str | None) -> int | None:
    """The repo id that a coverage run is about, or None for "every repo in the index".

    Necessary because an index can hold several repositories: scanning one root and then counting *all*
    indexed files produces ratios above 100%, which is how the multi-repo bug first showed up.
    """
    if root is None:
        return None
    resolved = str(Path(root).resolve())
    row = conn.execute("SELECT id FROM repos WHERE root = ?", (resolved,)).fetchone()
    if row is not None:
        return int(row["id"])
    rows = conn.execute("SELECT id FROM repos").fetchall()
    return int(rows[0]["id"]) if len(rows) == 1 else None


def coverage_report(
    conn: sqlite3.Connection,
    root: str,
    *,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    kwargs = {"max_bytes": max_bytes} if max_bytes else {}
    refs, skipped = scan_repo(root, **kwargs)
    scope = repo_scope(conn, root)
    where = "" if scope is None else " WHERE repo_id = ?"
    args: tuple[Any, ...] = () if scope is None else (scope,)

    by_language: dict[str, dict[str, int]] = {}
    for ref in refs:
        slot = by_language.setdefault(ref.language, {"files": 0, "chunked": 0, "chunks": 0})
        slot["files"] += 1

    indexed = {
        row["language"]: row["n"]
        for row in conn.execute(
            "SELECT f.language AS language, COUNT(DISTINCT f.id) AS n FROM files f"
            + (" WHERE f.repo_id = ?" if scope is not None else "")
            + " GROUP BY f.language",
            args,
        )
    }
    chunk_counts = {
        row["language"]: row["n"]
        for row in conn.execute(
            "SELECT f.language AS language, COUNT(c.id) AS n"
            " FROM files f JOIN chunks c ON c.file_id = f.id"
            + (" WHERE f.repo_id = ?" if scope is not None else "")
            + " GROUP BY f.language",
            args,
        )
    }
    for language, slot in by_language.items():
        slot["chunked"] = indexed.get(language, 0)
        slot["chunks"] = chunk_counts.get(language, 0)
        slot["ratio"] = round(slot["chunked"] / slot["files"], 4) if slot["files"] else 0.0

    status_counts = {
        row["parse_status"]: row["n"]
        for row in conn.execute(
            "SELECT parse_status, COUNT(*) AS n FROM files" + where + " GROUP BY parse_status", args
        )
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


def boundary_integrity(conn: sqlite3.Connection, root: str | None = None) -> dict[str, Any]:
    """Every line of a parsed file must be inside exactly one chunk, or be blank.

    This is the machine form of "chunk boundaries land on syntax nodes and nothing is lost":
    overlaps mean text is counted twice (and will occupy two top-k slots), holes mean text is
    unreachable by any query. Blank lines are allowed to fall outside chunks — the chunker
    deliberately drops blank-only runs rather than indexing whitespace.

    Files are keyed by *(repo, path)*, not by path: two repositories in one index routinely contain the
    same relative path, and grouping by path alone merged their spans into a false overlap.
    """
    scope = repo_scope(conn, root)
    sql = (
        "SELECT r.name AS repo, r.root AS repo_root, f.path AS path,"
        " c.start_line AS s, c.end_line AS e"
        " FROM files f JOIN chunks c ON c.file_id = f.id JOIN repos r ON r.id = f.repo_id"
        " WHERE f.parse_status IN ('parsed','degraded')"
    )
    args: tuple[Any, ...] = ()
    if scope is not None:
        sql += " AND f.repo_id = ?"
        args = (scope,)
    sql += " ORDER BY r.name, f.path, c.start_line"

    by_file: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
    repo_root: dict[tuple[str, str, str], str] = {}
    for row in conn.execute(sql, args):
        key = (row["repo"], row["repo_root"], row["path"])
        by_file.setdefault(key, []).append((row["s"], row["e"]))
        repo_root[key] = row["repo_root"]

    overlaps: list[str] = []
    holes: list[str] = []
    checked = 0

    for key, spans in by_file.items():
        repo_name, base, path = key
        spans.sort()
        checked += 1
        label = f"{repo_name}/{path}"
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            if s2 <= e1:
                overlaps.append(f"{label}:{e1}/{s2}")

        try:
            lines = (Path(base) / path).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue

        covered: set[int] = set()
        for start_line, end_line in spans:
            covered.update(range(start_line, end_line + 1))
        missing = [n for n in range(1, len(lines) + 1) if n not in covered and lines[n - 1].strip()]
        if missing:
            holes.append(f"{label}:{missing[0]}..{missing[-1]} ({len(missing)} non-blank lines)")

    return {
        "files_checked": checked,
        "overlaps": overlaps[:10],
        "holes": holes[:10],
        "overlap_count": len(overlaps),
        "hole_count": len(holes),
        "ok": not overlaps and not holes,
    }
