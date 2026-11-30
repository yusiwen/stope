"""Emit a symbol-level golden set for a Go corpus, the same way the Python set was built.

The point of a second language in this project is not that files parse — it is that the *retrieval
instrument* works on it. So this script reuses the identical shape: one row per symbol, the query is the
symbol a developer would type, and the expected span is taken from the chunker rather than typed by hand
(so the set survives a re-chunk).

Usage:
    uv run python scripts/build_golden_gin.py --db /tmp/multi.db --repo gin \
        --out eval/golden/gin.jsonl --corpus ~/.cache/stope/corpora/gin
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

#: Symbols a Go developer would actually search for, chosen for being exported, distinctive and answered
#: by one span. Deliberately not "the ten easiest": two of these are only findable through their doc
#: comment, which is what the leading-comment rule in the chunker exists for.
TARGETS = [
    "Engine.ServeHTTP",
    "Engine.Run",
    "Context.BindJSON",
    "Context.Abort",
    "RouterGroup.Use",
    "Engine.LoadHTMLGlob",
    "Context.Set",
    "Engine.NoRoute",
    "Context.ShouldBindQuery",
    "RecoveryWithWriter",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--repo", default="gin")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    rows: list[dict[str, object]] = []
    for index, symbol in enumerate(TARGETS, start=1):
        row = conn.execute(
            "SELECT f.path AS path, c.start_line AS s, c.end_line AS e, c.symbol_kind AS kind"
            " FROM chunks c JOIN files f ON f.id = c.file_id JOIN repos r ON r.id = f.repo_id"
            " WHERE r.name = ? AND c.symbol = ? AND f.path NOT LIKE '%_test.go'"
            " ORDER BY f.path, c.start_line LIMIT 1",
            (args.repo, symbol),
        ).fetchone()
        if row is None:
            print(f"  missing: {symbol}", file=sys.stderr)
            continue
        rows.append(
            {
                "id": f"g{index:02d}",
                "query": symbol,
                "path": row["path"],
                "start_line": row["s"],
                "end_line": row["e"],
                "kind": "symbol",
            }
        )
    conn.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"wrote {len(rows)} row(s) to {out}")
    return 0 if len(rows) >= 8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
