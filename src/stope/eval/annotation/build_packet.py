"""Build the blind annotation packet: questions plus a candidate answer pool per question.

Three decisions this file exists to enforce:

1. **The pool is not the engine's own top-k.** A golden set whose candidates come only from the ranker can never
   contain an answer the ranker missed, so agreement on it would measure nothing about recall. Candidates are
   the union of the engine's fused top-k, ripgrep's first hits, and any location a human proposes — deduplicated
   and shuffled with a per-item seed so position carries no information.
2. **The packet carries no truth.** No engine score, no rank, no "correct" marker, no other annotator's answer.
   Blindness is a property of the file, not a request in a README.
3. **Identity is `path:start-end`.** A line range survives re-indexing of an unchanged chunk and is what the
   golden set already stores, so resolving an item back to a location needs no join.

Usage:
    python -m stope.eval.annotation.build_packet \
        --db /tmp/multi.db --repo requests --root ~/.cache/stope/corpora/requests \
        --questions eval/golden/requests-v2.questions.jsonl --out eval/annotation/packet-requests.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_CANDIDATES = 12
SNIPPET_CHARS = 150
SNIPPET_LINES = 3


@dataclass(frozen=True, slots=True)
class Candidate:
    cid: str
    path: str
    start_line: int
    end_line: int
    symbol: str | None
    snippet: str

    def to_json(self) -> dict[str, Any]:
        return {
            "cid": self.cid,
            "path": self.path,
            "lines": f"{self.start_line}-{self.end_line}",
            "symbol": self.symbol,
            "snippet": self.snippet,
        }


def _snippet(text: str) -> str:
    head = [line.rstrip() for line in text.splitlines() if line.strip()][:SNIPPET_LINES]
    joined = " / ".join(head)
    return joined[:SNIPPET_CHARS] + ("…" if len(joined) > SNIPPET_CHARS else "")


def _symbol_span(conn: sqlite3.Connection, repo: str, path: str, symbol: str) -> Candidate | None:
    """The whole symbol, stitched from every chunk the chunker split it into.

    A long function is chunked at statement boundaries, so an `except` block that converts an exception can live
    in a slice whose neighbour is the one the ranker returns. Neither slice contains the answer by itself, and the
    annotator is offered two wrong candidates for a question that does have an answer. This reassembles the
    function's full range so the region is representable at all.
    """
    row = conn.execute(
        """
        SELECT f.path, MIN(c.start_line) AS lo, MAX(c.end_line) AS hi
        FROM chunks c JOIN files f ON f.id = c.file_id JOIN repos r ON r.id = f.repo_id
        WHERE r.name = ? AND f.path = ? AND c.symbol = ?
        """,
        (repo, path, symbol),
    ).fetchone()
    if row is None or row["lo"] is None:
        return None
    if row["lo"] == row["hi"]:
        return None
    text_row = conn.execute(
        """
        SELECT group_concat(c.text, '') AS body
        FROM chunks c JOIN files f ON f.id = c.file_id JOIN repos r ON r.id = f.repo_id
        WHERE r.name = ? AND f.path = ? AND c.symbol = ? ORDER BY c.start_line
        """,
        (repo, path, symbol),
    ).fetchone()
    return Candidate(
        cid=f"{row['path']}:{row['lo']}-{row['hi']}",
        path=row["path"],
        start_line=int(row["lo"]),
        end_line=int(row["hi"]),
        symbol=symbol,
        snippet=_snippet(text_row["body"] if text_row else ""),
    )


def _enclosing(conn: sqlite3.Connection, repo: str, path: str, start: int, end: int) -> Candidate | None:
    """The chunk that contains a hit's range — usually the whole function the hit is a slice of.

    Chunking splits a long function at statement boundaries, so the engine's top hit is often the *neighbouring*
    slice rather than the one holding the line the question is about (the `except` block that converts an
    exception, for instance). Without this expansion the candidate pool systematically omits the answer and the
    annotation round measures the chunker instead of the question.
    """
    row = conn.execute(
        """
        SELECT f.path, c.start_line, c.end_line, c.symbol, c.text
        FROM chunks c JOIN files f ON f.id = c.file_id JOIN repos r ON r.id = f.repo_id
        WHERE r.name = ? AND f.path = ? AND c.start_line <= ? AND c.end_line >= ?
              AND (c.end_line - c.start_line) > (? - ?)
        ORDER BY (c.end_line - c.start_line) ASC LIMIT 1
        """,
        (repo, path, start, end, end, start),
    ).fetchone()
    if row is None:
        return None
    return Candidate(
        cid=f"{row['path']}:{row['start_line']}-{row['end_line']}",
        path=row["path"],
        start_line=row["start_line"],
        end_line=row["end_line"],
        symbol=row["symbol"],
        snippet=_snippet(row["text"]),
    )


def _chunk_for_line(conn: sqlite3.Connection, repo: str, path: str, line: int) -> Candidate | None:
    row = conn.execute(
        """
        SELECT f.path, c.start_line, c.end_line, c.symbol, c.text
        FROM chunks c JOIN files f ON f.id = c.file_id JOIN repos r ON r.id = f.repo_id
        WHERE r.name = ? AND f.path = ? AND c.start_line <= ? AND c.end_line >= ?
        ORDER BY (c.end_line - c.start_line) ASC LIMIT 1
        """,
        (repo, path, line, line),
    ).fetchone()
    if row is None:
        return None
    return Candidate(
        cid=f"{row['path']}:{row['start_line']}-{row['end_line']}",
        path=row["path"],
        start_line=row["start_line"],
        end_line=row["end_line"],
        symbol=row["symbol"],
        snippet=_snippet(row["text"]),
    )


def _engine_candidates(conn: sqlite3.Connection, repo: str, query: str, k: int) -> list[Candidate]:
    """The engine's own top-k — inside the repo the packet is for.

    Without the repo filter a two-repo index hands Go chunks to a Python question, and the annotator spends the
    round rejecting candidates that could never be right. (Found by reading the first rebuilt packet: r12 was
    offered `internal/bytesconv/bytesconv_test.go` as an answer to a question about request bodies.)
    """
    from ...search import search

    try:
        hits = search(conn, query, k=k, signal="fused", rerank="structural", repos=[repo])
    except Exception:  # an index with no vectors still yields lexical hits
        hits = search(conn, query, k=k, signal="bm25", repos=[repo])
    out: list[Candidate] = []
    for hit in hits:
        # `Hit` carries the location, not the text; the snippet comes from the chunk the location names, so the
        # packet shows what the user would see rather than a re-rendered guess.
        # `Hit` carries location + score but not always the symbol; both come from the chunk the location names,
        # and the symbol is what lets the pool reassemble a function the chunker split into slices.
        row = conn.execute(
            "SELECT text, symbol FROM chunks c JOIN files f ON f.id = c.file_id"
            " WHERE f.path = ? AND c.start_line = ? AND c.end_line = ? LIMIT 1",
            (hit.path, hit.start_line, hit.end_line),
        ).fetchone()
        out.append(
            Candidate(
                cid=f"{hit.path}:{hit.start_line}-{hit.end_line}",
                path=hit.path,
                start_line=hit.start_line,
                end_line=hit.end_line,
                symbol=(row["symbol"] if row else None) or getattr(hit, "symbol", None),
                snippet=_snippet(row["text"] if row else ""),
            )
        )
    return out


def _ripgrep_candidates(root: Path, repo: str, conn: sqlite3.Connection, query: str, k: int) -> list[Candidate]:
    if shutil.which("rg") is None:
        return []
    tokens = [t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", query)]
    if not tokens:
        return []
    out: list[Candidate] = []
    seen_paths: set[str] = set()
    for token in tokens[:3]:
        try:
            proc = subprocess.run(
                ["rg", "--line-number", "--no-heading", "--max-count", "2", "-i", "-w", token, str(root)],
                capture_output=True,
                text=True,
                timeout=20,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        for line in proc.stdout.splitlines()[:k]:
            parts = line.split(":", 2)
            if len(parts) < 2:
                continue
            try:
                file_part, line_no = parts[0], int(parts[1])
            except ValueError:
                continue
            try:
                rel = str(Path(file_part).resolve().relative_to(root.resolve()))
            except ValueError:
                rel = Path(file_part).name
            if rel in seen_paths:
                continue
            candidate = _chunk_for_line(conn, repo, rel, line_no)
            if candidate is not None:
                out.append(candidate)
                seen_paths.add(rel)
    return out


def _hint_candidates(conn: sqlite3.Connection, repo: str, hints: list[str]) -> list[Candidate]:
    out: list[Candidate] = []
    for hint in hints:
        rows = conn.execute(
            """
            SELECT f.path, c.start_line, c.end_line, c.symbol, c.text
            FROM chunks c JOIN files f ON f.id = c.file_id JOIN repos r ON r.id = f.repo_id
            WHERE r.name = ? AND (c.symbol = ? OR c.symbol = ? OR f.path = ?)
            ORDER BY (c.end_line - c.start_line) DESC LIMIT 1
            """,
            (repo, hint, hint.split("::")[-1], hint),
        ).fetchall()
        for row in rows:
            out.append(
                Candidate(
                    cid=f"{row['path']}:{row['start_line']}-{row['end_line']}",
                    path=row["path"],
                    start_line=row["start_line"],
                    end_line=row["end_line"],
                    symbol=row["symbol"],
                    snippet=_snippet(row["text"]),
                )
            )
    return out


def build_item(conn: sqlite3.Connection, repo: str, root: Path, item: dict[str, Any]) -> dict[str, Any]:
    """Union of four sources, taken round-robin, then shuffled for display.

    Capping after a shuffle evicts candidates at random, which once dropped the whole-function span that contained
    the answer to five `error` items. Round-robin across sources keeps the pool diverse under the cap; the shuffle
    afterwards is what makes position uninformative (the cap must not be decided by it).
    """
    engine_hits = _engine_candidates(conn, repo, item["query"], 6)
    spans: list[Candidate] = []
    for hit in engine_hits:
        if hit.symbol:
            span = _symbol_span(conn, repo, hit.path, hit.symbol)
            if span is not None:
                spans.append(span)
    sources = [
        engine_hits,
        spans,
        _ripgrep_candidates(root, repo, conn, item["query"], 4),
        _hint_candidates(conn, repo, item.get("hints", [])),
    ]

    unique: dict[str, Candidate] = {}
    exhausted = False
    depth = 0
    while not exhausted and len(unique) < MAX_CANDIDATES:
        exhausted = True
        for source in sources:
            if depth < len(source):
                exhausted = False
                candidate = source[depth]
                unique.setdefault(candidate.cid, candidate)
                if len(unique) >= MAX_CANDIDATES:
                    break
        depth += 1

    ordered = list(unique.values())
    seed = int(hashlib.sha256(item["id"].encode()).hexdigest()[:8], 16)
    random.Random(seed).shuffle(ordered)

    return {
        "id": item["id"],
        "kind": item.get("kind", "unclassified"),
        "query": item["query"],
        "candidates": [candidate.to_json() for candidate in ordered],
    }


def build(db: Path, repo: str, root: Path, questions: Path, out: Path) -> dict[str, Any]:
    from ...index import connect

    items = [json.loads(line) for line in questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    conn = connect(db)
    try:
        packet_items = [build_item(conn, repo, root, item) for item in items]
    finally:
        conn.close()

    payload = {
        "repo": repo,
        "root": str(root),
        "count": len(packet_items),
        "kinds": sorted({item["kind"] for item in packet_items}),
        "items": packet_items,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="build a blind annotation packet")
    parser.add_argument("--db", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    payload = build(Path(args.db), args.repo, Path(args.root), Path(args.questions), Path(args.out))
    sizes = [len(item["candidates"]) for item in payload["items"]]
    print(f"packet: {payload['count']} items, kinds={payload['kinds']}, candidates {min(sizes)}-{max(sizes)}")
    thin = [item["id"] for item in payload["items"] if len(item["candidates"]) < 4]
    if thin:
        print(f"warning: {len(thin)} item(s) with fewer than 4 candidates: {thin[:8]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
