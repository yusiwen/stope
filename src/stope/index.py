"""The index: one SQLite file, written transactionally, updated incrementally.

Three invariants (CHARTER §5) show up here:

1. every chunk carries ``file_id``, its line span and its symbol path;
2. ``files.sha256`` decides whether a file is rescanned, ``chunks.sha256`` is the
   identity the equivalence test compares;
3. a chunk can always be mapped back to ``file:line`` — the columns are on the row,
   not reconstructed from offsets.

Incremental update is a decision, not an optimisation: an unchanged file's chunks are
never rewritten (``reused_chunks`` counts them), so a one-line edit costs one file's
worth of work. The property test in ``tests/test_incremental.py`` proves that the
incremental result is identical to a full rebuild.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path

from . import chunk_ast, vectors
from .chunk import DEFAULT_MAX_CHARS, chunk_text
from .embed import embedding_text, get_embedder
from .models import REQUIRED_TABLES, SCHEMA_VERSION, IndexStats
from .scan import DEFAULT_MAX_BYTES, scan_repo

DDL = """
CREATE TABLE IF NOT EXISTS meta (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS repos (
    id           INTEGER PRIMARY KEY,
    name         TEXT    NOT NULL UNIQUE,
    root         TEXT    NOT NULL,
    indexed_at_ms INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS files (
    id           INTEGER PRIMARY KEY,
    repo_id      INTEGER NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    path         TEXT    NOT NULL,
    sha256       TEXT    NOT NULL,
    size         INTEGER NOT NULL,
    language     TEXT    NOT NULL,
    parse_status TEXT    NOT NULL DEFAULT 'fallback',  -- parsed | degraded | fallback
    UNIQUE (repo_id, path)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY,
    file_id     INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    ord         INTEGER NOT NULL,
    start_line  INTEGER NOT NULL,
    end_line    INTEGER NOT NULL,
    text        TEXT    NOT NULL,
    sha256      TEXT    NOT NULL,
    symbol      TEXT,
    symbol_kind TEXT    NOT NULL DEFAULT 'module'
);

CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_id, ord);
CREATE INDEX IF NOT EXISTS idx_files_repo ON files(repo_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);
"""


def default_db_path(root: str | os.PathLike[str]) -> Path:
    """Index location: the XDG cache, keyed by the repo's absolute path.

    Keeping it out of the repository means indexing never dirties a working tree; pass
    ``--db`` when you want the index inside the repo (the book's "one file you can
    commit" demonstration).
    """
    root_abs = str(Path(root).resolve())
    digest = hashlib.sha1(root_abs.encode()).hexdigest()[:12]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "stope"
    cache.mkdir(parents=True, exist_ok=True)
    return cache / f"{digest}.sqlite3"


def connect(db_path: str | os.PathLike[str]) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), isolation_level=None)  # explicit transactions
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(DDL)
    vectors.init_schema(conn)
    conn.execute("INSERT OR IGNORE INTO meta(k, v) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT INTO meta(k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (key, value))


def _drop_file_chunks(conn: sqlite3.Connection, file_id: int) -> int:
    row = conn.execute("SELECT COUNT(*) AS n FROM chunks WHERE file_id = ?", (file_id,)).fetchone()
    n = row["n"] if row else 0
    conn.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE file_id = ?)", (file_id,))
    conn.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))  # vectors cascade
    return n


def _drop_chunks(conn: sqlite3.Connection, chunk_ids: Sequence[int]) -> None:
    """Delete chunks by id: FTS row, chunk row, and (by cascade) the vector."""
    for chunk_id in chunk_ids:
        conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (chunk_id,))
        conn.execute("DELETE FROM chunks WHERE id = ?", (chunk_id,))


def plan_reuse(
    conn: sqlite3.Connection,
    file_id: int,
    pieces: Sequence[tuple[int, int, str, str, str | None, str]],
) -> tuple[dict[int, int], int]:
    """Match new chunk pieces against the file's existing chunks; return ``(piece index -> chunk id, dropped)``.

    A chunk is identifiable by **content plus symbol**, not by position. Positions are the one thing an
    edit always destroys: inserting a line at the top of a file shifts every span below it, so any
    line-number or ordinal identity would mark every chunk stale and force a full re-embedding of the
    file — which is exactly what M1-M3 did.

    ``symbol`` is part of the key because it is part of the embedded text; the same body under a renamed
    function is a different vector, so reusing it would keep a stale embedding.

    Duplicates (a file with two identical functions) are matched in document order, so repeated runs
    against the same content are stable rather than shuffling ids.
    """
    rows = conn.execute(
        "SELECT id, sha256, symbol FROM chunks WHERE file_id = ? ORDER BY ord", (file_id,)
    ).fetchall()
    pool: dict[tuple[str, str | None], list[int]] = {}
    for row in rows:
        pool.setdefault((row["sha256"], row["symbol"]), []).append(int(row["id"]))

    kept: dict[int, int] = {}
    for index, (_start, _end, _body, digest, symbol, _kind) in enumerate(pieces):
        bucket = pool.get((digest, symbol))
        if bucket:
            kept[index] = bucket.pop(0)

    stale = [chunk_id for bucket in pool.values() for chunk_id in bucket]
    if stale:
        _drop_chunks(conn, stale)
    return kept, len(stale)


def _write_chunks(
    conn: sqlite3.Connection,
    file_id: int,
    pieces: list[tuple[int, int, str, str, str | None, str]],
    kept: dict[int, int],
) -> list[tuple[int, str | None, str]]:
    """Write the file's chunks, reusing the ones in ``kept``; return the new ones needing vectors.

    A reused chunk keeps its id, its FTS row and its vector — only its position is updated. That is the
    whole saving: unchanged text costs no embedding, no FTS write and no row churn.
    """
    pending: list[tuple[int, str | None, str]] = []
    for ord_, (start, end, body, digest, symbol, kind) in enumerate(pieces):
        reused = kept.get(ord_)
        if reused is not None:
            conn.execute(
                "UPDATE chunks SET ord = ?, start_line = ?, end_line = ?, symbol_kind = ? WHERE id = ?",
                (ord_, start, end, kind, reused),
            )
            continue
        cur = conn.execute(
            "INSERT INTO chunks(file_id, ord, start_line, end_line, text, sha256, symbol, symbol_kind)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (file_id, ord_, start, end, body, digest, symbol, kind),
        )
        chunk_id = int(cur.lastrowid or 0)
        conn.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)", (chunk_id, body))
        pending.append((chunk_id, symbol, body))
    return pending


def _chunk_file(text: str, language: str, *, max_chars: int) -> tuple[list[tuple[int, int, str, str, str | None, str]], str]:
    """Chunk one file: syntax-aware when a grammar exists, paragraph windows otherwise."""
    if language in chunk_ast.GRAMMARS:
        result = chunk_ast.chunk_source(text, language, max_chars=max_chars)
        pieces = [(p.start_line, p.end_line, p.text, p.sha256, p.symbol, p.symbol_kind) for p in result.pieces]
        return pieces, result.status
    pieces = [(s, e, body, digest, None, "module") for s, e, body, digest in chunk_text(text, max_chars=max_chars)]
    return pieces, "fallback"


def index_repo(
    root: str | os.PathLike[str],
    conn: sqlite3.Connection,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_chars: int = DEFAULT_MAX_CHARS,
    force: bool = False,
    dense: bool = True,
    defer_embedding: bool = False,
    backend: str | None = None,
    model: str | None = None,
    reuse: str = "chunk",
    repo: str | None = None,
) -> IndexStats:
    """Bring the index for ``root`` up to date. Idempotent; safe to interrupt.

    ``reuse`` selects the granularity of the incremental decision:

    * ``"chunk"`` (default) — a changed file keeps every chunk whose content and symbol survived; only
      genuinely new chunks are embedded. An edit inside one function re-embeds one chunk.
    * ``"file"`` — every chunk of a changed file is rebuilt, which is what M1-M3 did. Kept so the
      benchmark can measure the difference instead of asserting it.

    ``defer_embedding`` writes the chunks and leaves their vectors pending, so the index is searchable
    lexically in seconds on a corpus that would take minutes to embed. ``embed_pending`` finishes the job
    later, in resumable batches; ``dense_coverage`` reports how much of the index the dense signal
    currently covers. A deferred index is *incomplete*, not broken — ``verify`` keeps those two apart.
    """
    started = time.monotonic()
    root_path = Path(root).resolve()
    stats = IndexStats()

    repo_name = (repo or root_path.name or "root").strip() or "root"
    refs, skipped = scan_repo(root_path, max_bytes=max_bytes)
    stats.scanned = len(refs)
    stats.skipped = sum(skipped.values())
    stats.skip_reasons = dict(sorted(skipped.items()))

    init_schema(conn)
    conn.execute("BEGIN IMMEDIATE")
    embedded = 0
    pending: list[tuple[int, str, str | None, str]] = []
    try:
        conn.execute(
            "INSERT INTO repos(name, root, indexed_at_ms) VALUES (?, ?, ?)"
            " ON CONFLICT(name) DO UPDATE SET root=excluded.root, indexed_at_ms=excluded.indexed_at_ms",
            (repo_name, str(root_path), int(time.time() * 1000)),
        )
        repo_id = int(conn.execute("SELECT id FROM repos WHERE name = ?", (repo_name,)).fetchone()["id"])

        # Scoped to this repository: another repo's files are not "missing", they are simply not ours.
        existing = {
            row["path"]: (row["id"], row["sha256"])
            for row in conn.execute(
                "SELECT id, path, sha256 FROM files WHERE repo_id = ?", (repo_id,)
            )
        }
        seen: set[str] = set()

        for ref in refs:
            seen.add(ref.path)
            prev = existing.get(ref.path)

            if prev and prev[1] == ref.sha256 and not force:
                stats.unchanged += 1
                row = conn.execute("SELECT COUNT(*) AS n FROM chunks WHERE file_id = ?", (prev[0],)).fetchone()
                stats.reused_chunks += row["n"] if row else 0
                continue

            if prev:
                file_id = prev[0]
                conn.execute(
                    "UPDATE files SET sha256 = ?, size = ?, language = ?, parse_status = 'fallback' WHERE id = ?",
                    (ref.sha256, ref.size, ref.language, file_id),
                )
            else:
                cur = conn.execute(
                    "INSERT INTO files(repo_id, path, sha256, size, language) VALUES (?, ?, ?, ?, ?)",
                    (repo_id, ref.path, ref.sha256, ref.size, ref.language),
                )
                file_id = int(cur.lastrowid or 0)

            try:
                text = Path(ref.abspath).read_text(encoding="utf-8", errors="replace")
            except OSError:
                stats.skip_reasons["unreadable"] = stats.skip_reasons.get("unreadable", 0) + 1
                stats.skipped += 1
                continue

            pieces, status = _chunk_file(text, ref.language, max_chars=max_chars)
            conn.execute("UPDATE files SET parse_status = ? WHERE id = ?", (status, file_id))

            kept: dict[int, int] = {}
            if prev and reuse == "chunk":
                kept, dropped = plan_reuse(conn, file_id, pieces)
                stats.chunks_dropped += dropped
                stats.reused_chunks += len(kept)
            elif prev:
                stats.chunks_dropped += _drop_file_chunks(conn, file_id)

            inserted = _write_chunks(conn, file_id, pieces, kept)
            stats.chunks_new += len(inserted)
            pending.extend((chunk_id, ref.path, symbol, body) for chunk_id, symbol, body in inserted)
            stats.indexed += 1
            stats.chunks += len(pieces)
            if status == "parsed":
                stats.files_parsed += 1
            elif status == "degraded":
                stats.files_degraded += 1
            else:
                stats.files_fallback += 1
            for _, _, _, _, _symbol, kind in pieces:
                if kind == "function":
                    stats.chunks_function += 1
                elif kind == "class":
                    stats.chunks_class += 1
                else:
                    stats.chunks_module += 1

        for path, (file_id, _sha) in existing.items():
            if path not in seen:
                stats.chunks_dropped += _drop_file_chunks(conn, file_id)
                conn.execute("DELETE FROM files WHERE id = ?", (file_id,))
                stats.removed += 1

        if dense and pending and not defer_embedding:
            embedder = get_embedder(backend, model)
            stats.embed_model = embedder.name
            batch = 64
            for start_idx in range(0, len(pending), batch):
                slice_ = pending[start_idx : start_idx + batch]
                # path and symbol are part of the embedded text on purpose (see embed.embedding_text)
                texts = [embedding_text(path, symbol, body) for _cid, path, symbol, body in slice_]
                matrix = embedder.embed(texts)
                vectors.store_vectors(conn, [(cid, matrix[i]) for i, (cid, _p, _s, _b) in enumerate(slice_)])
                embedded += len(slice_)

        total_chunks = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
        _set_meta(conn, "root", str(root_path))
        _set_meta(conn, "repo", repo_name)
        _set_meta(conn, "indexed_at_ms", str(int(time.time() * 1000)))
        _set_meta(conn, "chunks", str(total_chunks))
        _set_meta(conn, "max_chars", str(max_chars))
        if dense and not defer_embedding:
            _set_meta(conn, "embed_model", stats.embed_model or get_embedder(backend, model).name)
        _set_meta(conn, "vector_count", str(vectors.vector_count(conn)))
        _set_meta(conn, "embed_pending", str(vectors.count_pending(conn)))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    stats.chunks_embedded = embedded
    stats.elapsed_ms = int((time.monotonic() - started) * 1000)
    return stats


def verify(conn: sqlite3.Connection) -> dict[str, object]:
    """Integrity checks. Cheap enough to run before every benchmark."""
    checks: dict[str, object] = {}
    version = conn.execute("SELECT v FROM meta WHERE k = 'schema_version'").fetchone()
    checks["schema_version"] = int(version["v"]) if version else None
    checks["schema_ok"] = checks["schema_version"] == SCHEMA_VERSION

    checks["files"] = conn.execute("SELECT COUNT(*) AS n FROM files").fetchone()["n"]
    checks["chunks"] = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
    checks["fts_rows"] = conn.execute("SELECT COUNT(*) AS n FROM chunks_fts").fetchone()["n"]
    checks["orphan_chunks"] = conn.execute(
        "SELECT COUNT(*) AS n FROM chunks c LEFT JOIN files f ON f.id = c.file_id WHERE f.id IS NULL"
    ).fetchone()["n"]
    checks["missing_fts_rows"] = conn.execute(
        "SELECT COUNT(*) AS n FROM chunks c LEFT JOIN chunks_fts t ON t.rowid = c.id WHERE t.rowid IS NULL"
    ).fetchone()["n"]
    checks["parse_status"] = {
        row["parse_status"]: row["n"]
        for row in conn.execute("SELECT parse_status, COUNT(*) AS n FROM files GROUP BY parse_status")
    }
    checks["chunks_by_kind"] = {
        row["symbol_kind"]: row["n"]
        for row in conn.execute("SELECT symbol_kind, COUNT(*) AS n FROM chunks GROUP BY symbol_kind")
    }
    checks["duplicate_ord"] = conn.execute(
        "SELECT COUNT(*) AS n FROM (SELECT file_id, ord FROM chunks GROUP BY file_id, ord HAVING COUNT(*) > 1)"
    ).fetchone()["n"]
    checks["vectors"] = vectors.vector_count(conn)
    checks["vector_dim"] = vectors.dim_of(conn)
    # Counted from the join, not from ``chunks - vectors``: with `--no-dense` (or a schema old enough to lack
    # the table) the subtraction would report zero missing vectors for an index that has none, which is the
    # difference between "nothing is owed" and "everything is owed".
    try:
        checks["missing_vectors"] = vectors.count_pending(conn)
    except sqlite3.OperationalError:
        checks["missing_vectors"] = checks["chunks"]
    # Two different questions, deliberately not folded into one boolean: is the index *corrupt*, and is it
    # *finished*. A deferred or interrupted embedding run leaves the second false and the first true — and a
    # tool that reports "broken" for that teaches its user to ignore the word.
    checks["embedding"] = {
        "chunks": checks["chunks"],
        "embedded": checks["vectors"],
        "missing": checks["missing_vectors"],
        "complete": checks["missing_vectors"] == 0,
    }
    checks["ok"] = (
        checks["schema_ok"]
        and checks["fts_rows"] == checks["chunks"]
        and checks["orphan_chunks"] == 0
        and checks["missing_fts_rows"] == 0
        and checks["duplicate_ord"] == 0
    )
    return checks


def dense_coverage(conn: sqlite3.Connection) -> dict[str, Any]:
    """How much of the index the dense signal can currently reach.

    ``find --signal fused`` on a deferred index is not a bug: it fuses BM25 against the vectors that exist.
    The number matters because it is the difference between "the answer is not there" and "the answer is
    not embedded yet", and the tool has to be able to say which.
    """
    chunks = int(conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"])
    embedded = vectors.vector_count(conn)
    return {
        "chunks": chunks,
        "embedded": embedded,
        "missing": max(0, chunks - embedded),
        "ratio": (embedded / chunks) if chunks else 0.0,
        "complete": chunks == embedded,
    }


def embed_pending(
    conn: sqlite3.Connection,
    *,
    backend: str | None = None,
    model: str | None = None,
    limit: int | None = None,
    batch: int = 64,
) -> dict[str, object]:
    """Embed the chunks that have no vector yet, one committed batch at a time.

    Resumable by construction: every batch is its own transaction, so an interrupted run loses at most the
    batch it was in, and the next call picks up exactly where it stopped. ``limit`` makes the same property
    testable without killing a process.
    """
    started = time.monotonic()
    sql = (
        "SELECT c.id AS id, f.path AS path, c.symbol AS symbol, c.text AS body"
        " FROM chunks c JOIN files f ON f.id = c.file_id"
        " LEFT JOIN chunk_vectors v ON v.chunk_id = c.id"
        " WHERE v.chunk_id IS NULL ORDER BY c.id"
    )
    params: tuple[object, ...] = ()
    if limit is not None:
        sql += " LIMIT ?"
        params = (int(limit),)
    pending = conn.execute(sql, params).fetchall()

    embedded = 0
    embedder = None
    if pending:
        embedder = get_embedder(backend, model)
        _set_meta(conn, "embed_model", embedder.name)
        for start_idx in range(0, len(pending), batch):
            slice_ = pending[start_idx : start_idx + batch]
            texts = [embedding_text(row["path"], row["symbol"], row["body"]) for row in slice_]
            matrix = embedder.embed(texts)
            conn.execute("BEGIN IMMEDIATE")
            try:
                vectors.store_vectors(conn, [(int(row["id"]), matrix[i]) for i, row in enumerate(slice_)])
                _set_meta(conn, "vector_count", str(vectors.vector_count(conn)))
                _set_meta(conn, "embed_pending", str(vectors.count_pending(conn)))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            embedded += len(slice_)

    elapsed = time.monotonic() - started
    return {
        "pending_at_start": len(pending),
        "embedded": embedded,
        "remaining": vectors.count_pending(conn),
        "model": embedder.name if embedder else None,
        "elapsed_ms": int(elapsed * 1000),
        "chunks_per_s": round(embedded / elapsed, 1) if elapsed > 0 and embedded else 0.0,
    }


def chunk_fingerprints(conn: sqlite3.Connection) -> set[tuple[str, int, int, int, str]]:
    """Canonical chunk identity used by the incremental equivalence test.

    Deliberately excludes ``chunks.id``: a full rebuild numbers rows differently, and
    the property under test is that the *content* is identical.
    """
    rows = conn.execute(
        "SELECT f.path, c.ord, c.start_line, c.end_line, c.sha256"
        " FROM chunks c JOIN files f ON f.id = c.file_id"
    )
    return {(r["path"], r["ord"], r["start_line"], r["end_line"], r["sha256"]) for r in rows}
