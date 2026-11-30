"""Chunk-level reuse: the incremental decision made at the right granularity.

The property that matters is not "the index is fast", it is **what gets re-embedded**. A line inserted
at the top of a file shifts every span below it; if chunks were identified by position, that innocent
edit would dirty the whole file. These tests pin the behaviour down with counters, not timings.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from stope.eval.incremental import compare_vectors, equivalence, vector_fingerprints
from stope.index import chunk_fingerprints, connect, index_repo, plan_reuse, verify
from stope.models import SCHEMA_VERSION

SOURCE = '''"""Module docstring."""


def alpha(x):
    """Return x."""
    return x


def beta(y):
    """Return y twice."""
    return y * 2


def gamma(z):
    """Return nothing."""
    return None
'''


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "reuse"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "mod.py").write_text(SOURCE, encoding="utf-8")
    return root


def _index(root: Path, db: Path, **kwargs: object):
    conn = connect(db)
    init = index_repo(root, conn, **kwargs)  # type: ignore[arg-type]
    return conn, init


def test_edit_inside_one_function_reembeds_one_chunk(repo: Path, tmp_path: Path) -> None:
    conn, first = _index(repo, tmp_path / "i.sqlite3")
    total = first.chunks
    assert total >= 3

    path = repo / "pkg" / "mod.py"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('    """Return y twice."""', '    """Return y, doubled."""'), encoding="utf-8")

    stats = index_repo(repo, conn)
    assert stats.chunks_embedded == 1, "a one-function edit must embed exactly one chunk"
    assert stats.reused_chunks == total - 1
    assert stats.chunks_new == 1
    assert stats.chunks_dropped == 1
    assert verify(conn)["ok"] is True
    conn.close()


def test_line_shift_keeps_ids(repo: Path, tmp_path: Path) -> None:
    """Inserting a line shifts every span below it — the chunks must keep their identity anyway.

    A chunk that merely *moved* is the same chunk. This is the property a positional identity cannot
    have, and it is why the reuse key is content plus symbol.
    """
    conn, first = _index(repo, tmp_path / "shift.sqlite3")
    before = {
        r["sha256"]: r["id"] for r in conn.execute("SELECT id, sha256 FROM chunks")
    }

    path = repo / "pkg" / "mod.py"
    text = path.read_text(encoding="utf-8")
    # a comment inside `alpha`, after its first statement: nothing below it changes text, only line numbers
    path.write_text(text.replace('    return x\n', '    return x\n    # shifted\n', 1), encoding="utf-8")

    stats = index_repo(repo, conn)
    assert stats.chunks_embedded == 1, "only the edited function's chunk is new"
    after = {r["sha256"]: r["id"] for r in conn.execute("SELECT id, sha256 FROM chunks")}

    survived = set(before) & set(after)
    assert len(survived) >= first.chunks - 1
    for sha in survived:
        assert before[sha] == after[sha], "a chunk that only moved must keep its row id (and its vector)"

    checks = verify(conn)
    assert checks["ok"] is True
    assert checks["duplicate_ord"] == 0, "re-ordered chunks must not collide on ord"
    conn.close()


def test_file_granularity_is_the_control(repo: Path, tmp_path: Path) -> None:
    conn, first = _index(repo, tmp_path / "file.sqlite3", reuse="file")
    path = repo / "pkg" / "mod.py"
    path.write_text(path.read_text(encoding="utf-8") + "\n# trailing comment\n", encoding="utf-8")

    stats = index_repo(repo, conn, reuse="file")
    assert stats.chunks_embedded >= first.chunks - 1, "file granularity rebuilds the whole file"
    assert stats.reused_chunks == 0
    conn.close()


def test_deleted_function_drops_without_embedding(repo: Path, tmp_path: Path) -> None:
    conn, _ = _index(repo, tmp_path / "del.sqlite3")
    path = repo / "pkg" / "mod.py"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.split("def gamma")[0], encoding="utf-8")

    stats = index_repo(repo, conn)
    assert stats.chunks_new == 0
    assert stats.chunks_dropped >= 1
    assert verify(conn)["ok"] is True
    conn.close()


def test_renamed_symbol_reembeds_because_symbol_is_in_the_text(repo: Path, tmp_path: Path) -> None:
    """Same body, new name: the embedding text changed, so the vector must be recomputed."""
    conn, _ = _index(repo, tmp_path / "ren.sqlite3")
    path = repo / "pkg" / "mod.py"
    path.write_text(
        path.read_text(encoding="utf-8").replace("def beta(", "def beta_v2("), encoding="utf-8"
    )

    stats = index_repo(repo, conn)
    assert stats.chunks_embedded == 1
    assert stats.chunks_new == 1
    conn.close()


def test_duplicate_content_keeps_stable_identity(tmp_path: Path) -> None:
    """Two identical functions must not swap ids between runs (FIFO matching, not a set)."""
    root = tmp_path / "dup"
    root.mkdir()
    root.joinpath("m.py").write_text(
        "def one():\n    return 1\n\n\ndef two():\n    return 1\n", encoding="utf-8"
    )
    conn = connect(tmp_path / "dup.sqlite3")
    index_repo(root, conn)
    before = conn.execute("SELECT id, ord, symbol FROM chunks ORDER BY ord").fetchall()
    index_repo(root, conn, force=True)
    after = conn.execute("SELECT id, ord, symbol FROM chunks ORDER BY ord").fetchall()
    assert [(r["ord"], r["symbol"]) for r in before] == [(r["ord"], r["symbol"]) for r in after]
    assert verify(conn)["ok"] is True
    conn.close()


def test_plan_reuse_matches_on_content_and_symbol(tmp_path: Path) -> None:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    from stope.index import DDL

    conn.executescript(DDL)
    conn.execute("INSERT INTO repos(id, name, root, indexed_at_ms) VALUES (1, 'test', '/tmp/test', 0)")
    conn.execute(
        "INSERT INTO files(id, repo_id, path, sha256, size, language) VALUES (1, 1, 'a.py', 'f', 1, 'python')"
    )
    conn.executemany(
        "INSERT INTO chunks(id, file_id, ord, start_line, end_line, text, sha256, symbol, symbol_kind)"
        " VALUES (?, 1, ?, 1, 2, 'body', ?, ?, 'function')",
        [(10, 0, "aaa", "f"), (11, 1, "bbb", "g")],
    )
    pieces = [
        (1, 2, "body", "bbb", "g", "function"),  # moved to the front, unchanged content
        (3, 4, "body", "ccc", "h", "function"),  # new
    ]
    kept, dropped = plan_reuse(conn, 1, pieces)
    assert kept == {0: 11}
    assert dropped == 1
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 1
    conn.close()


def test_vectors_are_equivalent_after_mutations(repo: Path) -> None:
    """The property from M1, extended to the vector table with the same 'content must match' rule."""
    result = equivalence(repo, mutations=6, seed=3, sample=6, backend="hashing")
    assert result["equal"] is True, result["only_incremental"] or result["only_full"]
    assert result["vectors_equal"] is True
    assert result["integrity_ok"] is True
    assert result["vector_max_delta"] <= 1e-4


def test_compare_vectors_reports_delta() -> None:
    import numpy as np

    left = {("a.py", 0, "x"): np.array([1.0, 0.0], dtype=np.float32)}
    right = {("a.py", 0, "x"): np.array([1.0, 1e-6], dtype=np.float32)}
    equal, delta = compare_vectors(left, right)
    assert equal is True and delta < 1e-4
    equal, delta = compare_vectors(left, {("a.py", 0, "x"): np.array([1.0, 1.0], dtype=np.float32)})
    assert equal is False and delta > 0.5
    assert compare_vectors(left, {}) == (False, float("inf"))


def test_schema_version_bumped_for_m4() -> None:
    assert SCHEMA_VERSION >= 4, "M4 changes the update contract; the version must say so"
