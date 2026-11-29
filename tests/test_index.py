"""Index: idempotency, incrementality, and the equivalence property.

The equivalence test is the one that matters. Reruns are cheap and boring; a divergence
between incremental and full rebuild is the failure that silently poisons every number
downstream.
"""

from __future__ import annotations

from pathlib import Path

from stope.eval.incremental import equivalence
from stope.index import chunk_fingerprints, connect, index_repo, verify


def test_index_is_idempotent(corpus: Path, tmp_path: Path) -> None:
    conn = connect(tmp_path / "i.db")
    first = index_repo(corpus, conn)
    second = index_repo(corpus, conn)
    assert first.chunks > 0
    assert second.chunks == 0
    assert second.unchanged == first.indexed
    assert second.reused_chunks == first.chunks
    conn.close()


def test_verify_clean(corpus: Path, tmp_path: Path) -> None:
    conn = connect(tmp_path / "i.db")
    index_repo(corpus, conn)
    checks = verify(conn)
    assert checks["ok"] is True
    assert checks["fts_rows"] == checks["chunks"]
    conn.close()


def test_edit_one_file_keeps_other_chunks(corpus: Path, tmp_path: Path) -> None:
    conn = connect(tmp_path / "i.db")
    index_repo(corpus, conn)
    before = chunk_fingerprints(conn)

    target = corpus / "docs" / "guide.md"
    target.write_text(target.read_text() + "\nNew paragraph about timeouts.\n", encoding="utf-8")
    stats = index_repo(corpus, conn)
    after = chunk_fingerprints(conn)

    assert stats.indexed == 1
    assert stats.unchanged >= 2
    assert after - before  # something changed
    assert len(after) >= len(before)
    conn.close()


def test_deleted_file_leaves_no_residue(corpus: Path, tmp_path: Path) -> None:
    conn = connect(tmp_path / "i.db")
    index_repo(corpus, conn)
    (corpus / "pkg" / "exceptions.py").unlink()
    stats = index_repo(corpus, conn)
    assert stats.removed == 1
    assert verify(conn)["ok"] is True
    assert not any(path.endswith("exceptions.py") for path, *_ in chunk_fingerprints(conn))
    conn.close()


def test_incremental_equals_full_rebuild(corpus: Path) -> None:
    result = equivalence(corpus, mutations=25, seed=7, sample=20)
    assert result["equal"] is True, result
    assert result["chunks_full"] > 0
