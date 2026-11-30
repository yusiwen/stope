"""Two clocks, one index (M8).

The index is useful before it is finished: chunks and the FTS rows land in seconds, vectors stream in
afterwards. These tests pin the properties that make that honest rather than a silent quality drop — an
unfinished index is *incomplete*, not broken, and it must be able to say how much of the dense signal it
currently has.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from stope.index import connect, dense_coverage, embed_pending, index_repo, verify
from stope.search import search


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    (root / "pkg").mkdir(parents=True)
    for index in range(12):
        (root / "pkg" / f"mod{index}.py").write_text(
            f'def handler_{index}(request):\n    """Handle request {index}."""\n    return request + {index}\n',
            encoding="utf-8",
        )
    return root


@pytest.fixture()
def deferred(corpus: Path, tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "lazy.sqlite3")
    index_repo(corpus, conn, defer_embedding=True)
    yield conn
    conn.close()


def test_deferred_index_is_searchable_and_incomplete(deferred: sqlite3.Connection) -> None:
    coverage = dense_coverage(deferred)
    assert coverage["chunks"] > 0
    assert coverage["embedded"] == 0
    assert coverage["complete"] is False

    checks = verify(deferred)
    # Structural integrity holds, embedding completeness does not: the two questions stay separate, because
    # a tool that calls an unfinished index "broken" teaches its user to ignore the word broken.
    assert checks["ok"] is True
    assert checks["embedding"]["complete"] is False
    assert checks["embedding"]["missing"] == checks["chunks"]


def test_lexical_search_works_before_any_vector_exists(deferred: sqlite3.Connection) -> None:
    hits = search(deferred, "handler_7", k=3, signal="bm25")
    assert hits and "handler_7" in (hits[0].symbol or "")


def test_fused_search_on_an_empty_vector_table_still_answers(deferred: sqlite3.Connection) -> None:
    """No vectors at all is the extreme case of a partial index; fusion must degrade, not raise."""
    hits = search(deferred, "handler_7", k=3, signal="fused", alpha=0.6, embedder=_stub_embedder())
    assert hits


def test_empty_vector_table_never_loads_the_embedder(deferred: sqlite3.Connection) -> None:
    """A deferred index is normal, not an edge case: paying a 600 ms model load to fuse nothing is a bug."""

    class Exploding:
        name = "exploding"

        def embed(self, texts):
            raise AssertionError("the embedder must not be touched when there is nothing to embed")

    hits = search(deferred, "handler_7", k=3, signal="fused", alpha=0.6, embedder=Exploding())
    assert hits
    assert search(deferred, "handler_7", k=3, signal="dense", embedder=Exploding()) == []


def test_embed_pending_finishes_the_dense_signal(deferred: sqlite3.Connection) -> None:
    before = dense_coverage(deferred)
    result = embed_pending(deferred, backend="hashing", batch=4)
    after = dense_coverage(deferred)

    assert result["embedded"] == before["missing"]
    assert result["remaining"] == 0
    assert after["complete"] is True
    assert verify(deferred)["embedding"]["complete"] is True


def test_embed_pending_is_resumable_in_batches(deferred: sqlite3.Connection) -> None:
    """`limit` is the interrupt: each batch commits, so a kill costs one batch and the rest remains queued."""
    total = dense_coverage(deferred)["missing"]
    steps = []
    while True:
        result = embed_pending(deferred, backend="hashing", limit=5, batch=2)
        steps.append((result["embedded"], result["remaining"]))
        if result["remaining"] == 0:
            break
    assert sum(embedded for embedded, _remaining in steps) == total
    assert steps[-1][1] == 0
    assert dense_coverage(deferred)["complete"] is True


def test_deferred_then_embedded_equals_a_direct_index(corpus: Path, tmp_path: Path) -> None:
    """The point of deferring is that it changes *when*, never *what*: fingerprints must match exactly."""
    direct = connect(tmp_path / "direct.sqlite3")
    index_repo(corpus, direct, backend="hashing")
    lazy = connect(tmp_path / "lazy2.sqlite3")
    index_repo(corpus, lazy, defer_embedding=True)
    embed_pending(lazy, backend="hashing")
    try:
        import numpy as np

        from stope.eval.incremental import vector_fingerprints

        left, right = vector_fingerprints(direct), vector_fingerprints(lazy)
        assert left.keys() == right.keys()
        assert all(np.allclose(left[key], right[key], atol=1e-6) for key in left)
    finally:
        direct.close()
        lazy.close()


def _stub_embedder():
    from stope.embed import get_embedder

    return get_embedder("hashing")
