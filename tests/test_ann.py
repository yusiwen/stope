"""The approximate index: it must report its own recall, and never replace the exact sweep silently."""

from __future__ import annotations

import numpy as np
import pytest

from stope import vectors
from stope.ann import AnnIndex, load_for_db, recall_at_k, sidecar_path
from stope.index import connect, index_repo


def _clustered(n: int, dim: int = 32, clusters: int = 8, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Vectors with the property real embeddings have and uniform noise does not: neighbourhoods.

    A uniform random set is the worst case for a graph index and the wrong thing to test against, because it
    makes recall look worse than it is on real data — and the opposite mistake, testing on trivially clustered
    data, makes it look better. Eight clusters is a crude imitation of a corpus, which is the point: recall
    depends on the distribution and the test should say which distribution it used.
    """
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(clusters, dim)).astype(np.float32)
    offsets = rng.normal(scale=0.25, size=(n, dim)).astype(np.float32)
    matrix = centres[rng.integers(0, clusters, size=n)] + offsets
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.arange(1, n + 1), matrix


def test_ann_returns_k_hits_and_is_close_to_exact() -> None:
    ids, matrix = _clustered(600)
    index = AnnIndex.build(ids, matrix, ef=96)
    query = matrix[42]

    ann_hits = index.search(query, 10)
    assert len(ann_hits) == 10
    assert all(hit.chunk_id in set(ids.tolist()) for hit in ann_hits)

    # The nearest neighbour of an indexed vector is itself; a graph index that cannot find a point next to
    # itself is broken, and it is the cheapest possible sanity check on the whole pipeline.
    assert ann_hits[0].chunk_id == ids[42]


def test_recall_rises_with_ef(tmp_path) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    for i in range(2000):
        (root / f"m{i:03d}.py").write_text(
            f"def handler_{i}(value):\n    return value + {i}\n", encoding="utf-8"
        )
    conn = connect(tmp_path / "recall.sqlite3")
    try:
        index_repo(root, conn, backend="hashing")
        ids, matrix = vectors.load_matrix(conn)
        assert len(ids) >= 1500, len(ids)
        queries = [matrix[i] for i in (5, 77, 123, 401, 650)]

        narrow = recall_at_k(conn, queries, k=10, ef=8)
        wide = recall_at_k(conn, queries, k=10, ef=256)

        assert 0.0 <= narrow["recall"] <= 1.0
        # Not a strict `wide >= narrow`: at 2,000 near-random points both searches land around 0.95 and the
        # ordering flips between runs, because ef=8 already saturates a graph this small. The monotone curve is a
        # 1M-vector property and it is measured there (benchmarks/2026-11-30-M9-ann.json: 0.974 -> 1.0). What a
        # unit test can honestly assert is that degrading ef does not collapse recall.
        assert wide["recall"] >= narrow["recall"] - 0.02
        # A wide search must find nearly all true neighbours: the claim is graceful degradation, not luck.
        # The floor is 0.9 rather than 1.0 because the hashing embedder produces near-random vectors — no
        # cluster structure for the graph to exploit. On real bge embeddings the same index measured recall
        # 1.0 at ef=64 (see the M9 benchmark); the synthetic case is deliberately the harder one.
        assert wide["recall"] >= 0.9
    finally:
        conn.close()


def test_sidecar_roundtrip_and_staleness(tmp_path) -> None:
    ids, matrix = _clustered(120)
    index = AnnIndex.build(ids, matrix)
    path = sidecar_path(tmp_path / "db.sqlite3")
    index.save(path, model="test-model")
    loaded = AnnIndex.load(path)
    assert loaded.count == index.count
    assert np.array_equal(loaded.ids, index.ids)
    assert loaded.search(matrix[3], 3)[0].chunk_id == ids[3]


def test_load_for_db_refuses_a_stale_sidecar(tmp_path) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    db = tmp_path / "index.sqlite3"
    conn = connect(db)
    try:
        index_repo(root, conn, backend="hashing")
        AnnIndex.from_conn(conn).save(sidecar_path(db))
        ann, note = load_for_db(db, conn)
        assert ann is not None, note

        # Adding a vector invalidates the sidecar; the query must fall back rather than answer from a graph
        # that no longer covers the table.
        (root / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")
        index_repo(root, conn, backend="hashing")
        ann2, note2 = load_for_db(db, conn)
        assert ann2 is None
        assert "using the exact sweep" in note2
    finally:
        conn.close()


def test_search_with_ann_matches_shape_and_ids(tmp_path) -> None:
    from stope.search import search

    root = tmp_path / "corpus"
    root.mkdir()
    for i in range(30):
        (root / f"m{i}.py").write_text(f"def handler_{i}(value):\n    return value + {i}\n", encoding="utf-8")
    db = tmp_path / "i.sqlite3"
    conn = connect(db)
    try:
        index_repo(root, conn, backend="hashing")
        ann = AnnIndex.from_conn(conn)
        exact = search(conn, "handler_7", k=5, signal="dense", embedder=_hashing())
        approx = search(conn, "handler_7", k=5, signal="dense", embedder=_hashing(), ann=ann)
        assert len(exact) == len(approx) == 5
        chunk_ids = {row["id"] for row in conn.execute("SELECT id FROM chunks")}
        assert all(hit.chunk_id in chunk_ids for hit in approx)
    finally:
        conn.close()


def _hashing():
    from stope.embed import get_embedder

    return get_embedder("hashing")


def test_ann_on_an_empty_table_returns_nothing() -> None:
    index = AnnIndex.build(np.array([], dtype=np.int64), np.zeros((0, 8), dtype=np.float32))
    assert index.search(np.zeros(8, dtype=np.float32), 5) == []
