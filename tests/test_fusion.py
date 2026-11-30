"""Dense retrieval, vectors and fusion (M3).

The fusion tests are arithmetic first: reciprocal rank fusion has a closed form, so it is checked by
hand rather than by "it looks reasonable".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stope import vectors
from stope.index import connect, index_repo
from stope.models import Hit
from stope.search import RRF_K, fuse, search, search_bm25, search_dense


def _hit(chunk_id: int, path: str = "f.py", score: float = 1.0) -> Hit:
    return Hit(path=path, start_line=1, end_line=2, score=score, chunk_id=chunk_id)


# ── fusion arithmetic ────────────────────────────────────────────────────────────


def test_rrf_weights_and_order() -> None:
    bm25 = [_hit(1), _hit(2), _hit(3)]
    dense = [_hit(2), _hit(4), _hit(1)]
    fused = fuse(bm25, dense, alpha=0.5, k=4)

    # chunk 1: bm25 rank 1 + dense rank 3; chunk 2: bm25 rank 2 + dense rank 1
    expected = {
        1: 0.5 / (RRF_K + 1) + 0.5 / (RRF_K + 3),
        2: 0.5 / (RRF_K + 2) + 0.5 / (RRF_K + 1),
        3: 0.5 / (RRF_K + 3),
        4: 0.5 / (RRF_K + 2),
    }
    by_id = {hit.chunk_id: hit.score for hit in fused}
    for chunk_id, score in expected.items():
        assert by_id[chunk_id] == pytest.approx(score, abs=1e-8)
    assert [hit.chunk_id for hit in fused] == sorted(expected, key=lambda k: -expected[k])


def test_appearing_in_both_lists_beats_leading_one() -> None:
    # chunk 9 is 2nd in both lists; chunk 1 leads bm25 only and is absent from dense
    bm25 = [_hit(1), _hit(9)]
    dense = [_hit(2), _hit(9)]
    fused = fuse(bm25, dense, alpha=0.5, k=3)
    assert fused[0].chunk_id == 9


def test_alpha_endpoints_reproduce_single_signals() -> None:
    bm25 = [_hit(1), _hit(2), _hit(3)]
    dense = [_hit(3), _hit(2), _hit(1)]
    assert [h.chunk_id for h in fuse(bm25, dense, alpha=0.0, k=3)] == [1, 2, 3]
    assert [h.chunk_id for h in fuse(bm25, dense, alpha=1.0, k=3)] == [3, 2, 1]


def test_alpha_out_of_range_rejected() -> None:
    with pytest.raises(ValueError):
        fuse([_hit(1)], [_hit(1)], alpha=1.5)


def test_explain_records_both_ranks() -> None:
    fused = fuse([_hit(1), _hit(2)], [_hit(2), _hit(1)], alpha=0.5, k=2)
    top = fused[0]
    assert set(top.explain) >= {"bm25_rank", "dense_rank", "rrf", "weight_bm25", "weight_dense"}
    assert top.explain["bm25_rank"] in (1, 2) and top.explain["dense_rank"] in (1, 2)


# ── vector storage ─────────────────────────────────────────────────────────────


def test_vector_roundtrip_and_normalisation(tmp_path: Path) -> None:
    from stope.index import init_schema

    conn = connect(tmp_path / "v.db")
    init_schema(conn)
    conn.execute("INSERT INTO repos(id, name, root, indexed_at_ms) VALUES (1, 'test', '/tmp/test', 0)")
    conn.execute(
        "INSERT INTO files(repo_id, path, sha256, size, language, parse_status)"
        " VALUES (1, 'f.py','x',1,'python','parsed')"
    )
    conn.execute(
        "INSERT INTO chunks(file_id, ord, start_line, end_line, text, sha256, symbol, symbol_kind)"
        " VALUES (1, 0, 1, 1, 'body', 'sha', NULL, 'module')"
    )
    vec = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    vectors.store_vectors(conn, [(1, vec / np.linalg.norm(vec))])
    ids, matrix = vectors.load_matrix(conn)
    assert list(ids) == [1]
    assert matrix.shape == (1, 3)
    assert np.isclose(float(np.linalg.norm(matrix[0])), 1.0)
    conn.close()


def test_vectors_removed_with_their_chunk(corpus: Path, tmp_path: Path) -> None:
    conn = connect(tmp_path / "i.db")
    index_repo(corpus, conn)
    before = vectors.vector_count(conn)
    assert before > 0

    (corpus / "pkg" / "exceptions.py").unlink()
    index_repo(corpus, conn)
    after = vectors.vector_count(conn)
    assert after < before
    assert index_verify(conn)["ok"] is True
    conn.close()


def index_verify(conn):
    from stope.index import verify

    return verify(conn)


# ── dense and fused search end to end ───────────────────────────────────────────


def test_dense_search_returns_hits(corpus: Path, tmp_path: Path) -> None:
    conn = connect(tmp_path / "i.db")
    index_repo(corpus, conn)
    hits = search_dense(conn, "send the prepared request", k=5)
    assert hits
    assert all(hit.source == "dense" for hit in hits)
    assert hits[0].score >= hits[-1].score
    conn.close()


def test_fused_search_merges_both(corpus: Path, tmp_path: Path) -> None:
    conn = connect(tmp_path / "i.db")
    index_repo(corpus, conn)
    bm25 = search_bm25(conn, "send request", k=10)
    dense = search_dense(conn, "send request", k=10)
    fused = search(conn, "send request", k=10, signal="fused", alpha=0.5)
    assert fused and bm25 and dense
    assert all(hit.source == "fused" for hit in fused)
    ids_bm25 = {h.chunk_id for h in bm25}
    ids_dense = {h.chunk_id for h in dense}
    assert {h.chunk_id for h in fused} <= (ids_bm25 | ids_dense)
    conn.close()


def test_unknown_signal_rejected(corpus: Path, tmp_path: Path) -> None:
    conn = connect(tmp_path / "i.db")
    index_repo(corpus, conn)
    with pytest.raises(ValueError):
        search(conn, "x", signal="telepathy")
    conn.close()
