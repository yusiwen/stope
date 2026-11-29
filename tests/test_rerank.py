"""Second-stage reranking: it may reorder the candidates, it may not invent or lose them.

The tests here are about the *contract*, not the model: a reranker reorders a pool the first stage
produced, keeps every candidate in play, stays deterministic, and explains itself. Whether a particular
weight vector is good is a benchmark question (M5), not a unit-test question.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from stope.index import connect, index_repo
from stope.models import Hit
from stope.rerank import (
    Candidate,
    CrossEncoderReranker,
    NullReranker,
    StructuralReranker,
    apply_stage1_floor,
    choose_strength,
    get_reranker,
    query_tokens,
)
from stope.search import search


@pytest.fixture()
def db(tmp_path: Path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "session.py").write_text(
        '''def should_strip_auth(old_url, new_url):
    """Decide whether to drop the Authorization header when redirecting."""
    return old_url.hostname != new_url.hostname
''',
        encoding="utf-8",
    )
    (root / "docs" / "auth.md").write_text(
        "# Authorization\n\nWhen a redirect crosses hosts, the Authorization header is dropped.\n",
        encoding="utf-8",
    )
    conn = connect(tmp_path / "i.sqlite3")
    index_repo(root, conn)
    return conn


def _candidate(path: str, symbol: str | None, text: str, language: str = "python", kind: str = "function"):
    hit = Hit(path=path, start_line=1, end_line=2, score=0.5, chunk_id=abs(hash(path)) % 1000, symbol=symbol)
    return Candidate(hit=hit, text=text, language=language, symbol_kind=kind)


def test_query_tokens_split_identifiers() -> None:
    assert query_tokens("should_strip_auth") == ["should", "strip", "auth", "should_strip_auth"]
    assert "authorization" in query_tokens("strip Authorization header")


def test_structural_prefers_the_named_symbol_over_prose() -> None:
    prose = _candidate("docs/auth.md", None, "Authorization header is dropped on redirect", "markdown", "module")
    code = _candidate("pkg/session.py", "should_strip_auth", "def should_strip_auth(...): ...")

    # stage 1 ranked the prose first — exactly the failure fusion has
    reranked = StructuralReranker().rerank("should_strip_auth redirect", [prose, code])
    assert reranked[0].path == "pkg/session.py"
    assert reranked[0].explain["rerank"]["stage"] == "structural"
    assert "symbol" in reranked[0].explain["rerank"]["contributions"]


def test_doc_penalty_only_fires_for_identifier_queries() -> None:
    """A query that names a symbol must not be answered by prose; a prose question may be."""
    prose = _candidate("docs/auth.md", None, "Authorization header is dropped on redirect", "markdown", "module")
    reranker = StructuralReranker()

    assert reranker.features("should_strip_auth", prose, 0)["doc"] == 1.0
    assert reranker.features("when is the authorization header dropped on a redirect", prose, 0)["doc"] == 0.0


def test_reranker_never_invents_or_loses_a_candidate() -> None:
    pool = [
        _candidate("a.py", "alpha", "def alpha(): pass"),
        _candidate("b.py", "beta", "def beta(): pass"),
        _candidate("c.md", None, "prose about beta", "markdown", "module"),
    ]
    out = StructuralReranker().rerank("beta", pool)
    assert len(out) == len(pool)
    assert {h.chunk_id for h in out} == {c.hit.chunk_id for c in pool}


def test_reranked_order_is_deterministic() -> None:
    pool = [_candidate(f"{i}.py", f"sym_{i}", f"def sym_{i}(): pass") for i in range(5)]
    first = [h.chunk_id for h in StructuralReranker().rerank("sym_3", pool)]
    second = [h.chunk_id for h in StructuralReranker().rerank("sym_3", pool)]
    assert first == second


def test_null_reranker_is_the_control() -> None:
    pool = [_candidate("a.py", "alpha", "def alpha(): pass"), _candidate("b.py", "beta", "def beta(): pass")]
    out = NullReranker().rerank("beta", pool)
    assert [h.chunk_id for h in out] == [c.hit.chunk_id for c in pool]
    assert all(h.explain["rerank"]["stage"] == "none" for h in out)


def test_search_with_rerank_returns_k_with_explain(db) -> None:
    hits = search(db, "should_strip_auth redirect", k=2, signal="fused", alpha=0.6, rerank="structural", rerank_pool=10)
    assert 0 < len(hits) <= 2
    assert all("rerank" in hit.explain for hit in hits)
    assert all(hit.source.endswith("+structural") for hit in hits)


def test_rerank_pool_bounds_what_can_be_promoted(db) -> None:
    """A reranker can only reorder what stage 1 handed it — this is the hit@5 ceiling, made explicit."""
    wide = search(db, "authorization redirect", k=5, signal="fused", alpha=0.6, rerank="structural", rerank_pool=20)
    narrow = search(db, "authorization redirect", k=5, signal="fused", alpha=0.6, rerank="structural", rerank_pool=1)
    assert len(narrow) == 1, "with a pool of one there is nothing to reorder"
    assert {h.chunk_id for h in narrow} <= {h.chunk_id for h in wide}


def test_get_reranker_resolves_and_rejects() -> None:
    assert isinstance(get_reranker("none"), NullReranker)
    assert isinstance(get_reranker(None), NullReranker)
    assert isinstance(get_reranker("structural"), StructuralReranker)
    with pytest.raises(ValueError):
        get_reranker("magic")


def test_cross_encoder_loads_only_when_constructed(monkeypatch) -> None:
    """Importing the class must not touch a model: tests and `--rerank none` never pay for it."""
    import stope.rerank as module

    assert module.DEFAULT_CE_MODEL  # the class exists and knows its default, without a download
    monkeypatch.setenv("STOPE_RERANK", "none")
    assert get_reranker().name == "none"


def _hits(*ids: int) -> list[Hit]:
    return [Hit(path=f"{i}.py", start_line=1, end_line=2, score=0.0, chunk_id=i) for i in ids]


def test_floor_pulls_a_buried_stage1_top3_back_into_the_top5() -> None:
    """The reranker demoted the stage-1 leader to rank 6; the floor puts it back inside the top five."""
    stage1 = [1, 2, 3, 4, 5, 6, 7]
    reranked = _hits(4, 5, 6, 7, 8, 1, 2, 3)  # stage-1's top three pushed to the end
    out = apply_stage1_floor(reranked, stage1)
    positions = {hit.chunk_id: index for index, hit in enumerate(out)}
    assert positions[1] < 5 and positions[2] < 5 and positions[3] < 5
    assert len(out) == len(reranked)


def test_floor_is_a_noop_when_nothing_was_buried() -> None:
    stage1 = [1, 2, 3, 4]
    reranked = _hits(2, 1, 3, 4)
    assert [h.chunk_id for h in apply_stage1_floor(reranked, stage1)] == [2, 1, 3, 4]


def test_floor_with_keep_equal_to_within_freezes_the_set() -> None:
    """keep=within=5 makes hit@5 invariant by construction: same five chunks, any order."""
    stage1 = [1, 2, 3, 4, 5, 6]
    reranked = _hits(9, 8, 7, 6, 5, 4, 3, 2, 1)
    out = apply_stage1_floor(reranked, stage1, keep=5, within=5)
    assert {h.chunk_id for h in out[:5]} == set(stage1[:5])


def test_choose_strength_keeps_the_hit5_plateau_then_maximises_mrr() -> None:
    points = [
        (0.0, {"hit_at_5": 0.84, "mrr": 0.53}),
        (0.5, {"hit_at_5": 0.80, "mrr": 0.56}),
        (1.0, {"hit_at_5": 0.84, "mrr": 0.60}),
        (2.0, {"hit_at_5": 0.76, "mrr": 0.65}),
    ]
    assert choose_strength(points) == 1.0, "2.0 has the best MRR but leaves the plateau"


def test_choose_strength_prefers_the_smaller_strength_on_a_tie() -> None:
    points = [(0.5, {"hit_at_5": 0.84, "mrr": 0.60}), (1.0, {"hit_at_5": 0.84, "mrr": 0.60})]
    assert choose_strength(points) == 0.5


def test_floor_does_not_apply_to_the_returned_slice(db) -> None:
    """`within` is a property of the ordering (5), not of how many results the caller asked for.

    Regression: shrinking `within` to `k` let the floor keep stage-1's top three inside a three-slot
    window, so `k=3` returned the tests the reranker had just demoted while `k=10` returned the definition.
    """
    wide = search(db, "should_strip_auth redirect", k=10, signal="fused", alpha=0.6, rerank="structural")
    narrow = search(db, "should_strip_auth redirect", k=3, signal="fused", alpha=0.6, rerank="structural")
    assert [h.chunk_id for h in narrow] == [h.chunk_id for h in wide[:3]]


def test_floor_positions_are_about_a_five_deep_window() -> None:
    """Three protected chunks consume three of the five slots — the rest keep their reranked order.

    The promise is "stage 1's top three are somewhere in the top five", not "nothing moves". With three
    protected chunks outside the window, the reranker keeps its best two and loses the third: that is the
    price of a five-deep guarantee, and it is why `keep` is 3 and not 5.
    """
    stage1 = [10, 11, 12, 13, 14, 15]
    reranked = _hits(20, 21, 22, 15, 14, 13, 12, 11, 10)
    out = apply_stage1_floor(reranked, stage1)
    assert {h.chunk_id for h in out[:5]} >= {10, 11, 12}, "all protected chunks land in the top five"
    assert [h.chunk_id for h in out[:2]] == [20, 21], "the reranker keeps its best two"
    non_protected = [h.chunk_id for h in out if h.chunk_id not in set(stage1[:3])]
    assert non_protected == [20, 21, 22, 15, 14, 13], "non-protected chunks keep their relative order"
