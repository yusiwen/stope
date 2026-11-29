"""Retrieval: query construction and a first honest hit."""

from __future__ import annotations

from pathlib import Path

from stope.index import connect, index_repo
from stope.search import build_match_query, search, terms_of


def test_terms_split_identifiers_and_keep_cjk_runs() -> None:
    assert terms_of("send request") == ["send", "request"]
    # an identifier stays one term; FTS5 tokenises the quoted phrase internally, so
    # "get_session" becomes an adjacent-token match — precise, which is what identifiers need
    assert terms_of("get_session") == ["get_session"]
    assert terms_of("连接池") == ["连接池"]


def test_match_query_is_quoted_or() -> None:
    assert build_match_query("send request") == '"send" OR "request"'
    assert build_match_query("") == ""


def test_search_finds_function_docstring(corpus: Path, tmp_path: Path) -> None:
    conn = connect(tmp_path / "i.db")
    index_repo(corpus, conn)
    hits = search(conn, "send the request and return the response", k=5)
    assert hits, "expected at least one hit"
    assert any("pkg/session.py" in h.path for h in hits)
    conn.close()


def test_search_is_empty_for_unknown_terms(corpus: Path, tmp_path: Path) -> None:
    conn = connect(tmp_path / "i.db")
    index_repo(corpus, conn)
    assert search(conn, "zzzznotpresent", k=5) == []
    conn.close()


def test_explain_reports_matched_terms(corpus: Path, tmp_path: Path) -> None:
    conn = connect(tmp_path / "i.db")
    index_repo(corpus, conn)
    hits = search(conn, "session connection pool", k=3, explain=True)
    assert hits
    assert "matched_terms" in hits[0].explain
    assert hits[0].explain["rank"] == 1
    conn.close()
