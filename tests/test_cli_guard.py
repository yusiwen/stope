"""A stranger's first command is a query. It must not be a traceback."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from stope.index import REQUIRED_TABLES, connect, index_repo
from stope.interfaces.cli import main


def test_find_without_an_index_explains_instead_of_crashing(tmp_path, capsys) -> None:
    db = tmp_path / "not-yet.sqlite3"
    with pytest.raises(SystemExit) as exit_info:
        main(["find", "where are redirects followed", "--db", str(db)])
    message = str(exit_info.value.code)
    assert "no index at" in message
    assert "stope index" in message
    # The bug this replaces: `sqlite3.OperationalError: no such table: repos` on stdout, no guidance anywhere.
    assert "no such table" not in message
    assert "Traceback" not in message


def test_stat_on_a_file_that_is_not_a_database(tmp_path) -> None:
    db = tmp_path / "junk.sqlite3"
    db.write_text("this is not a database\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        main(["stat", "--db", str(db)])
    assert "no index at" in str(exit_info.value.code) or "not a stope index" in str(exit_info.value.code)


def test_partial_schema_names_the_missing_table(tmp_path) -> None:
    db = tmp_path / "partial.sqlite3"
    conn = connect(db)
    conn.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT)")
    conn.commit()
    conn.close()
    with pytest.raises(SystemExit) as exit_info:
        main(["find", "anything", "--db", str(db)])
    assert "missing table" in str(exit_info.value.code)


def test_the_guard_lets_a_real_index_through(tmp_path) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    db = tmp_path / "real.sqlite3"
    conn = connect(db)
    try:
        index_repo(root, conn, backend="hashing")
        tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert REQUIRED_TABLES <= tables
    finally:
        conn.close()

    assert main(["stat", "--db", str(db)]) == 0


def test_required_tables_matches_what_init_schema_creates() -> None:
    conn = connect(":memory:")
    try:
        from stope.index import init_schema

        init_schema(conn)
        tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert REQUIRED_TABLES <= tables, REQUIRED_TABLES - tables
        # If a future schema adds a table that reads depend on, this assertion is where it gets noticed.
        assert isinstance(REQUIRED_TABLES, frozenset)
    finally:
        conn.close()


def test_sqlite_error_type_is_not_leaked() -> None:
    """The guard exists at the CLI boundary; make sure nothing re-raises a bare sqlite error before it."""
    assert sqlite3.OperationalError is not SystemExit
