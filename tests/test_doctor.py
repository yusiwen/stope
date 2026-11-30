"""`stope doctor` — the local half of the acceptance table.

A benchmark says what the engine did on the machine it was recorded on. Doctor says what this machine and
this index can do now, which is the question a user actually has. These tests pin the report's shape, the
verdict logic, and the property that makes the tool safe to run on a live index: measuring must not write.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from stope.doctor import BARS, environment, measure_embedding, run
from stope.index import connect, dense_coverage, index_repo


@pytest.fixture()
def indexed(tmp_path: Path):
    root = tmp_path / "corpus"
    (root / "pkg").mkdir(parents=True)
    for index in range(14):
        (root / "pkg" / f"mod{index}.py").write_text(
            f'def doctor_probe_{index}(value):\n    """Probe {index}."""\n    return value + {index}\n',
            encoding="utf-8",
        )
    conn = connect(tmp_path / "doctor.sqlite3")
    index_repo(root, conn, backend="hashing")
    yield conn, root
    conn.close()


@pytest.fixture()
def deferred(tmp_path: Path):
    root = tmp_path / "lazy"
    (root / "pkg").mkdir(parents=True)
    for index in range(10):
        (root / "pkg" / f"mod{index}.py").write_text(
            f"def pending_{index}():\n    return {index}\n", encoding="utf-8"
        )
    conn = connect(tmp_path / "doctor-lazy.sqlite3")
    index_repo(root, conn, backend="hashing", defer_embedding=True)
    yield conn
    conn.close()


def test_bars_match_the_charter() -> None:
    """The report must judge against §4's numbers, not numbers invented next to the printing code."""
    assert BARS["query_latency_1m_ms"] == 300.0
    assert BARS["embed_10k_minutes"] == 60.0


def test_report_shape_and_verdict(indexed) -> None:
    conn, root = indexed
    report = run(conn, root=str(root), backend="hashing")

    assert report["verdict"] in {"ok", "attention"}
    ids = [row["id"] for row in report["rows"]]
    assert ids[:2] == ["integrity", "dense_coverage"]
    assert "query_latency_1m" in ids
    assert "embedding_rate" in ids

    index_block = report["index"]
    assert index_block["files"] == 14
    assert index_block["chunks"] > 0
    assert index_block["bytes_per_chunk"] > 0

    latency = report["latency"]
    assert latency["measured"] is True
    assert latency["samples"] == latency["queries"] * latency["reps"]
    assert latency["p50_ms"] <= latency["p95_ms"]

    embedding = report["embedding"]
    assert embedding["measured"] is True
    assert embedding["chars_per_s"] > 0
    assert embedding["complete"] is True


def test_measuring_does_not_write_to_the_index(indexed) -> None:
    """Doctor embeds a sample to measure throughput; it must not store those vectors or touch coverage."""
    conn, root = indexed
    before = dense_coverage(conn)
    run(conn, root=str(root), backend="hashing")
    after = dense_coverage(conn)
    assert before == after


def test_incomplete_index_is_reported_as_attention_not_corruption(deferred) -> None:
    report = run(deferred, backend="hashing")
    coverage_row = next(row for row in report["rows"] if row["id"] == "dense_coverage")
    integrity_row = next(row for row in report["rows"] if row["id"] == "integrity")

    assert coverage_row["ok"] is False
    assert "stope embed" in coverage_row["hint"]
    assert integrity_row["ok"] is True
    assert report["verdict"] == "attention"
    # The ETA is the useful part: how long until the dense signal is complete, measured at this rate.
    # With the hashing backend it is legitimately ~0 (the stub embedder is a hash, not a model), so the
    # property under test here is that it is reported at all, not that it is large.
    assert "eta_s" in report["embedding"]
    assert report["embedding"]["eta_s"] >= 0


def test_probes_can_be_skipped(indexed) -> None:
    conn, root = indexed
    report = run(conn, root=str(root), backend="hashing", probe_embedding=False, probe_latency=False)
    assert report["embedding"]["measured"] is False
    assert report["latency"]["measured"] is False
    # Row list shrinks with the probes, but integrity and coverage are always reported.
    ids = [row["id"] for row in report["rows"]]
    assert "integrity" in ids and "dense_coverage" in ids
    assert "query_latency_1m" not in ids


def test_environment_reports_a_usable_stack() -> None:
    env = environment("hashing")
    assert env["fts5"] is True
    assert env["sqlite"].count(".") >= 1
    assert env["python"].count(".") >= 1
    assert env["model_cache_mb"] >= 0


def test_empty_index_reports_instead_of_crashing(tmp_path: Path) -> None:
    conn = connect(tmp_path / "empty.sqlite3")
    try:
        from stope.index import init_schema

        init_schema(conn)
        report = run(conn, backend="hashing", probe_latency=False)
        assert report["index"]["chunks"] == 0
        assert report["embedding"]["measured"] is False
        assert any(row["id"] == "dense_coverage" for row in report["rows"])
    finally:
        conn.close()
