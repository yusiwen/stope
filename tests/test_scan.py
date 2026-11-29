"""Scanner: what gets indexed, what is skipped, and that the walk is deterministic."""

from __future__ import annotations

from pathlib import Path

from stope.scan import scan_repo


def test_scans_code_and_prose(corpus: Path) -> None:
    refs, skipped = scan_repo(corpus)
    paths = {r.path for r in refs}
    assert "pkg/session.py" in paths
    assert "docs/guide.md" in paths
    # excluded tree
    assert not any(p.startswith("node_modules/") for p in paths)
    # secrets and binaries are counted, not indexed
    assert "secret" in skipped and skipped["secret"] == 2
    assert skipped.get("binary") == 1


def test_deterministic_order(corpus: Path) -> None:
    first, _ = scan_repo(corpus)
    second, _ = scan_repo(corpus)
    assert [r.path for r in first] == [r.path for r in second]


def test_language_detection(corpus: Path) -> None:
    refs, _ = scan_repo(corpus)
    by_path = {r.path: r for r in refs}
    assert by_path["pkg/session.py"].language == "python"
    assert by_path["docs/guide.md"].language == "markdown"


def test_size_cap(corpus: Path) -> None:
    refs, skipped = scan_repo(corpus, max_bytes=10)
    assert refs == [] or all(r.size <= 10 for r in refs)
    assert skipped.get("too_large", 0) > 0
