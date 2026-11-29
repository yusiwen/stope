"""Chunking: line-span accuracy is the property the rest of the system depends on."""

from __future__ import annotations

from stope.chunk import chunk_text


def test_spans_map_back_to_file() -> None:
    text = "line one\nline two\n\nline four\n"
    # min_chars high enough that both paragraphs merge into one chunk spanning 1..4
    chunks = chunk_text(text, max_chars=1000, min_chars=500)
    assert len(chunks) == 1
    start, end, body, digest = chunks[0]
    assert (start, end) == (1, 4)
    assert body.splitlines()[0] == "line one"
    assert digest and len(digest) == 64


def test_min_chars_controls_merging() -> None:
    text = "line one\nline two\n\nline four\n"
    assert len(chunk_text(text, max_chars=1000, min_chars=1)) == 2


def test_paragraph_boundary_preferred() -> None:
    text = "a" * 50 + "\n\n" + "b" * 50
    chunks = chunk_text(text, max_chars=60, min_chars=10)
    assert len(chunks) == 2
    assert chunks[0][2].strip() == "a" * 50
    assert chunks[1][2].strip() == "b" * 50
    assert chunks[1][0] == 3  # the second paragraph starts on line 3


def test_oversized_paragraph_is_split_on_lines() -> None:
    text = "\n".join(f"line {i} " + "x" * 40 for i in range(1, 21))
    chunks = chunk_text(text, max_chars=120, min_chars=1)
    assert len(chunks) > 1
    for start, end, body, _ in chunks:
        assert len(body) <= 160
        assert end >= start


def test_empty_input() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []
