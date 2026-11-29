"""AST chunking (M2): boundaries land on syntax nodes, symbols are attributed, nothing is lost."""

from __future__ import annotations

from stope.chunk_ast import chunk_source

SRC = '''"""Module docstring."""

import os

LIMIT = 10


@decorate
def outer(a, b):
    """Outer."""

    def inner():
        return 1

    return inner


class K:
    """A class."""

    ATTR = 1

    def m(self):
        return self.ATTR

    def n(self):
        return 2


def tail():
    return os.getcwd()
'''


def test_symbols_are_qualified_and_typed() -> None:
    result = chunk_source(SRC, "python")
    names = {(s.name, s.kind) for s in result.symbols}
    assert ("outer", "function") in names
    assert ("K", "class") in names
    assert ("K.m", "function") in names
    assert ("K.n", "function") in names
    assert ("tail", "function") in names


def test_decorated_function_starts_at_its_decorator() -> None:
    result = chunk_source(SRC, "python")
    outer = next(s for s in result.symbols if s.name == "outer")
    piece = next(p for p in result.pieces if p.symbol == "outer")
    assert piece.start_line == outer.start_line
    assert piece.text.lstrip().startswith("@decorate")


def test_class_header_excludes_methods_and_text_is_not_duplicated() -> None:
    result = chunk_source(SRC, "python")
    header = next(p for p in result.pieces if p.symbol_kind == "class" and p.symbol == "K")
    assert "A class" in header.text
    assert "def m" not in header.text  # methods are their own chunks
    method_chunks = [p for p in result.pieces if p.symbol in {"K.m", "K.n"}]
    assert len(method_chunks) == 2
    # every line of the method appears exactly once across all pieces
    joined = "\n".join(p.text for p in result.pieces)
    assert joined.count("def m(self):") == 1


def test_module_scope_lines_are_reachable() -> None:
    result = chunk_source(SRC, "python")
    module_text = "\n".join(p.text for p in result.pieces if p.symbol_kind == "module")
    assert "import os" in module_text
    assert "LIMIT = 10" in module_text
    assert result.status == "parsed"


def test_nested_function_is_not_emitted_twice() -> None:
    result = chunk_source(SRC, "python")
    assert not any(p.symbol and p.symbol.endswith("inner") for p in result.pieces)
    outer = next(p for p in result.pieces if p.symbol == "outer")
    assert "def inner" in outer.text  # the enclosing unit keeps it


def test_long_function_keeps_its_symbol_when_split() -> None:
    body = "\n".join(f"    x{i} = {i}" for i in range(200))
    src = f"def big():\n{body}\n"
    result = chunk_source(src, "python", max_chars=200)
    pieces = [p for p in result.pieces if p.symbol == "big"]
    assert len(pieces) > 1
    assert all(p.symbol == "big" and p.symbol_kind == "function" for p in pieces)
    # spans are contiguous and cover the function
    assert pieces[0].start_line == 1
    assert pieces[-1].end_line == 201


def test_parse_error_degrades_but_still_chunks() -> None:
    src = "def ok():\n    return 1\n\ndef broken(:\n    pass\n"
    result = chunk_source(src, "python")
    assert result.status == "degraded"
    assert result.reason


def test_unknown_language_falls_back_to_paragraphs() -> None:
    result = chunk_source("# Title\n\nSome prose.\n", "markdown")
    assert result.status == "fallback"
    assert result.symbols == []
    assert result.pieces and result.pieces[0].symbol is None


def test_span_arithmetic_matches_source_lines() -> None:
    lines = SRC.splitlines()
    result = chunk_source(SRC, "python")
    for piece in result.pieces:
        expected = "\n".join(lines[piece.start_line - 1 : piece.end_line])
        assert piece.text == expected, f"{piece.symbol} {piece.start_line}-{piece.end_line}"
