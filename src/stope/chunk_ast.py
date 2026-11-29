"""AST-aware chunking (M2).

The rule that makes this module worth having is in ADR-0009: **matching is done by tree-sitter's Query
API in C; Python never walks the tree.** The only node inspection here is `child_by_field_name` on
captured nodes (O(1) per capture) and a bounded ancestor chain to build a qualified symbol name.

Chunk model:

* a **function** is a chunk (`kind=function`), including any nested definitions, because splitting a
  function around a nested `def` would break the unit the reader came for;
* a **class** contributes its *header* (decorators, `class` line, docstring, class-level statements up
  to the first method) as one chunk, and each method separately — chunking the whole class would also
  chunk every method inside it, duplicating text and spending the top-k budget twice;
* everything else (imports, constants, module docstring) becomes a `module` chunk, so no line of the
  file is unreachable;
* any chunk larger than ``max_chars`` is split on line boundaries **and keeps its symbol**, because a
  long function attributed to "no symbol" is worse than three chunks attributed to the right one.

A file whose parse produces errors is still chunked from whatever parsed: `status="degraded"`. A file
whose language has no grammar is `status="fallback"` and goes through the paragraph chunker. Neither is
silent — both are counted in the coverage report, and coverage is the M2 gate.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import tree_sitter as ts
from tree_sitter_language_pack import get_language, get_parser

from .models import Symbol

#: Languages wired to a grammar at M2. TypeScript arrives at M7; until then its files fall back.
GRAMMARS: dict[str, str] = {"python": "python"}

DEF_QUERY = """
(function_definition) @def
(class_definition) @def
"""

_FUNCTION_NODES = {"function_definition", "class_definition"}
_MAX_ANCESTOR_DEPTH = 8


@dataclass(frozen=True, slots=True)
class ChunkPiece:
    start_line: int
    end_line: int
    text: str
    sha256: str
    symbol: str | None
    symbol_kind: str  # function | class | module


@dataclass(frozen=True, slots=True)
class ASTResult:
    pieces: list[ChunkPiece]
    symbols: list[Symbol]
    status: str  # parsed | degraded | fallback
    reason: str = ""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Querier:
    """Caches compiled queries per language — compiling a query per file would dominate the run."""

    def __init__(self) -> None:
        self._cache: dict[str, ts.Query] = {}

    def query(self, language: str) -> ts.Query:
        if language not in self._cache:
            self._cache[language] = ts.Query(get_language(GRAMMARS[language]), DEF_QUERY)
        return self._cache[language]


_QUERIER = _Querier()
_PARSERS: dict[str, ts.Parser] = {}


def _parser(language: str) -> ts.Parser:
    if language not in _PARSERS:
        _PARSERS[language] = get_parser(GRAMMARS[language])
    return _PARSERS[language]


def qualified_name(node: ts.Node) -> str:
    """`K.m` for a method, `f` for a top-level function. Bounded ancestor chain, no walk."""
    parts = [node.child_by_field_name("name").text.decode("utf-8", "replace")]
    depth = 0
    parent = node.parent
    while parent is not None and depth < _MAX_ANCESTOR_DEPTH:
        if parent.type in _FUNCTION_NODES:
            name_node = parent.child_by_field_name("name")
            if name_node is not None:
                parts.append(name_node.text.decode("utf-8", "replace"))
        parent = parent.parent
        depth += 1
    return ".".join(reversed(parts))


def _span(node: ts.Node) -> tuple[int, int]:
    """1-based inclusive line span; a decorated definition starts at its decorator."""
    start_node = node
    if node.parent is not None and node.parent.type == "decorated_definition":
        start_node = node.parent
    return start_node.start_point[0] + 1, node.end_point[0] + 1


def _lines(text: str) -> list[str]:
    return text.splitlines()


def _pieces_for(
    lines: list[str], start: int, end: int, max_chars: int, symbol: str | None, kind: str
) -> list[ChunkPiece]:
    """Slice lines [start..end] (1-based inclusive) into pieces of at most ``max_chars``."""
    body_lines = lines[start - 1 : end]
    if not body_lines:
        return []

    out: list[ChunkPiece] = []
    cur: list[str] = []
    cur_len = 0
    cur_start = start

    for offset, line in enumerate(body_lines):
        line_len = len(line) + 1
        if cur and cur_len + line_len > max_chars:
            text = "\n".join(cur)
            out.append(ChunkPiece(cur_start, start + offset - 1, text, _sha(text), symbol, kind))
            cur, cur_len, cur_start = [], 0, start + offset
        cur.append(line)
        cur_len += line_len

    if cur:
        text = "\n".join(cur)
        out.append(ChunkPiece(cur_start, start + len(body_lines) - 1, text, _sha(text), symbol, kind))

    return out


def chunk_source(source: str, language: str, *, max_chars: int = 1200) -> ASTResult:
    """Chunk ``source`` by syntax. Falls back to paragraph windows when no grammar exists."""
    if language not in GRAMMARS:
        from .chunk import chunk_text

        pieces = [
            ChunkPiece(start, end, body, digest, None, "module")
            for start, end, body, digest in chunk_text(source, max_chars=max_chars)
        ]
        return ASTResult(pieces, [], "fallback", f"no grammar for {language}")

    tree = _parser(language).parse(source.encode("utf-8"))
    root = tree.root_node
    lines = _lines(source)

    # the query is cached; the cursor is cheap and stateful, so it is created per parse
    cursor = ts.QueryCursor(_QUERIER.query(language))
    captures = cursor.captures(root).get("def", [])
    nodes: list[ts.Node] = [n for n in captures if n.type in _FUNCTION_NODES]

    # Drop definitions nested inside a function: the enclosing function already contains them.
    kept: list[ts.Node] = []
    for node in nodes:
        parent = node.parent
        nested_in_function = False
        depth = 0
        while parent is not None and depth < _MAX_ANCESTOR_DEPTH:
            if parent.type == "function_definition":
                nested_in_function = True
                break
            parent = parent.parent
            depth += 1
        if not nested_in_function:
            kept.append(node)

    kept.sort(key=lambda n: (n.start_point[0], -n.end_point[0]))

    pieces: list[ChunkPiece] = []
    symbols: list[Symbol] = []
    covered_until = 0  # last 1-based line already emitted

    def emit_gap(upto: int) -> None:
        nonlocal covered_until
        if upto > covered_until:
            for piece in _pieces_for(lines, covered_until + 1, upto, max_chars, None, "module"):
                if piece.text.strip():  # blank runs between definitions are not evidence
                    pieces.append(piece)
            covered_until = upto

    for node in kept:
        start, end = _span(node)
        symbol = qualified_name(node)
        kind = "class" if node.type == "class_definition" else "function"
        emit_gap(start - 1)

        if kind == "function":
            for piece in _pieces_for(lines, start, end, max_chars, symbol, kind):
                pieces.append(piece)
            symbols.append(Symbol(name=symbol, kind=kind, start_line=start, end_line=end))
            covered_until = max(covered_until, end)
        else:
            # A class contributes: its header, each method (emitted by its own iteration), and any
            # class-level statements/comments *between* methods — which are real content and are
            # otherwise lost, because they belong to no definition.
            body_node = node.child_by_field_name("body")
            child_spans: list[tuple[int, int]] = []
            if body_node is not None:
                for child in body_node.children:
                    if child.type in _FUNCTION_NODES:
                        child_spans.append((child.start_point[0] + 1, child.end_point[0] + 1))
                    elif child.type == "decorated_definition":
                        # a decorator belongs to the method it decorates
                        child_spans.append((child.start_point[0] + 1, child.end_point[0] + 1))
            child_spans.sort()

            symbols.append(Symbol(name=symbol, kind=kind, start_line=start, end_line=end))
            cursor = start
            for child_start, child_end in child_spans:
                if child_start > cursor:
                    for piece in _pieces_for(lines, cursor, child_start - 1, max_chars, symbol, kind):
                        if piece.text.strip():
                            pieces.append(piece)
                cursor = max(cursor, child_end + 1)
            if cursor <= end:
                for piece in _pieces_for(lines, cursor, end, max_chars, symbol, kind):
                    if piece.text.strip():
                        pieces.append(piece)
            covered_until = max(covered_until, end)

    emit_gap(len(lines))

    status = "parsed" if not root.has_error else "degraded"
    reason = "" if status == "parsed" else "tree-sitter reported parse errors; chunked from what parsed"
    if not kept:
        # no definitions at all: the paragraph chunker produces better units than one huge module chunk
        from .chunk import chunk_text

        pieces = [
            ChunkPiece(start, end, body, digest, None, "module")
            for start, end, body, digest in chunk_text(source, max_chars=max_chars)
        ]
        return ASTResult(pieces, [], status, reason or "no definitions found")

    return ASTResult(pieces, symbols, status, reason)
