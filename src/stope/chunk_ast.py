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

Languages are described by a `LanguageProfile` — a query plus four node sets — so adding one is data,
not a branch in the loop. Python (M2) and Go (M7) are wired; anything else is `status="fallback"` and
goes through the paragraph chunker.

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

@dataclass(frozen=True, slots=True)
class LanguageProfile:
    """Everything the chunker needs to know about a language, in one place.

    The chunk *model* is shared — a function is a chunk, a class contributes a header and its members
    separately, everything else is a module chunk — but the node names are not. Adding a language should
    mean adding a profile (a query plus four node sets), not editing the algorithm; M7's claim is that
    this is true, and the way to test a claim like that is to add the second language without touching
    the loop.

    ``decorator_wrapper`` and ``name_field`` exist because they differ: Python wraps decorated
    definitions and calls the field ``name``; Go has receivers and no decorators.
    """

    ts_name: str
    def_query: str
    function_nodes: frozenset[str]
    class_nodes: frozenset[str]
    member_nodes: frozenset[str]
    #: Node types that *contain* definitions belonging to them: a definition nested inside one of these
    #: is already part of that chunk, so emitting it again would overlap.
    nested_containers: frozenset[str]
    receiver_field: str | None = None
    decorator_wrapper: str | None = None
    #: Doc comments sit *outside* the definition node in some grammars (Go: a `//` block above `func`),
    #: and *inside* it in others (Python: a docstring in the body). When true, immediately preceding
    #: `//` lines are pulled into the chunk so the documentation is retrievable with the code it describes.
    leading_comments: bool = False


PYTHON = LanguageProfile(
    ts_name="python",
    def_query="""
(function_definition) @def
(class_definition) @def
""",
    function_nodes=frozenset({"function_definition"}),
    class_nodes=frozenset({"class_definition"}),
    member_nodes=frozenset({"function_definition", "decorated_definition"}),
    nested_containers=frozenset({"function_definition"}),
    decorator_wrapper="decorated_definition",
)

GO = LanguageProfile(
    ts_name="go",
    def_query="""
(function_declaration) @def
(method_declaration) @def
(type_declaration) @def
""",
    function_nodes=frozenset({"function_declaration", "method_declaration"}),
    class_nodes=frozenset({"type_declaration"}),
    # Go has no lexical nesting: a struct's methods are top-level declarations with a receiver, so a
    # type contributes one chunk and its methods are chunks of their own.
    member_nodes=frozenset(),
    # `func_literal` matters: an anonymous function inside a test table contains its own type declarations,
    # and those were being emitted twice until the boundary check caught one in gin's context_test.go.
    nested_containers=frozenset({"function_declaration", "method_declaration", "func_literal"}),
    receiver_field="receiver",
    leading_comments=True,
)

PROFILES: dict[str, LanguageProfile] = {"python": PYTHON, "go": GO}

#: Kept for callers that ask "does this language parse?".
GRAMMARS: dict[str, str] = {name: profile.ts_name for name, profile in PROFILES.items()}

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
            profile = PROFILES[language]
            self._cache[language] = ts.Query(get_language(profile.ts_name), profile.def_query)
        return self._cache[language]


_QUERIER = _Querier()
_PARSERS: dict[str, ts.Parser] = {}


def _parser(language: str) -> ts.Parser:
    if language not in _PARSERS:
        _PARSERS[language] = get_parser(PROFILES[language].ts_name)
    return _PARSERS[language]


def _receiver_type(node: ts.Node) -> str | None:
    """Go: `func (e *Engine) Serve()` -> "Engine". Receiver types can be pointers or generic."""
    receiver = node.child_by_field_name("receiver")
    if receiver is None or not receiver.children:
        return None
    for child in receiver.children:
        if child.type != "parameter_declaration":
            continue
        type_node = child.child_by_field_name("type")
        if type_node is None:
            continue
        text = type_node.text.decode("utf-8", "replace").strip()
        text = text.lstrip("*").strip()
        if "[" in text:  # generic receiver: Engine[T]
            text = text.split("[", 1)[0]
        return text or None
    return None


def _definition_name(node: ts.Node) -> str | None:
    """The name of a definition node, one level deep when the syntax puts it in a child.

    Python's `function_definition` carries a `name` field directly. Go's `type_declaration` does not — the
    name is on its `type_spec` child. Both are one `child_by_field_name` call away; neither needs a walk.
    """
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return name_node.text.decode("utf-8", "replace")
    for child in node.children:
        child_name = child.child_by_field_name("name")
        if child_name is not None:
            return child_name.text.decode("utf-8", "replace")
    return None


def qualified_name(node: ts.Node, profile: LanguageProfile) -> str:
    """`K.m` for a method, `f` for a top-level function. Bounded ancestor chain, no walk."""
    name = _definition_name(node) or "<anonymous>"
    parts = [name]

    if profile.receiver_field:
        receiver = _receiver_type(node)
        if receiver:
            parts.append(receiver)

    depth = 0
    parent = node.parent
    nesting = profile.function_nodes | profile.class_nodes
    while parent is not None and depth < _MAX_ANCESTOR_DEPTH:
        if parent.type in nesting:
            ancestor = _definition_name(parent)
            if ancestor is not None:
                parts.append(ancestor)
        parent = parent.parent
        depth += 1
    return ".".join(reversed(parts))


def _span(node: ts.Node, profile: LanguageProfile) -> tuple[int, int]:
    """1-based inclusive line span; a decorated definition starts at its decorator."""
    start_node = node
    if profile.decorator_wrapper and node.parent is not None and node.parent.type == profile.decorator_wrapper:
        start_node = node.parent
    return start_node.start_point[0] + 1, node.end_point[0] + 1


def _lines(text: str) -> list[str]:
    return text.splitlines()


def _with_leading_comments(lines: list[str], start: int) -> int:
    """Pull immediately preceding `//` lines into the definition's span (1-based line numbers).

    Go's documentation is a comment block *above* the declaration, so without this the docstring and the
    function become two chunks — one retrievable, one useless — and a query written in the words of the
    documentation misses the code it documents.
    """
    while start > 1:
        previous = lines[start - 2].strip()
        if not previous.startswith("//"):
            break
        start -= 1
    return start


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

    profile = PROFILES[language]
    tree = _parser(language).parse(source.encode("utf-8"))
    root = tree.root_node
    lines = _lines(source)

    # the query is cached; the cursor is cheap and stateful, so it is created per parse
    cursor = ts.QueryCursor(_QUERIER.query(language))
    captures = cursor.captures(root).get("def", [])
    definitions = profile.function_nodes | profile.class_nodes
    nodes: list[ts.Node] = [n for n in captures if n.type in definitions]

    # Drop definitions nested inside a function: the enclosing function already contains them.
    kept: list[ts.Node] = []
    for node in nodes:
        parent = node.parent
        nested_in_function = False
        depth = 0
        while parent is not None and depth < _MAX_ANCESTOR_DEPTH:
            if parent.type in profile.nested_containers:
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
        start, end = _span(node, profile)
        if profile.leading_comments:
            start = _with_leading_comments(lines, start)
        symbol = qualified_name(node, profile)
        kind = "class" if node.type in profile.class_nodes else "function"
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
            if body_node is not None and profile.member_nodes:
                for child in body_node.children:
                    if child.type in profile.member_nodes:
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
