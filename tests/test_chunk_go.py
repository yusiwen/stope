"""Go chunking through the same profile-driven path as Python.

The M7 claim is that adding a language is *data* — a query and four node sets — and not a branch in the
algorithm. These tests are the evidence: they exercise the shared loop through Go's node names, not a Go
special case.

Go's shape is genuinely different from Python's: there is no lexical nesting of methods inside types, so a
struct contributes one chunk and its methods are top-level declarations whose symbol is `Type.Method`.
"""

from __future__ import annotations

from stope.chunk_ast import PROFILES, chunk_source

GO_SOURCE = '''package engine

import (
\t"net/http"
\t"strings"
)

const Version = "1.0"

// Engine is the HTTP engine.
type Engine struct {
\tRouter *Router
\tdebug  bool
}

// Router holds routes.
type Router struct {
\troutes map[string]int
}

// New returns an engine.
func New(debug bool) *Engine {
\treturn &Engine{debug: debug}
}

// Serve handles a request.
func (e *Engine) Serve(w http.ResponseWriter, r *http.Request) {
\tswitch r.Method {
\tcase "GET":
\t\te.handle(w)
\tdefault:
\t\tw.WriteHeader(405)
\t}
}

// handle is unexported.
func (e *Engine) handle(w http.ResponseWriter) {
\t_, _ = w.Write([]byte(strings.ToUpper("ok")))
}

// String implements fmt.Stringer for the value receiver.
func (rt Router) String() string {
\treturn "router"
}

func generic[T any](value T) T {
\treturn value
}
'''


def _symbols(source: str = GO_SOURCE):
    return [piece.symbol for piece in chunk_source(source, "go").pieces]


def test_profile_registered_for_go() -> None:
    assert "go" in PROFILES
    assert PROFILES["go"].receiver_field == "receiver"
    assert PROFILES["go"].decorator_wrapper is None


def test_go_parses_cleanly() -> None:
    result = chunk_source(GO_SOURCE, "go")
    assert result.status == "parsed", result.reason


def test_top_level_function_symbol() -> None:
    assert "New" in _symbols()
    assert "generic" in _symbols()


def test_pointer_receiver_method_gets_qualified_name() -> None:
    symbols = _symbols()
    assert "Engine.Serve" in symbols
    assert "Engine.handle" in symbols


def test_value_receiver_method_gets_qualified_name() -> None:
    assert "Router.String" in _symbols()


def test_types_are_class_chunks_with_their_own_symbol() -> None:
    result = chunk_source(GO_SOURCE, "go")
    kinds = {piece.symbol: piece.symbol_kind for piece in result.pieces if piece.symbol}
    assert kinds.get("Engine") == "class"
    assert kinds.get("Router") == "class"
    assert kinds.get("Engine.Serve") == "function"


def test_interface_methods_are_not_chunks() -> None:
    source = '''package x

type Store interface {
\tGet(key string) (string, bool)
\tPut(key, value string) error
}

func Use(s Store) { _, _ = s.Get("k") }
'''
    symbols = [piece.symbol for piece in chunk_source(source, "go").pieces]
    assert "Store" in symbols
    assert not any(symbol and symbol.startswith("Store.") for symbol in symbols), symbols


def test_go_body_text_stays_inside_one_chunk() -> None:
    """A function's body belongs to its chunk — the start of the next function is not swallowed."""
    result = chunk_source(GO_SOURCE, "go")
    serve = next(piece for piece in result.pieces if piece.symbol == "Engine.Serve")
    assert "w.WriteHeader(405)" in serve.text
    assert "func (e *Engine) handle" not in serve.text


def test_broken_go_file_degrades_without_losing_the_run() -> None:
    broken = "package x\n\nfunc Broken( {\n"
    result = chunk_source(broken, "go")
    assert result.status == "degraded"
    assert result.pieces, "a broken file still produces something indexable"


def test_every_non_blank_line_is_reachable() -> None:
    """Boundary integrity: no line of the file is invisible to retrieval."""
    result = chunk_source(GO_SOURCE, "go")
    covered: set[int] = set()
    for piece in result.pieces:
        covered.update(range(piece.start_line, piece.end_line + 1))
    source_lines = GO_SOURCE.splitlines()
    missing = [
        number
        for number, text in enumerate(source_lines, start=1)
        if text.strip() and number not in covered
    ]
    assert missing == [], f"lines not covered by any chunk: {missing}"


def test_unknown_language_still_falls_back() -> None:
    result = chunk_source("some text\n\nmore text\n", "rust")
    assert result.status == "fallback"
    assert result.pieces
