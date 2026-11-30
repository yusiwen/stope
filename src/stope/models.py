"""Shared data model.

Every component speaks these three types, and the teaching implementations in
``docs/naive/`` import them too — one model, two code paths (CHARTER §4). The JSON
shape of ``Hit`` is a public contract: it carries ``schema_version`` and is what the
MCP server, the CLI and the evaluation harness all emit.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Iterable

#: Bumped whenever a field is renamed or its meaning changes. The CLI refuses to
#: read an index whose schema_version it does not know. v2 added files.parse_status
#: (parsed / degraded / fallback) and symbol attribution on every chunk; v3 added
#: chunk_vectors for the dense signal.
SCHEMA_VERSION = 5

#: Languages we can chunk. ``other`` is scanned but degraded to line windows.
LANGUAGES = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".md": "markdown",
    ".rst": "restructuredtext",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".sql": "sql",
    ".sh": "shell",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
}


@dataclass(frozen=True, slots=True)
class FileRef:
    """A file selected by the scanner, before chunking."""

    path: str          # repo-relative, POSIX separators
    abspath: str
    size: int
    sha256: str
    language: str

    @property
    def is_text(self) -> bool:
        return self.language != "binary"


@dataclass(frozen=True, slots=True)
class Symbol:
    """An addressable unit inside a file.

    At M1 only ``module`` is produced (one per file); M2 replaces this with
    tree-sitter function/class spans. ``symbol_path`` stays in the model from day one
    because the third architecture invariant (CHARTER §5) requires every chunk to say
    which symbol it belongs to — including "none, this is module scope".
    """

    name: str
    kind: str          # function | class | method | module
    start_line: int
    end_line: int

    @property
    def path(self) -> str:
        return self.name


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable unit. ``start_line``/``end_line`` are 1-based and inclusive."""

    id: int
    file_id: int
    path: str
    ord: int
    start_line: int
    end_line: int
    text: str
    sha256: str
    symbol: str | None = None
    symbol_kind: str = "module"

    def overlaps(self, start_line: int, end_line: int) -> bool:
        """True when this chunk shares any line with the given span."""
        return not (self.end_line < start_line or self.start_line > end_line)


@dataclass(frozen=True, slots=True)
class Hit:
    """A retrieval result, shaped exactly as JSON for the CLI and MCP."""

    path: str
    start_line: int
    end_line: int
    score: float
    chunk_id: int
    repo: str = ""
    symbol: str | None = None
    source: str = "bm25"
    explain: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema_version"] = SCHEMA_VERSION
        return payload

    def ref(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"

    def qualified(self) -> str:
        """`repo/path:span` — what a hit means when two repositories share a path."""
        return f"{self.repo}/{self.ref()}" if self.repo else self.ref()

    def overlaps(self, start_line: int, end_line: int) -> bool:
        """True when this hit's span shares a line with the expected span."""
        return not (self.end_line < start_line or self.start_line > end_line)


@dataclass(slots=True)
class IndexStats:
    """Counters produced by an indexing run; the CLI prints them, tests assert on them."""

    scanned: int = 0
    skipped: int = 0
    indexed: int = 0
    unchanged: int = 0
    removed: int = 0
    chunks: int = 0
    reused_chunks: int = 0  # chunks not re-embedded: unchanged files + chunks reused inside changed ones
    files_parsed: int = 0
    files_degraded: int = 0
    files_fallback: int = 0
    chunks_function: int = 0
    chunks_class: int = 0
    chunks_module: int = 0
    chunks_new: int = 0
    chunks_dropped: int = 0
    chunks_embedded: int = 0
    embed_model: str = ""
    elapsed_ms: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def hit_at_k(rows: Iterable[dict[str, Any]], k: int) -> float:
    """Fraction of rows whose expected span is covered by one of the top-``k`` hits.

    A row counts when ``rank <= k`` *and* the hit overlaps the expected span; the
    harness pre-computes ``rank`` per row (see ``stope.eval.golden``).
    """
    rows = list(rows)
    if not rows:
        return 0.0
    return sum(1 for r in rows if r.get("rank") is not None and r["rank"] <= k) / len(rows)

#: Tables a read path may assume exist. Missing any of them means "there is no index here", which is a
#: different answer from "the index is corrupt", and the CLI can say which.
REQUIRED_TABLES = frozenset({"meta", "repos", "files", "chunks", "chunks_fts"})
