"""MCP server: the retrieval engine as a tool an agent can call.

The protocol surface here is deliberately small and hand-written, because the interesting decisions are
*which* tools exist and *what they return* — not whether we can depend on an SDK. What is implemented is
the part of Model Context Protocol that a client needs to be useful:

    initialize -> notifications/initialized -> tools/list -> tools/call

Stdio transport, one JSON-RPC 2.0 object per line, responses in the same shape. Two disciplines matter
more than they look:

* **stdout carries protocol frames and nothing else.** A stray print corrupts the stream, so every
  diagnostic goes to stderr (see `_log`). This is the classic way a hand-written server dies.
* **Errors are protocol errors, not crashes.** A tool that raises returns `isError: true` with the message
  in `content`, so the agent sees a failed tool rather than a dead server.

Tools are: ``find`` (retrieval), ``stat`` (what the index contains), ``verify`` (is it intact), and
``index`` (bring it up to date). All four are parameterised queries — which is the reason this is a tool
surface rather than a resource surface: see chapter 17.
"""

from __future__ import annotations

import json
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from . import __version__
from .index import connect, index_repo, verify as verify_index
from .models import SCHEMA_VERSION
from .search import search

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL = PROTOCOL_VERSIONS[0]

#: JSON-RPC 2.0 error codes used below.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


def _jsonable(value: Any) -> Any:
    """Make a tool payload safe to put on the wire.

    A `Path` in a result dict is the kind of thing that kills a server: `json.dumps` raises, the write
    never happens, the client sees a closed pipe. Found exactly this way — `stat` returned `coverage.root`
    as a `PosixPath`, and every in-process test passed because in-process clients never serialise.
    """
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _log(message: str) -> None:
    """Diagnostics go to stderr. stdout is the transport."""
    print(f"[stope] {message}", file=sys.stderr, flush=True)


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]


class Server:
    """One index, one process, four tools."""

    def __init__(
        self,
        *,
        root: str | Path,
        db: str | Path,
        default_signal: str = "fused",
        default_alpha: float = 0.6,
        default_rerank: str | None = "structural",
        default_k: int = 10,
    ) -> None:
        self.root = Path(root).resolve()
        self.db_path = Path(db)
        self.default_signal = default_signal
        self.default_alpha = default_alpha
        self.default_rerank = default_rerank
        self.default_k = default_k
        self._conn = None
        self.initialized = False
        self.protocol = DEFAULT_PROTOCOL
        self._tools = {
            spec.name: spec
            for spec in (
                ToolSpec(
                    name="find",
                    description=(
                        "Search the indexed repository for code chunks matching a query. Returns the best "
                        "chunks with their file path, line span, symbol name, score and the evidence behind "
                        "the ranking. Prefer identifiers (`Session.send`) or short behavioural phrases over "
                        "long questions."
                    ),
                    schema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Identifier, symbol or short phrase"},
                            "k": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                            "signal": {"type": "string", "enum": ["bm25", "dense", "fused"]},
                            "offset": {
                                "type": "integer",
                                "minimum": 0,
                                "default": 0,
                                "description": "Skip this many top hits (for a second page)",
                            },
                        },
                        "required": ["query"],
                    },
                    handler=self._tool_find,
                ),
                ToolSpec(
                    name="stat",
                    description=(
                        "Describe the index: file and chunk counts, per-language coverage, how many chunks are "
                        "functions/classes/modules, and which files were skipped and why. Use it to find out "
                        "whether a file you expect is even in the index."
                    ),
                    schema={"type": "object", "properties": {}},
                    handler=self._tool_stat,
                ),
                ToolSpec(
                    name="verify",
                    description=(
                        "Check index integrity: schema version, FTS/vector row counts, orphan chunks, missing "
                        "FTS rows, duplicate ordinals. Read-only and cheap."
                    ),
                    schema={"type": "object", "properties": {}},
                    handler=self._tool_verify,
                ),
                ToolSpec(
                    name="index",
                    description=(
                        "Bring the index up to date with the working tree. Incremental: only changed files are "
                        "re-chunked and only genuinely new chunks are embedded. Run it after editing files."
                    ),
                    schema={
                        "type": "object",
                        "properties": {
                            "force": {"type": "boolean", "default": False},
                            "dense": {"type": "boolean", "default": True},
                        },
                    },
                    handler=self._tool_index,
                ),
            )
        }

    # ── connection ────────────────────────────────────────────────────────────────────────────────
    @property
    def conn(self):
        if self._conn is None:
            self._conn = connect(self.db_path)
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ── tools ─────────────────────────────────────────────────────────────────────────────────────
    def _tool_find(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = str(arguments.get("query", "")).strip()
        if not query:
            raise ValueError("`query` is required and must be a non-empty string")
        k = int(arguments.get("k", self.default_k))
        offset = max(0, int(arguments.get("offset", 0)))
        signal = str(arguments.get("signal", self.default_signal))
        hits = search(
            self.conn,
            query,
            k=k + offset,
            signal=signal,
            alpha=self.default_alpha,
            rerank=self.default_rerank,
        )
        page = hits[offset:]
        lines = [f"{len(page)} hit(s) for {query!r} [signal={signal}]"]
        for rank, hit in enumerate(page, start=1 + offset):
            symbol = f"  [{hit.symbol}]" if hit.symbol else ""
            lines.append(f"{rank}. {hit.ref()}{symbol}  score={hit.score}")
        return {
            "content": [{"type": "text", "text": "\n".join(lines)}],
            "structuredContent": {
                "query": query,
                "signal": signal,
                "offset": offset,
                "hits": [
                    {
                        "rank": rank,
                        "path": hit.path,
                        "start_line": hit.start_line,
                        "end_line": hit.end_line,
                        "symbol": hit.symbol,
                        "score": hit.score,
                        "source": hit.source,
                    }
                    for rank, hit in enumerate(page, start=1 + offset)
                ],
            },
        }

    def _tool_stat(self, _arguments: dict[str, Any]) -> dict[str, Any]:
        from .eval.coverage import coverage_report

        coverage = coverage_report(self.conn, self.root)
        checks = verify_index(self.conn)
        text = (
            f"files {checks['files']} | chunks {checks['chunks']} | vectors {checks['vectors']} "
            f"| coverage {coverage['coverage.files']:.2f} | schema {checks['schema_version']} "
            f"| ok {checks['ok']}"
        )
        return {
            "content": [{"type": "text", "text": text}],
            "structuredContent": {"coverage": coverage, "checks": checks},
        }

    def _tool_verify(self, _arguments: dict[str, Any]) -> dict[str, Any]:
        checks = verify_index(self.conn)
        return {
            "content": [{"type": "text", "text": json.dumps(checks, default=str)}],
            "structuredContent": checks,
        }

    def _tool_index(self, arguments: dict[str, Any]) -> dict[str, Any]:
        stats = index_repo(
            self.root,
            self.conn,
            force=bool(arguments.get("force", False)),
            dense=bool(arguments.get("dense", True)),
        )
        return {
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"indexed {stats.indexed} file(s), {stats.chunks} chunk(s) in {stats.elapsed_ms} ms;"
                        f" embedded {stats.chunks_embedded} new chunk(s), reused {stats.reused_chunks}"
                    ),
                }
            ],
            "structuredContent": stats.to_json(),
        }

    # ── protocol ──────────────────────────────────────────────────────────────────────────────────
    def tools(self) -> list[dict[str, Any]]:
        return [
            {"name": spec.name, "description": spec.description, "inputSchema": spec.schema}
            for spec in self._tools.values()
        ]

    def _result(self, request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _error(self, request_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}

    def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Handle one JSON-RPC message. Returns ``None`` for notifications (which are not answered)."""
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            return self._error(request.get("id") if isinstance(request, dict) else None, INVALID_REQUEST,
                              "expected a JSON-RPC 2.0 object")
        method = request.get("method")
        params = request.get("params") or {}
        request_id = request.get("id")
        is_notification = "id" not in request

        if method == "initialize":
            requested = params.get("protocolVersion") if isinstance(params, dict) else None
            self.protocol = requested if requested in PROTOCOL_VERSIONS else DEFAULT_PROTOCOL
            self.initialized = True
            return self._result(
                request_id,
                {
                    "protocolVersion": self.protocol,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "stope", "version": __version__},
                    "instructions": (
                        "Code search over a local repository. Start with `find` and a symbol name; call "
                        "`stat` when a file you expect does not appear; call `index` after editing files."
                    ),
                },
            )

        if method in {"notifications/initialized", "initialized"}:
            return None

        if method == "ping":
            return self._result(request_id, {})

        if method == "tools/list":
            return self._result(request_id, {"tools": self.tools()})

        if method == "tools/call":
            if not isinstance(params, dict):
                return self._error(request_id, INVALID_PARAMS, "tools/call expects an object")
            name = params.get("name")
            spec = self._tools.get(str(name))
            if spec is None:
                return self._error(request_id, INVALID_PARAMS, f"unknown tool {name!r}")
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                return self._error(request_id, INVALID_PARAMS, "`arguments` must be an object")
            try:
                payload = spec.handler(arguments)
                if "structuredContent" in payload:
                    payload["structuredContent"] = _jsonable(payload["structuredContent"])
                return self._result(request_id, payload)
            except (ValueError, KeyError, TypeError) as exc:
                return self._result(
                    request_id,
                    {"content": [{"type": "text", "text": f"error: {exc}"}], "isError": True},
                )
            except Exception as exc:  # a tool must not take the server down
                _log(f"tool {name} failed: {exc}\n{traceback.format_exc()}")
                return self._result(
                    request_id,
                    {"content": [{"type": "text", "text": f"internal error: {exc}"}], "isError": True},
                )

        if method in {"shutdown", "exit"}:
            return self._result(request_id, {}) if not is_notification else None

        if is_notification:
            return None
        return self._error(request_id, METHOD_NOT_FOUND, f"method {method!r} not found")


def run_stdio(
    *,
    root: str | Path,
    db: str | Path,
    default_signal: str = "fused",
    default_alpha: float = 0.6,
    default_rerank: str | None = "structural",
    stdin: Iterable[str] | None = None,
    stdout=None,
) -> int:
    """Serve until stdin closes. One JSON object per line in, one per line out."""
    server = Server(
        root=root,
        db=db,
        default_signal=default_signal,
        default_alpha=default_alpha,
        default_rerank=default_rerank,
    )
    source = stdin if stdin is not None else sys.stdin
    sink = stdout if stdout is not None else sys.stdout
    _log(f"serving {server.root} schema={SCHEMA_VERSION}")

    for line in source:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            response: dict[str, Any] | None = server._error(None, PARSE_ERROR, f"invalid JSON: {exc}")
        else:
            try:
                response = server.handle(request)
            except Exception as exc:  # never let a frame kill the loop
                _log(f"handler crashed: {exc}\n{traceback.format_exc()}")
                response = server._error(request.get("id") if isinstance(request, dict) else None,
                                         INTERNAL_ERROR, str(exc))
        if response is not None:
            try:
                encoded = json.dumps(response, ensure_ascii=False)
            except (TypeError, ValueError) as exc:  # never let an unserialisable result kill the transport
                _log(f"response for id={response.get('id')} is not serialisable: {exc}")
                request_id = response.get("id") if isinstance(response, dict) else None
                encoded = json.dumps(server._error(request_id, INTERNAL_ERROR, f"unserialisable result: {exc}"))
            try:
                sink.write(encoded + "\n")
                sink.flush()
            except (BrokenPipeError, OSError):
                _log("client closed the pipe; stopping")
                break
    server.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    from .interfaces.cli import build_parser

    args = build_parser().parse_args(["mcp", *(argv or sys.argv[1:])])
    _log("starting")
    return run_stdio(
        root=args.root,
        db=args.db,
        default_signal=args.signal,
        default_alpha=args.alpha,
        default_rerank=None if args.rerank == "none" else args.rerank,
    )


if __name__ == "__main__":
    raise SystemExit(main())
