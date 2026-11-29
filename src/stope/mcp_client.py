"""MCP client: enough protocol to drive the server, in both directions of "real".

Two implementations, because the two jobs are different:

* `InProcessClient` speaks to a `Server` object directly. Fast, no subprocess, and it is what unit tests
  should use — a test that spawns a process for every assertion is a test nobody runs.
* `StdioClient` spawns `stope mcp` and talks JSON-RPC over its pipes. That is the client an agent
  framework uses, and the only thing that can prove the *transport* works: stdout discipline, flushing,
  framing, a server that survives a bad frame.

A file descriptor is not a mock. The M6 benchmark uses `StdioClient` because the claim being measured is
about a resident process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .mcp_server import DEFAULT_PROTOCOL


class McpError(RuntimeError):
    """A JSON-RPC error response, or a tool result flagged `isError`."""


class BaseClient:
    """Shared request/response machinery. Subclasses implement `_send` and `_recv`."""

    def __init__(self) -> None:
        self._next_id = 0
        self.server_info: dict[str, Any] = {}
        self.protocol: str = DEFAULT_PROTOCOL
        self.tools: list[dict[str, Any]] = []

    # -- transport hooks -----------------------------------------------------------------------
    def _send(self, message: dict[str, Any]) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _recv(self) -> dict[str, Any]:  # pragma: no cover - overridden
        raise NotImplementedError

    # -- protocol ------------------------------------------------------------------------------
    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        request_id = self._next_id
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})
        while True:
            response = self._recv()
            if response.get("id") == request_id:  # skip notifications and stray frames
                break
        if "error" in response:
            error = response["error"]
            raise McpError(f"{error.get('code')}: {error.get('message')}")
        return response.get("result") or {}

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def initialize(self, client_name: str = "stope-workflow") -> dict[str, Any]:
        result = self.request(
            "initialize",
            {
                "protocolVersion": DEFAULT_PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": client_name, "version": "0"},
            },
        )
        self.protocol = str(result.get("protocolVersion", DEFAULT_PROTOCOL))
        self.server_info = result.get("serverInfo") or {}
        self.notify("notifications/initialized")
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        self.tools = list(self.request("tools/list").get("tools") or [])
        return self.tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        if result.get("isError"):
            text = "".join(part.get("text", "") for part in result.get("content") or [])
            raise McpError(f"tool {name} failed: {text}")
        return result

    def text_of(self, result: dict[str, Any]) -> str:
        return "".join(part.get("text", "") for part in result.get("content") or [])

    def close(self) -> None:
        return None

    def __enter__(self) -> BaseClient:
        self.initialize()
        self.list_tools()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class InProcessClient(BaseClient):
    """Talks to a `Server` object with no pipes in between."""

    def __init__(self, server) -> None:
        super().__init__()
        self._server = server
        self._pending: list[dict[str, Any]] = []

    def _send(self, message: dict[str, Any]) -> None:
        response = self._server.handle(message)
        if response is not None:
            self._pending.append(response)

    def _recv(self) -> dict[str, Any]:
        if not self._pending:
            raise McpError("no response pending — the server did not answer this request")
        return self._pending.pop(0)


class StdioClient(BaseClient):
    """Spawns the server and speaks JSON-RPC over its stdin/stdout."""

    def __init__(
        self,
        command: list[str] | None = None,
        *,
        root: str | Path,
        db: str | Path,
        env: dict[str, str] | None = None,
        startup_timeout: float = 60.0,
    ) -> None:
        super().__init__()
        self.command = command or [sys.executable, "-m", "stope.mcp_server"]
        self.command = [
            *self.command,
            "--root",
            str(Path(root).resolve()),
            "--db",
            str(Path(db)),
        ]
        merged = {**os.environ, **(env or {})}
        self._process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=merged,
        )
        self.startup_timeout = startup_timeout
        self.stderr_tail: list[str] = []

    def _send(self, message: dict[str, Any]) -> None:
        assert self._process.stdin is not None
        self._process.stdin.write(json.dumps(message) + "\n")
        self._process.stdin.flush()

    def _recv(self) -> dict[str, Any]:
        assert self._process.stdout is not None
        line = self._process.stdout.readline()
        if not line:
            code = self._process.poll()
            raise McpError(f"server closed stdout (exit code {code})")
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise McpError(f"server wrote a non-JSON line: {line!r}") from exc

    def close(self) -> None:
        process = self._process
        if process.poll() is not None:
            return
        try:
            if process.stdin:
                process.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:  # pragma: no cover - defensive
            process.kill()
            process.wait(timeout=10)
        try:
            if process.stderr:
                self.stderr_tail = process.stderr.read().splitlines()[-20:]
                process.stderr.close()
        except (OSError, ValueError):
            pass

    def timed_call(self, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        result = self.call_tool(name, arguments)
        return result, (time.perf_counter() - started) * 1000.0
