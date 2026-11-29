"""MCP surface and the agent workflow.

Two layers of testing, deliberately:

* the protocol is tested **in process** — handshake, tool listing, tool calls, error codes — because those
  assertions should run on every commit and a subprocess per assertion is a test nobody runs;
* the *transport* is tested **over pipes**, once, because stdout discipline and framing cannot be proven
  in process. A server that prints a stray line to stdout passes every unit test and breaks every client.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from stope.index import connect, index_repo
from stope.mcp_client import InProcessClient, McpError, StdioClient
from stope.mcp_server import INTERNAL_ERROR, INVALID_PARAMS, METHOD_NOT_FOUND, Server
from stope.workflow import TEST_FILE, TASK_ID, run_workflow

REPO_FILES = {
    "src/requests/sessions.py": '''"""Sessions."""

from urllib.parse import urlparse


class SessionRedirectMixin:
    """Mixin for handling redirects."""

    def should_strip_auth(self, old_url: str, new_url: str) -> bool:
        """Decide whether Authorization header should be removed when redirecting"""
        old_parsed = urlparse(old_url)
        new_parsed = urlparse(new_url)
        return old_parsed.hostname != new_parsed.hostname


class Session(SessionRedirectMixin):
    """A session."""

    def send(self, request):
        """Send a prepared request."""
        return request
''',
    "src/requests/__init__.py": "from .sessions import Session, SessionRedirectMixin  # noqa: F401\n",
    "tests/__init__.py": "",
}


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for relative, text in REPO_FILES.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return root


@pytest.fixture()
def server(repo: Path, tmp_path: Path):
    db = tmp_path / "index.sqlite3"
    conn = connect(db)
    index_repo(repo, conn)
    conn.close()
    instance = Server(root=repo, db=db)
    yield instance
    instance.close()


# ── protocol, in process ─────────────────────────────────────────────────────────────────────────
def test_initialize_negotiates_and_announces(server) -> None:
    with InProcessClient(server) as client:
        assert client.server_info["name"] == "stope"
        assert client.protocol.startswith("20")


def test_initialize_falls_back_on_unknown_version(server) -> None:
    result = server.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "1999-01-01", "capabilities": {}, "clientInfo": {"name": "x"}},
        }
    )
    assert result["result"]["protocolVersion"] != "1999-01-01"


def test_tools_are_listed_with_schemas(server) -> None:
    with InProcessClient(server) as client:
        names = [tool["name"] for tool in client.tools]
        assert names == ["find", "stat", "verify", "index"]
        for tool in client.tools:
            assert tool["description"], f"{tool['name']} needs a description an agent can read"
            assert tool["inputSchema"]["type"] == "object"
        find_schema = next(t for t in client.tools if t["name"] == "find")["inputSchema"]
        assert find_schema["required"] == ["query"]


def test_find_returns_hits_and_structured_content(server) -> None:
    with InProcessClient(server) as client:
        result = client.call_tool("find", {"query": "should_strip_auth", "k": 3})
        hits = result["structuredContent"]["hits"]
        assert hits, "the index contains this symbol"
        assert hits[0]["path"].endswith("sessions.py")
        assert "should_strip_auth" in (hits[0]["symbol"] or "")
        assert result["content"][0]["type"] == "text"


def test_find_offset_pages(server) -> None:
    with InProcessClient(server) as client:
        first = client.call_tool("find", {"query": "session", "k": 1})["structuredContent"]["hits"]
        second = client.call_tool("find", {"query": "session", "k": 1, "offset": 1})["structuredContent"]["hits"]
        assert first[0]["path"] != second[0]["path"] or first[0]["start_line"] != second[0]["start_line"]


def test_unknown_method_is_a_protocol_error(server) -> None:
    response = server.handle({"jsonrpc": "2.0", "id": 7, "method": "resources/list"})
    assert response["error"]["code"] == METHOD_NOT_FOUND


def test_notifications_are_not_answered(server) -> None:
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_bad_jsonrpc_version_is_rejected(server) -> None:
    response = server.handle({"id": 1, "method": "ping"})
    assert "error" in response


def test_unknown_tool_is_invalid_params(server) -> None:
    response = server.handle(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "sql", "arguments": {}}}
    )
    assert response["error"]["code"] == INVALID_PARAMS


def test_tool_errors_become_isError_results(server) -> None:
    """A raising tool is a failed tool, not a dead server."""
    with InProcessClient(server) as client:
        with pytest.raises(McpError) as excinfo:
            client.call_tool("find", {"query": ""})
        assert "query" in str(excinfo.value)


def test_stat_and_verify_report_the_index(server) -> None:
    with InProcessClient(server) as client:
        stat = client.call_tool("stat")["structuredContent"]
        assert stat["checks"]["files"] >= 2
        verify = client.call_tool("verify")["structuredContent"]
        assert verify["ok"] is True


def test_index_tool_is_callable_and_idempotent(server) -> None:
    with InProcessClient(server) as client:
        before = client.call_tool("stat")["structuredContent"]["checks"]["chunks"]
        outcome = client.call_tool("index")["structuredContent"]
        after = client.call_tool("stat")["structuredContent"]["checks"]["chunks"]
        assert outcome["indexed"] == 0, "nothing changed, so nothing was re-indexed"
        assert before == after


def test_internal_failure_keeps_the_server_alive(server, monkeypatch) -> None:
    original = server._tools["find"].handler

    def boom(_arguments):
        raise RuntimeError("kaboom")

    monkeypatch.setitem(server._tools, "find", server._tools["find"].__class__(
        name="find", description="x", schema={}, handler=boom
    ))
    response = server.handle(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "find", "arguments": {}}}
    )
    assert response["result"]["isError"] is True
    assert "kaboom" in response["result"]["content"][0]["text"]
    assert server.handle({"jsonrpc": "2.0", "id": 4, "method": "ping"})["result"] == {}
    server._tools["find"] = type(server._tools["find"])(name="find", description="x", schema={}, handler=original)


# ── transport, over pipes ───────────────────────────────────────────────────────────────────────
def test_stdio_round_trip(repo: Path, tmp_path: Path) -> None:
    """The claim a unit test cannot make: the server frames JSON on stdout and nothing else."""
    db = tmp_path / "stdio.sqlite3"
    conn = connect(db)
    index_repo(repo, conn)
    conn.close()

    client = StdioClient(
        [sys.executable, "-m", "stope.mcp_server"],
        root=repo,
        db=db,
        env={"STOPE_EMBED_BACKEND": "hashing", "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    try:
        client.initialize()
        assert client.server_info["name"] == "stope"
        tools = client.list_tools()
        assert len(tools) == 4
        result = client.call_tool("find", {"query": "should_strip_auth", "k": 2})
        assert result["structuredContent"]["hits"], "the subprocess server answered with hits"
    finally:
        client.close()
        diagnostics = "\n".join(client.stderr_tail)
    assert "Traceback" not in diagnostics, diagnostics


# ── the workflow ────────────────────────────────────────────────────────────────────────────────
def test_workflow_locates_edits_and_passes(repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "wf.sqlite3"
    conn = connect(db)
    index_repo(repo, conn)
    server = Server(root=repo, db=db)
    server._conn = conn
    try:
        with InProcessClient(server) as client:
            result = run_workflow(repo, client, policy="scripted")
    finally:
        conn.close()
        server.close()

    assert result.task == TASK_ID
    assert result.located_rank is not None and result.located_rank <= 3
    assert result.edited is True
    assert result.tests_passed is True, result.transcript[-1]
    assert (repo / TEST_FILE).exists()


def test_workflow_reports_when_the_target_is_absent(repo: Path, tmp_path: Path) -> None:
    """A workflow that cannot find its target must say so, not report success."""
    (repo / "src" / "requests" / "sessions.py").unlink()
    (repo / "src" / "requests" / "__init__.py").write_text("", encoding="utf-8")
    db = tmp_path / "wf2.sqlite3"
    conn = connect(db)
    index_repo(repo, conn)
    server = Server(root=repo, db=db)
    server._conn = conn
    try:
        with InProcessClient(server) as client:
            result = run_workflow(repo, client, policy="scripted")
    finally:
        conn.close()
        server.close()
    assert result.tests_passed is False
    assert result.error


def test_llm_policy_reports_an_unreachable_endpoint(repo: Path, tmp_path: Path) -> None:
    from stope.workflow import LlmPolicy

    db = tmp_path / "wf3.sqlite3"
    conn = connect(db)
    index_repo(repo, conn)
    server = Server(root=repo, db=db)
    server._conn = conn
    try:
        with InProcessClient(server) as client:
            result = run_workflow(
                repo,
                client,
                policy="llm",
                llm=LlmPolicy(base_url="http://127.0.0.1:9/v1", model="nope"),
            )
    finally:
        conn.close()
        server.close()
    assert result.tests_passed is False
    assert "unreachable" in (result.error or "")


def test_every_tool_result_survives_json(server) -> None:
    """The wire is JSON. A result that cannot be encoded kills the transport, not just the tool.

    Regression: `stat` returned `coverage.root` as a `PosixPath`; `json.dumps` raised inside the server
    loop and the process exited, so every subsequent request failed with a closed pipe. In-process tests
    could not see it, because in-process clients never serialise anything.
    """
    with InProcessClient(server) as client:
        for tool in client.tools:
            arguments = {"query": "session", "k": 2} if tool["name"] == "find" else {}
            result = client.call_tool(tool["name"], arguments)
            json.dumps(result)  # raises if any Path, dataclass or bytes leaked into the payload


def test_stdio_serves_every_tool(repo: Path, tmp_path: Path) -> None:
    """Over pipes — where serialisation actually happens."""
    db = tmp_path / "stdio_all.sqlite3"
    conn = connect(db)
    index_repo(repo, conn)
    conn.close()
    client = StdioClient(
        [sys.executable, "-m", "stope.mcp_server"],
        root=repo,
        db=db,
        env={"STOPE_EMBED_BACKEND": "hashing", "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    try:
        client.initialize()
        for tool in client.list_tools():
            arguments = {"query": "should_strip_auth", "k": 2} if tool["name"] == "find" else {}
            result = client.call_tool(tool["name"], arguments)
            assert result.get("content")
    finally:
        client.close()
    assert client._process.returncode == 0, client.stderr_tail
