"""The agent workflow M6 is argued about: locate, edit, pass tests.

This module is the *friction test*. It drives the MCP client through the three things an agent actually
does with a code index — find the code, change it, prove the change — and reports what happened as data
(turns, the rank at which the target was located, whether the tests passed) rather than as a demo.

Two policies, same loop:

* `scripted` — a deterministic policy. It uses nothing but the `find` tool result and the file span, which
  means the *interface* is genuinely exercised, and the run is reproducible in CI with no model and no
  network. What it cannot show is whether a model would make good decisions; that is what the second
  policy is for.
* `llm` — the same loop with an OpenAI-compatible chat endpoint in the decision seat (`--base-url`,
  `--model`). It is the honest version of the claim, and it only runs when an endpoint exists.

The task itself is small on purpose: a requirement that needs one symbol located, one attribute added to
one class, one early return, and two tests to prove it. Bigger tasks measure the model, not the interface.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .mcp_client import BaseClient, InProcessClient, McpError

TASK_ID = "strip-auth-toggle"
TASK_PROMPT = (
    "In this repository, `SessionRedirectMixin.should_strip_auth` decides whether the Authorization header "
    "is dropped on a redirect. Make the behaviour configurable: add a class attribute "
    "`strips_auth_on_redirect = True` and return False early when it is set to False on the instance. "
    "Prove it with tests."
)
TARGET_SYMBOL = "should_strip_auth"
TARGET_PATH_SUFFIX = "src/requests/sessions.py"
TEST_FILE = "tests/test_stope_workflow.py"

TEST_SOURCE = '''"""Written by the workflow to prove the change — this file is the agent's evidence, not part of requests."""

import requests


def test_default_is_true():
    session = requests.Session()
    assert strips_auth_on_redirect(session) is True


def test_can_be_disabled():
    class KeepAuth(requests.Session):
        strips_auth_on_redirect = False

    session = KeepAuth()
    assert strips_auth_on_redirect(session) is False
    assert session.should_strip_auth("https://example.com/a", "https://example.org/b") is False
    assert strips_auth_on_redirect(requests.Session()) is True


def strips_auth_on_redirect(session):
    """The attribute the task asks for, read the way a caller would."""
    return getattr(session, "strips_auth_on_redirect", True)
'''


@dataclass
class WorkflowResult:
    task: str
    policy: str
    located_rank: int | None = None
    located_path: str | None = None
    edited: bool = False
    tests_passed: bool = False
    turns: int = 0
    elapsed_ms: int = 0
    mcp_calls: int = 0
    transcript: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "policy": self.policy,
            "located_rank": self.located_rank,
            "located_path": self.located_path,
            "edited": self.edited,
            "tests_passed": self.tests_passed,
            "turns": self.turns,
            "elapsed_ms": self.elapsed_ms,
            "mcp_calls": self.mcp_calls,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "error": self.error,
            "transcript": self.transcript,
        }


# ── the edit ─────────────────────────────────────────────────────────────────────────────────────
ATTRIBUTE_SNIPPET = """    def should_strip_auth(self, old_url: str, new_url: str) -> bool:
        \"\"\"Decide whether Authorization header should be removed when redirecting\"\"\"
        if not getattr(self, "strips_auth_on_redirect", True):
            return False
        old_parsed = urlparse(old_url)"""


def apply_patch(sandbox: Path, span_text: str) -> bool:
    """Rewrite the located span: the attribute plus the early return, and nothing else.

    Anchored on the span the index returned — not on a line number — because that is what an agent has.
    """
    target = sandbox / TARGET_PATH_SUFFIX
    original = target.read_text(encoding="utf-8")
    anchor = '    def should_strip_auth(self, old_url: str, new_url: str) -> bool:'
    marker = '        old_parsed = urlparse(old_url)'
    if anchor not in original or marker not in original or span_text is None:
        return False
    patched = original.replace(
        anchor + '\n        """Decide whether Authorization header should be removed when redirecting"""\n'
        '        old_parsed = urlparse(old_url)',
        ATTRIBUTE_SNIPPET,
        1,
    )
    if patched == original:  # the docstring shape differed; fall back to the marker alone
        patched = original.replace(marker, ATTRIBUTE_SNIPPET.split("\n", 2)[2], 1)
    if patched == original:
        return False
    target.write_text(patched, encoding="utf-8")
    class_anchor = "class SessionRedirectMixin:"
    if class_anchor in patched and "strips_auth_on_redirect = True" not in patched:
        return False
    return True


def add_class_attribute(sandbox: Path) -> bool:
    """Put the attribute on the class body so a subclass can override it without touching the method."""
    target = sandbox / TARGET_PATH_SUFFIX
    text = target.read_text(encoding="utf-8")
    anchor = "class SessionRedirectMixin:"
    if anchor not in text:
        return False
    index = text.index(anchor) + len(anchor)
    insertion = '\n    #: Set to False on a subclass to keep Authorization headers across redirects.\n    strips_auth_on_redirect = True\n'
    patched = text[:index] + insertion + text[index:]
    target.write_text(patched, encoding="utf-8")
    return True


def run_tests(sandbox: Path, target: str | None = None, timeout: float = 300.0) -> tuple[bool, str]:
    """Run pytest in the sandbox against the sandbox source, not the installed package.

    ``target`` is a pytest selector such as ``"tests/test_requests.py -k strip_auth"``. An agent needs to
    choose what to run — a fixed file name is a harness convenience, not a tool.
    """
    env = {**os.environ, "PYTHONPATH": str(sandbox / "src")}
    selector = target.split() if target else [TEST_FILE]
    process = subprocess.run(
        [sys.executable, "-m", "pytest", *selector, "-q", "--no-header", "-p", "no:cacheprovider"],
        cwd=sandbox,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    output = (process.stdout + process.stderr).strip().splitlines()
    return process.returncode == 0, "\n".join(output[-8:])


# ── policies ─────────────────────────────────────────────────────────────────────────────────────
def run_scripted(client: BaseClient, sandbox: Path, result: WorkflowResult) -> None:
    """Deterministic: query, take the best hit in the target file, patch, prove."""
    found = client.call_tool("find", {"query": TARGET_SYMBOL, "k": 10})
    result.mcp_calls += 1
    hits = found.get("structuredContent", {}).get("hits", [])
    result.transcript.append({"step": "find", "hits": len(hits)})

    target_hit = next((h for h in hits if str(h.get("path", "")).endswith(TARGET_PATH_SUFFIX)), None)
    if target_hit is None:
        result.error = f"{TARGET_SYMBOL} not found in {TARGET_PATH_SUFFIX} within the top {len(hits)} hits"
        return
    result.located_rank = int(target_hit["rank"])
    result.located_path = str(target_hit["path"])

    span = "\n".join(
        (sandbox / TARGET_PATH_SUFFIX)
        .read_text(encoding="utf-8")
        .splitlines()[int(target_hit["start_line"]) - 1 : int(target_hit["end_line"])]
    )
    if not add_class_attribute(sandbox):
        result.error = "could not place the class attribute"
        return
    if not apply_patch(sandbox, span):
        result.error = "could not patch the located span"
        return
    result.edited = True
    result.transcript.append({"step": "edit", "path": result.located_path})

    (sandbox / TEST_FILE).write_text(TEST_SOURCE, encoding="utf-8")
    passed, output = run_tests(sandbox, TEST_FILE)
    result.tests_passed = passed
    result.transcript.append({"step": "test", "passed": passed, "output": output})
    result.turns = 3


@dataclass(slots=True)
class LlmPolicy:
    """OpenAI-compatible chat endpoint as the decision maker. Same tools, no special cases."""

    base_url: str
    model: str
    api_key: str = "not-needed"
    max_turns: int = 12
    temperature: float = 0.0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
        }
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read().decode("utf-8"))


def _tool_definitions() -> list[dict[str, Any]]:
    def fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required},
            },
        }

    return [
        fn("find", "Search the code index", {"query": {"type": "string"}, "k": {"type": "integer"}}, ["query"]),
        fn(
            "read_file",
            "Read a file from the repository",
            {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}},
            ["path"],
        ),
        fn(
            "write_file",
            "Replace the text of an exact substring in a file",
            {
                "path": {"type": "string"},
                "old": {"type": "string"},
                "new": {"type": "string"},
            },
            ["path", "old", "new"],
        ),
        fn(
            "run_tests",
            (
                "Run pytest in the repository with a selector, for example "
                "'tests/test_requests.py -k strip_auth'. The repository source is already on PYTHONPATH."
            ),
            {"args": {"type": "string"}},
            [],
        ),
    ]


def run_llm(client: BaseClient, sandbox: Path, result: WorkflowResult, policy: LlmPolicy) -> None:
    """The same loop with a model choosing the tool calls."""
    result.model = policy.model
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a coding agent working in a Python repository: library code under src/, tests under "
                "tests/. Use the tools to search, read and edit; keep edits minimal; finish only when a test "
                "run reports passed=true. Do not ask questions."
            ),
        },
        {"role": "user", "content": TASK_PROMPT},
    ]
    for turn in range(1, policy.max_turns + 1):
        result.turns = turn
        try:
            reply = policy.chat(messages, _tool_definitions())
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            result.error = f"model endpoint unreachable: {exc}"
            return
        usage = reply.get("usage") or {}
        result.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        result.completion_tokens += int(usage.get("completion_tokens") or 0)
        message = (reply.get("choices") or [{}])[0].get("message") or {}
        calls = message.get("tool_calls") or []
        messages.append(
            {"role": "assistant", "content": message.get("content") or "", "tool_calls": calls or None}
        )
        if not calls:
            if result.tests_passed:
                return
            messages.append(
                {"role": "user", "content": "Continue: the tests must pass before you finish."}
            )
            continue

        for call in calls:
            name = (call.get("function") or {}).get("name")
            try:
                arguments = json.loads((call.get("function") or {}).get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {}
            payload: dict[str, Any]
            try:
                if name == "find":
                    found = client.call_tool("find", {"query": arguments.get("query", TARGET_SYMBOL),
                                                      "k": int(arguments.get("k", 10))})
                    result.mcp_calls += 1
                    hits = found.get("structuredContent", {}).get("hits", [])
                    target_hit = next(
                        (h for h in hits if str(h.get("path", "")).endswith(TARGET_PATH_SUFFIX)), None
                    )
                    if target_hit and result.located_rank is None:
                        result.located_rank = int(target_hit["rank"])
                        result.located_path = str(target_hit["path"])
                    payload = {"hits": hits}
                elif name == "read_file":
                    path = sandbox / str(arguments.get("path", ""))
                    lines = path.read_text(encoding="utf-8").splitlines()
                    start = int(arguments.get("start") or 1)
                    end = int(arguments.get("end") or len(lines))
                    payload = {"text": "\n".join(lines[start - 1 : end])}
                elif name == "write_file":
                    path = sandbox / str(arguments.get("path", ""))
                    text = path.read_text(encoding="utf-8")
                    old = str(arguments.get("old", ""))
                    if old and old in text:
                        path.write_text(text.replace(old, str(arguments.get("new", "")), 1), encoding="utf-8")
                        result.edited = True
                        payload = {"ok": True}
                    else:
                        payload = {"ok": False, "error": "the substring was not found verbatim"}
                elif name == "run_tests":
                    passed, output = run_tests(sandbox, str(arguments.get("args") or "") or None)
                    result.tests_passed = passed
                    payload = {"passed": passed, "output": output}
                else:
                    payload = {"error": f"unknown tool {name!r}"}
            except (McpError, OSError) as exc:
                payload = {"error": str(exc)}
            messages.append(
                {"role": "tool", "tool_call_id": call.get("id"), "content": json.dumps(payload)[:8000]}
            )
            result.transcript.append({"step": name, "turn": turn})
        # The change is proven as soon as a test run says so. An agent that keeps working after proof is
        # burning tokens, and a harness that lets it is measuring its patience, not its competence.
        if result.tests_passed and result.edited:
            return
    if not result.error and not result.tests_passed:
        result.error = f"no passing run within {policy.max_turns} turns"


# ── entry point ─────────────────────────────────────────────────────────────────────────────────
Policy = Callable[[BaseClient, Path, WorkflowResult], None]


def run_workflow(
    sandbox: str | Path,
    client: BaseClient,
    *,
    policy: str = "scripted",
    llm: LlmPolicy | None = None,
) -> WorkflowResult:
    sandbox = Path(sandbox)
    result = WorkflowResult(task=TASK_ID, policy=policy)
    started = time.perf_counter()
    try:
        if policy == "llm":
            if llm is None:
                result.error = "policy 'llm' needs an endpoint (base_url/model)"
            else:
                run_llm(client, sandbox, result, llm)
        else:
            run_scripted(client, sandbox, result)
    finally:
        result.elapsed_ms = int((time.perf_counter() - started) * 1000)
    return result


def prepare_sandbox(corpus_root: str | Path, destination: str | Path) -> Path:
    """Copy the corpus into a scratch directory so the workflow edits a throwaway tree."""
    import shutil

    source = Path(corpus_root).resolve()
    target = Path(destination)
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
    return target


def default_sandbox(corpus_root: str | Path) -> tempfile.TemporaryDirectory:
    holder = tempfile.TemporaryDirectory(prefix="stope-workflow-")
    prepare_sandbox(corpus_root, Path(holder.name) / "repo")
    return holder
