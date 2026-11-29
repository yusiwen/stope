# 0013. A hand-written MCP surface, and why it is tools rather than resources

- **Status:** accepted
- **Date:** 2026-11-29
- **Charter:** §6 (M6 row)

## Context

M6 has to turn the engine into something an agent can call. Two decisions were open: **how much of Model
Context Protocol to implement and with what**, and **what shape the surface takes** — tools, resources, or
both.

The tempting answer to the first is the official SDK: `pip install mcp`, get the handshake right for free.
The cost is a dependency tree (pydantic, anyio, httpx, ...) in a project whose selling point is that it
indexes a repository into one SQLite file with no runtime services, and a protocol layer that cannot be
tested without it.

The tempting answer to the second is to expose the index as a **resource** — `stope://chunk/{id}` — because
resources are how MCP models "content the model can read".

## Decision

**1. Hand-written, protocol-first.** `mcp_server.py` implements `initialize` (with version negotiation),
`notifications/initialized`, `ping`, `tools/list` and `tools/call` over stdio, newline-delimited JSON-RPC
2.0. That is the complete path a client needs for tool use; `resources/*` and `prompts/*` are answered
with `-32601 method not found`, which is a *correct* protocol answer and not a gap to be papered over.

Two disciplines are load-bearing and are what the tests pin down:

- **stdout carries protocol frames and nothing else.** Diagnostics go to stderr. A stray `print` corrupts
  the stream and the client reports a broken pipe on the *next* request, which is a miserable bug to find.
- **A tool cannot take the server down.** Tool exceptions become `isError: true` results; the loop
  survives a malformed frame; and a result that cannot be JSON-encoded yields an internal error frame
  rather than an exception out of the write path. (That last one was found the hard way: `stat` returned a
  `PosixPath`, `json.dumps` raised inside the loop, and the process exited — invisible to every in-process
  test, because in-process clients never serialise.)

**2. Tools, four of them: `find`, `stat`, `verify`, `index`.** The choice follows from what the data is:
resources are addressable, enumerable content, and a code index is neither. There is no meaningful URI for
"the chunks that match `should_strip_auth`" before the query exists, and the model does not want to browse
1,734 chunks — it wants to ask a question and get ten answers. `stat` and `verify` exist because the most
common agent failure with a code index is not "wrong results", it is "the index is stale or the file was
never indexed", and the model needs a way to find that out instead of concluding the code does not exist.

`index` is a tool rather than a background behaviour on purpose: an agent that edits a file and then
searches again should be able to say what it did and see it take effect, rather than wonder whether the
tool is magic.

## Consequences

- ~250 lines of protocol code that can be read in one sitting, tested end to end over real pipes, and
  shipped with no new dependency. The MCP version is negotiated, not assumed.
- If MCP adds a capability the project needs (`sampling`, `elicitation`, progress notifications), it is
  implemented deliberately rather than inherited by upgrading a dependency.
- The agent workflow (`workflow.py`) is the friction test, and it is deliberately policy-agnostic: a
  deterministic policy runs in CI with no model and no network; an OpenAI-compatible policy takes the same
  loop with a model in the decision seat.
- Recorded honestly in the M6 gate: the benchmark's workflow ran with the **scripted** policy, because no
  model endpoint was available on the machine. The LLM policy returns a structured failure when the
  endpoint is unreachable, so the absence is visible rather than silent.

## Revisit when

- a second client (an editor plugin, a remote agent) needs `resources` — then the resource shape becomes a
  real requirement instead of a guess;
- or MCP's streamable-HTTP transport replaces stdio for the tooling this project targets.

## Evidence

- `benchmarks/2026-11-29-M6-mcp.json` (umbrella repository): handshake, four callable tools, resident p95
  25.4 ms against a 397.6 ms one-shot CLI, workflow at rank 1 with tests passing
- `tests/test_mcp.py` — 19 tests: protocol shape, error codes, tool errors, serialisability, and a real
  subprocess round trip
- `src/stope/workflow.py` — the loop both policies share
