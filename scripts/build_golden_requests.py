"""Build the golden set for the reference corpus (`psf/requests`).

Why a script and not a hand-written file: the expected span is a fact about the corpus,
and facts about a corpus belong in code that reads the corpus. Hand-written line numbers
rot on the first upstream commit; a resolver re-derives them from the AST and fails loudly
when a symbol disappears.

What "span" means here: **the definition header** (`def`/`class` line + 8), not the whole
function. M1 chunks are paragraph windows, so a whole 80-line method would overlap almost
any chunk that mentions it and hit@5 would measure nothing. The header is also the region
a human opens when asking "where is this defined". M2 replaces this with the exact
tree-sitter symbol range.

Usage:

    python scripts/build_golden_requests.py ~/.cache/stope/corpora/requests \
        > eval/golden/requests.jsonl
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

# (id, query, kind, path, symbol) — symbol is "Name" for a top-level def/class or
# "Class.method" for a method. Queries are written the way a colleague would ask.
ROWS: list[tuple[str, str, str, str, str]] = [
    ("q01", "where does a session actually send a prepared request", "procedural", "src/requests/sessions.py", "Session.send"),
    ("q02", "how are session settings merged with per-request settings", "factual", "src/requests/sessions.py", "merge_setting"),
    ("q03", "how are hooks merged between the session and the request", "factual", "src/requests/sessions.py", "merge_hooks"),
    ("q04", "how does requests decide whether to strip the authorization header on a redirect", "factual", "src/requests/sessions.py", "SessionRedirectMixin.should_strip_auth"),
    ("q05", "how are redirects followed", "procedural", "src/requests/sessions.py", "SessionRedirectMixin.resolve_redirects"),
    ("q06", "how is the proxy configuration rebuilt for a redirected request", "factual", "src/requests/sessions.py", "SessionRedirectMixin.rebuild_proxies"),
    ("q07", "how does the session turn a request into a prepared request", "procedural", "src/requests/sessions.py", "Session.prepare_request"),
    ("q08", "how do environment variables affect request settings", "factual", "src/requests/sessions.py", "Session.merge_environment_settings"),
    ("q09", "how do i mount a custom adapter for a url prefix", "procedural", "src/requests/sessions.py", "Session.mount"),
    ("q10", "how is the connection pool manager initialized in the http adapter", "factual", "src/requests/adapters.py", "HTTPAdapter.init_poolmanager"),
    ("q11", "how is an ssl certificate verified", "factual", "src/requests/adapters.py", "HTTPAdapter.cert_verify"),
    ("q12", "how does the adapter get a proxy manager for a url", "factual", "src/requests/adapters.py", "HTTPAdapter.proxy_manager_for"),
    ("q13", "how is the response object built from the urllib3 response", "factual", "src/requests/adapters.py", "HTTPAdapter.build_response"),
    ("q14", "how is the final request url constructed", "factual", "src/requests/adapters.py", "HTTPAdapter.request_url"),
    ("q15", "how are proxy headers computed", "factual", "src/requests/adapters.py", "HTTPAdapter.proxy_headers"),
    ("q16", "how does the adapter send the request through urllib3", "procedural", "src/requests/adapters.py", "HTTPAdapter.send"),
    ("q17", "how is the path url built from a parsed url", "factual", "src/requests/models.py", "RequestEncodingMixin.path_url"),
    ("q18", "how are files encoded into a multipart form body", "factual", "src/requests/models.py", "RequestEncodingMixin._encode_files"),
    ("q19", "how is a hook registered for a request", "procedural", "src/requests/models.py", "RequestHooksMixin.register_hook"),
    ("q20", "how is the whole prepared request assembled", "procedural", "src/requests/models.py", "PreparedRequest.prepare"),
    ("q21", "how are parameters encoded into a query string", "factual", "src/requests/models.py", "RequestEncodingMixin._encode_params"),
    ("q22", "how does the response decode json content", "factual", "src/requests/models.py", "Response.json"),
    ("q23", "how does the response guess its encoding when the header is missing", "factual", "src/requests/models.py", "Response.apparent_encoding"),
    ("q24", "how is a status error raised for a bad response", "procedural", "src/requests/models.py", "Response.raise_for_status"),
    ("q25", "how are cookies copied from a response into the jar", "factual", "src/requests/cookies.py", "extract_cookies_to_jar"),
    ("q26", "how are two cookie jars merged", "factual", "src/requests/cookies.py", "merge_cookies"),
    ("q27", "how is http basic auth applied to a request", "factual", "src/requests/auth.py", "HTTPBasicAuth.__call__"),
    ("q28", "how is digest authentication implemented", "factual", "src/requests/auth.py", "HTTPDigestAuth.__call__"),
    ("q29", "how does the top level get helper work", "procedural", "src/requests/api.py", "get"),
    ("q30", "where is the default user agent assembled", "factual", "src/requests/utils.py", "default_headers"),
    ("q31", "how does the session pick the right adapter for a url", "factual", "src/requests/sessions.py", "Session.get_adapter"),
    ("q32", "how does the adapter obtain a connection for a tls request", "factual", "src/requests/adapters.py", "HTTPAdapter.get_connection_with_tls_context"),
]

HEADER_LINES = 8


def resolve(path: Path, symbol: str) -> tuple[int, int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parts = symbol.split(".")

    def find(nodes: list[ast.stmt], name: str) -> ast.AST | None:
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                return node
        return None

    node = find(tree.body, parts[0])
    for part in parts[1:]:
        if node is None or not isinstance(node, ast.ClassDef):
            break
        node = find(node.body, part)

    if node is None:
        raise LookupError(f"{path}: symbol {symbol!r} not found")
    start = node.lineno  # type: ignore[attr-defined]
    end = min(start + HEADER_LINES, node.end_lineno)  # type: ignore[attr-defined]
    return start, end


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    root = Path(argv[1]).resolve()
    for row_id, query, kind, rel, symbol in ROWS:
        path = root / rel
        if not path.exists():
            raise SystemExit(f"{rel} not found under {root}")
        start, end = resolve(path, symbol)
        print(
            json.dumps(
                {"id": row_id, "query": query, "kind": kind, "path": rel, "start_line": start, "end_line": end, "symbol": symbol},
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
