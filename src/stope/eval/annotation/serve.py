"""Serve the blind annotation page: one token per annotator, answers stored per token, gated export.

Blindness is structural, not a promise: the page a token receives contains the packet (identical for everyone,
no truth, no ranks) and *only that token's own* answers. There is no route that lists another annotator's work,
and the export refuses while any item is unanswered, because a blank scores as agreement in a naive kappa.

The tokens are read from a private file (mode 0600, gitignored) and reused across restarts, so a link already
sent to someone keeps working — a fresh random token per start strands every half-finished round.
"""

from __future__ import annotations

import argparse
import json
import secrets
import shutil
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

UNKNOWN = "__unknown__"
PAGE = Path(__file__).with_name("page.html")


def load_tokens(path: Path, count: int) -> dict[str, str]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["tokens"]
    labels = [chr(ord("A") + i) for i in range(count)]
    tokens = {secrets.token_urlsafe(12): label for label in labels}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tokens": tokens}, indent=2), encoding="utf-8")
    path.chmod(0o600)
    return tokens


def answers_path(state: Path, token: str) -> Path:
    return state / "answers" / f"{token}.json"


def read_answers(state: Path, token: str) -> dict[str, Any]:
    path = answers_path(state, token)
    if not path.exists():
        return {"by_id": {}, "updated_at": None}
    return json.loads(path.read_text(encoding="utf-8"))


def write_answers(state: Path, token: str, payload: dict[str, Any]) -> dict[str, Any]:
    path = answers_path(state, token)
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = {"by_id": payload.get("by_id", {}), "updated_at": int(time.time() * 1000)}
    path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
    path.chmod(0o600)
    return stored


class Handler(BaseHTTPRequestHandler):
    packet: dict[str, Any] = {}
    tokens: dict[str, str] = {}
    state: Path = Path(".")

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature fixed by the base class
        print(f"[{self.log_date_time_string()}] {format % args}")

    # ── helpers ──────────────────────────────────────────────────────────────────────────────────
    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _text(self, status: int, body: str, content_type: str = "text/plain; charset=utf-8") -> None:
        raw = body.encode()
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _token_from(self, path: str) -> str | None:
        parts = [p for p in path.split("/") if p]
        if not parts:
            return None
        candidate = parts[-1]
        return candidate if candidate in self.tokens else None

    def _render(self, token: str) -> str:
        label = self.tokens[token]
        html = PAGE.read_text(encoding="utf-8")
        # Bare placeholders: the JSON carries its own quotes, and `"@@X@@"` would produce ""A"".
        html = html.replace("@@PACKET@@", json.dumps(self.packet, ensure_ascii=False))
        html = html.replace("@@TOKEN@@", json.dumps(token))
        html = html.replace("@@LABEL@@", json.dumps(label))
        html = html.replace("@@ANSWERS@@", json.dumps(read_answers(self.state, token), ensure_ascii=False))
        return html

    # ── routes ───────────────────────────────────────────────────────────────────────────────────
    def do_GET(self) -> None:  # noqa: N802
        route = urlparse(self.path).path
        if route in ("/", "/index.html"):
            self._text(200, "annotation server — open the per-annotator link you were given", "text/plain")
            return
        if route.startswith("/api/export/"):
            token = self._token_from(route)
            if token is None:
                self._text(404, "unknown token")
                return
            stored = read_answers(self.state, token)
            by_id = stored["by_id"]
            total = len(self.packet["items"])
            missing = [item["id"] for item in self.packet["items"] if item["id"] not in by_id]
            if missing:
                self._text(
                    409,
                    f"Export blocked: {len(missing)} of {total} item(s) unanswered. "
                    "A blank is not an answer — two annotators each skipping half the items would score as "
                    "perfect agreement.",
                )
                return
            body = json.dumps(
                {"annotator": self.tokens[token], "packet": self.packet["repo"], "answers": by_id},
                indent=2,
                ensure_ascii=False,
            ).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-disposition", f'attachment; filename="answers-{self.tokens[token]}.json"')
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        token = self._token_from(route)
        if token is None:
            self._text(404, "unknown or missing token")
            return
        self._text(200, self._render(token), "text/html; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        route = urlparse(self.path).path
        if not route.startswith("/api/answers/"):
            self._text(404, "not found")
            return
        token = self._token_from(route)
        if token is None:
            self._text(404, "unknown token")
            return
        length = int(self.headers.get("content-length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._text(400, "bad json")
            return
        stored = write_answers(self.state, token, payload)
        answered = len(stored["by_id"])
        self._json(200, {"ok": True, "answered": answered, "total": len(self.packet["items"])})


def serve(packet: Path, state: Path, tokens_path: Path, host: str, port: int) -> None:
    Handler.packet = json.loads(packet.read_text(encoding="utf-8"))
    Handler.tokens = load_tokens(tokens_path, count=2)
    Handler.state = state
    state.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"packet: {Handler.packet['count']} items from {packet}")
    for token, label in Handler.tokens.items():
        print(f"  annotator {label}: http://{host}:{port}/{token}/")
    print(f"state: {state}   tokens: {tokens_path} (0600)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="serve the blind annotation page")
    parser.add_argument("--packet", required=True)
    parser.add_argument("--state", default="eval/annotation/state")
    parser.add_argument("--tokens", default="eval/annotation/state/tokens.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8791)
    args = parser.parse_args(argv)
    serve(Path(args.packet), Path(args.state), Path(args.tokens), args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
