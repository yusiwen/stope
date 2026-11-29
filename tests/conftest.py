"""Fixtures: a tiny synthetic repository, used by every test that needs a corpus."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def hashing_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never download a model. The hashing backend exercises the same code path.

    This is not a convenience: a test suite that needs network is not a gate, and the fusion code needs
    to be tested on every commit.
    """
    monkeypatch.setenv("STOPE_EMBED_BACKEND", "hashing")
    from stope import embed

    embed._CACHE.clear()
    yield
    embed._CACHE.clear()


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    (root / "pkg").mkdir(parents=True)
    (root / "docs").mkdir()

    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "session.py").write_text(
        '''"""HTTP session."""


def send(self, request, **kwargs):
    """Send a prepared request and return the response."""
    response = self.adapters[request.url].send(request, **kwargs)
    return response


def request(self, method, url, **kwargs):
    """Build a request and send it."""
    return self.send(method, url, **kwargs)
''',
        encoding="utf-8",
    )
    (root / "pkg" / "exceptions.py").write_text(
        '''class RequestException(OSError):
    """Base exception."""


class HTTPError(RequestException):
    """An HTTP error occurred."""
''',
        encoding="utf-8",
    )
    (root / "docs" / "guide.md").write_text(
        "# Guide\n\nSessions keep connection pools per host.\n\nRetries are handled by urllib3.\n",
        encoding="utf-8",
    )
    (root / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (root / "server.pem").write_text("---key---\n", encoding="utf-8")
    (root / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "lib.js").write_text("function x() {}\n", encoding="utf-8")
    return root
