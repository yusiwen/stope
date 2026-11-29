"""Embedding backend plumbing — everything here must work with no network and no model."""

from __future__ import annotations

from pathlib import Path

from stope.embed import HashingEmbedder, default_model_cache, embedding_text, get_embedder


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    embedder = HashingEmbedder(dim=64)
    first = embedder.embed(["Session.send", "send the request"])
    second = embedder.embed(["Session.send", "send the request"])
    assert (first == second).all()
    norms = (first**2).sum(axis=1) ** 0.5
    assert abs(float(norms[0]) - 1.0) < 1e-5


def test_model_cache_is_not_tmpdir(monkeypatch) -> None:
    """fastembed defaults to TMPDIR, which is pruned; that would silently re-download the model."""
    import tempfile

    monkeypatch.delenv("STOPE_MODEL_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", "/tmp/example-xdg")
    cache = default_model_cache()
    assert str(cache).startswith("/tmp/example-xdg/stope/models")
    assert not str(cache).startswith(tempfile.gettempdir() + "/fastembed")


def test_model_cache_override(monkeypatch) -> None:
    monkeypatch.setenv("STOPE_MODEL_CACHE", "/opt/stope-weights")
    assert default_model_cache() == Path("/opt/stope-weights")


def test_embedding_text_carries_path_and_symbol() -> None:
    text = embedding_text("src/requests/sessions.py", "Session.send", "def send(...): ...")
    assert text.startswith("src/requests/sessions.py Session.send")
    assert "def send" in text
    # a module-scope chunk has no symbol but keeps its path
    assert embedding_text("src/x.py", None, "import os").startswith("src/x.py\n")


def test_get_embedder_caches_per_backend(monkeypatch) -> None:
    monkeypatch.setenv("STOPE_EMBED_BACKEND", "hashing")
    from stope import embed

    embed._CACHE.clear()
    assert get_embedder() is get_embedder()
    embed._CACHE.clear()
