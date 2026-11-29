"""Embedding backends (M3).

The dense signal is a *dependency*, and dependencies are where an offline tool quietly stops being
offline. Three rules follow from that:

1. **No network at query time.** Weights are fetched once by the backend at build time and cached;
   `search` never touches the network.
2. **The backend is swappable and the engine does not assume one.** A hashing backend with no
   dependencies at all ships alongside the real model, so CI and unit tests exercise the *fusion* code
   without downloading anything.
3. **A model is a measurement decision, not a default.** The name is recorded in every benchmark, because
   a score from an unknown model is not evidence.

`STOPE_EMBED_BACKEND` selects the backend (`fastembed` by default, `hashing` for tests);
`STOPE_EMBED_MODEL` overrides the model name; `STOPE_MODEL_CACHE` overrides where weights are cached.

**Where the weights live is part of "offline".** `fastembed`'s default cache is
`tempfile.gettempdir()/fastembed_cache`, and on a machine where `TMPDIR` points at a scratch directory
that is periodically pruned, "download the model once" quietly becomes "download it every few days" —
the tool still works, so nobody notices until they are offline. So the cache path is explicit here:
`$STOPE_MODEL_CACHE`, else `$XDG_CACHE_HOME/stope/models`, else `~/.cache/stope/models`.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:  # (n, dim) float32, L2-normalised
        ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Dependency-free, deterministic stand-in: hashed character trigrams, L2-normalised.

    It is a real signal (feature hashing on subwords), just a weak one. It exists so that the fusion
    layer can be tested and demoed offline; it is never good enough to quote in a benchmark, and every
    benchmark records which backend produced it.
    """

    name = "hashing-char3-256"
    dim = 256

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hashing-char3-{dim}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            lowered = text.lower()
            padded = f"  {lowered}  "
            for j in range(len(padded) - 2):
                gram = padded[j : j + 3]
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                out[i, bucket] += sign
        return _normalise(out)


def default_model_cache() -> Path:
    """A stable, non-temporary place for model weights (see the module docstring)."""
    override = os.environ.get("STOPE_MODEL_CACHE")
    if override:
        return Path(override).expanduser()
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "stope" / "models"


class FastEmbedBackend:
    """ONNX-backed embedding via `fastembed` (no torch, no network after the first fetch)."""

    def __init__(self, model_name: str = DEFAULT_MODEL, cache_dir: str | Path | None = None) -> None:
        from fastembed import TextEmbedding  # imported lazily: tests must not need it

        self.name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else default_model_cache()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(self.cache_dir))
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = np.vstack([np.asarray(vec, dtype=np.float32) for vec in self._model.embed(list(texts))])
        return _normalise(matrix)


_CACHE: dict[str, Embedder] = {}


def get_embedder(backend: str | None = None, model: str | None = None) -> Embedder:
    """Resolve the embedder once per process; backends are expensive to construct."""
    backend = (backend or os.environ.get("STOPE_EMBED_BACKEND") or "fastembed").lower()
    model = model or os.environ.get("STOPE_EMBED_MODEL") or DEFAULT_MODEL
    key = f"{backend}:{model}"
    if key in _CACHE:
        return _CACHE[key]

    if backend == "hashing":
        embedder: Embedder = HashingEmbedder()
    elif backend == "fastembed":
        embedder = FastEmbedBackend(model)
    else:
        raise ValueError(f"unknown embedding backend {backend!r} (expected fastembed|hashing)")

    _CACHE[key] = embedder
    return embedder


def embedding_text(path: str, symbol: str | None, body: str) -> str:
    """What actually gets embedded.

    The path and the symbol are part of the text on purpose: they are the strongest available hint about
    what a chunk *is*, and a model that only sees the body has to infer `Session.send` from prose. This
    is also why the dense signal does not need a separate identifier encoder to compete with BM25 on
    identifier-shaped queries.
    """
    header = f"{path}"
    if symbol:
        header = f"{header} {symbol}"
    return f"{header}\n{body}"
