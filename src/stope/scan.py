"""Filesystem scanning: which files are worth indexing, and why the rest are not.

The scanner is the first place a code retrieval engine loses data silently. Every
skip is therefore counted under a reason (``binary``, ``too_large``, ``secret``,
``excluded_dir``) and the counts are part of the parse-coverage report — a tool that
quietly ignores 30% of a repository will be judged on the 70% it never saw.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
from pathlib import Path

from .models import LANGUAGES, FileRef

#: Directories that never contain source worth retrieving. VCS metadata, dependency
#: trees, build output and editor state.
EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git", ".hg", ".svn", ".stope",
        "node_modules", "__pycache__", ".venv", "venv", "env",
        ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox",
        "dist", "build", "target", ".next", ".nuxt", "coverage",
        "site-packages", ".idea", ".vscode",
    }
)

#: File name patterns excluded regardless of directory: credentials and key material.
SECRET_PATTERNS: tuple[str, ...] = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.keystore",
    "id_rsa*", "id_ed25519*", "credentials", "credentials.*", ".netrc", ".npmrc",
)

#: Default per-file ceiling. A 20 MB minified bundle is not code you can retrieve;
#: it is noise that costs embedding calls and pollutes top-k.
DEFAULT_MAX_BYTES = 1_000_000

_BINARY_PROBE = 8192


def _is_secret(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in SECRET_PATTERNS)


def _language_for(path: Path) -> str:
    return LANGUAGES.get(path.suffix.lower(), "text")


def _looks_binary(abspath: str) -> bool:
    """NUL byte in the first 8 KiB is the classic and cheap binary test."""
    try:
        with open(abspath, "rb") as fh:
            return b"\x00" in fh.read(_BINARY_PROBE)
    except OSError:
        return True


def _sha256(abspath: str) -> str:
    h = hashlib.sha256()
    with open(abspath, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scan_repo(
    root: str | os.PathLike[str],
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    include_untracked: bool = True,
) -> tuple[list[FileRef], dict[str, int]]:
    """Walk ``root`` and return the files worth indexing plus a skip-reason histogram.

    Deterministic: directories and files are visited in sorted order, so two runs over
    the same tree produce the same list — a property the incremental equivalence test
    depends on.
    """
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise NotADirectoryError(f"not a directory: {root_path}")

    refs: list[FileRef] = []
    skipped: dict[str, int] = {}

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            abspath = os.path.join(dirpath, name)
            rel = os.path.relpath(abspath, root_path).replace(os.sep, "/")

            if _is_secret(name):
                skip("secret")
                continue
            if os.path.islink(abspath):
                skip("symlink")
                continue
            try:
                size = os.path.getsize(abspath)
            except OSError:
                skip("unreadable")
                continue
            if size == 0:
                skip("empty")
                continue
            if size > max_bytes:
                skip("too_large")
                continue
            if _looks_binary(abspath):
                skip("binary")
                continue

            refs.append(
                FileRef(
                    path=rel,
                    abspath=abspath,
                    size=size,
                    sha256=_sha256(abspath),
                    language=_language_for(Path(rel)),
                )
            )

    return refs, skipped
