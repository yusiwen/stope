"""Incremental equivalence: the property test that makes incremental indexing credible.

The claim under test is narrow and checkable: **after any sequence of edits, the
incremental index contains exactly the chunks a full rebuild would contain** — same
paths, same ordinals, same spans, same content hashes. Identifiers may differ; content
may not.

If this property ever fails, the tool is wrong, not "slightly stale". That is why the
test lives in the package (so ``make eval`` can run it) and in ``tests/`` (so CI runs it).
"""

from __future__ import annotations

import os
import random
import shutil
import sqlite3
import tempfile
from pathlib import Path

from ..index import chunk_fingerprints, connect, index_repo

MUTATIONS = ("create", "edit", "rename", "delete", "empty", "newdir")


def _sample_files(root: Path, limit: int) -> list[Path]:
    files = [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix in {".py", ".md", ".txt", ".toml"} and p.stat().st_size < 200_000
    ]
    return files[:limit]


def _apply_one(root: Path, files: list[Path], mutation: str, rng: random.Random) -> str:
    alive = [f for f in files if f.exists()]
    if not alive:
        return "noop"

    if mutation == "create":
        target = root / f"generated_{rng.randrange(10_000)}.py"
        target.write_text(f"def generated_{rng.randrange(1000)}():\n    return {rng.randrange(100)}\n", encoding="utf-8")
        files.append(target)
        return f"create {target.name}"

    if mutation == "edit":
        target = rng.choice(alive)
        text = target.read_text(encoding="utf-8", errors="replace")
        target.write_text(text + f"\n# edited {rng.randrange(10_000)}\n", encoding="utf-8")
        return f"edit {target.name}"

    if mutation == "rename":
        target = rng.choice(alive)
        new = target.with_name(f"renamed_{rng.randrange(10_000)}_{target.name}")
        target.rename(new)
        files[files.index(target)] = new
        return f"rename {target.name}"

    if mutation == "delete":
        target = rng.choice(alive)
        target.unlink()
        files.remove(target)
        return f"delete {target.name}"

    if mutation == "empty":
        target = rng.choice(alive)
        target.write_text("", encoding="utf-8")
        return f"empty {target.name}"

    if mutation == "newdir":
        directory = root / f"pkg_{rng.randrange(1000)}"
        directory.mkdir(exist_ok=True)
        (directory / "__init__.py").write_text("", encoding="utf-8")
        (directory / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
        files.extend([directory / "__init__.py", directory / "mod.py"])
        return f"newdir {directory.name}"

    return "noop"


def equivalence(
    corpus_root: str | Path,
    *,
    mutations: int = 20,
    seed: int = 0,
    sample: int = 60,
    max_chars: int = 1200,
) -> dict[str, object]:
    """Run ``mutations`` random changes and compare incremental against full rebuild."""
    rng = random.Random(seed)
    corpus_root = Path(corpus_root).resolve()

    with tempfile.TemporaryDirectory(prefix="stope-equiv-") as tmp:
        tmp_path = Path(tmp)
        work = tmp_path / "work"
        work.mkdir()

        for src in _sample_files(corpus_root, sample):
            rel = src.relative_to(corpus_root)
            dest = work / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)

        files = _sample_files(work, sample)

        inc_db = connect(tmp_path / "inc.sqlite3")
        index_repo(work, inc_db, max_chars=max_chars)

        applied: list[str] = []
        for _ in range(mutations):
            applied.append(_apply_one(work, files, rng.choice(MUTATIONS), rng))
        index_repo(work, inc_db, max_chars=max_chars)

        full_root = tmp_path / "full"
        shutil.copytree(work, full_root)
        full_db = connect(tmp_path / "full.sqlite3")
        index_repo(full_root, full_db, max_chars=max_chars)

        inc = chunk_fingerprints(inc_db)
        full = chunk_fingerprints(full_db)
        inc_db.close()
        full_db.close()

        return {
            "mutations": mutations,
            "seed": seed,
            "applied": applied,
            "chunks_incremental": len(inc),
            "chunks_full": len(full),
            "only_incremental": sorted(inc - full)[:10],
            "only_full": sorted(full - inc)[:10],
            "equal": inc == full,
        }
