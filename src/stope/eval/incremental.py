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

import numpy as np

from ..index import chunk_fingerprints, connect, index_repo, verify

MUTATIONS = ("create", "edit", "rename", "delete", "empty", "newdir")

#: Vectors are floats produced by an optimiser-free inference pass; two runs of the same model on the
#: same machine are bit-identical in practice, but a tolerance is stated so the property is honest about
#: what it checks. 1e-4 is far below any gap that would change a ranking, and far above float32 noise.
VECTOR_TOLERANCE = 1e-4


def vector_fingerprints(conn: sqlite3.Connection) -> dict[tuple[str, int, str], np.ndarray]:
    """Chunk-content identity -> embedding, for comparing incremental against full rebuild.

    Keyed by content, not by id, for the same reason ``chunk_fingerprints`` is: a rebuild numbers rows
    differently, and the property under test is that the *same*
    chunk has the same vector in both.
    """
    rows = conn.execute(
        "SELECT f.path, c.ord, c.sha256, v.vec"
        " FROM chunk_vectors v JOIN chunks c ON c.id = v.chunk_id JOIN files f ON f.id = c.file_id"
    ).fetchall()
    return {
        (row["path"], int(row["ord"]), row["sha256"]): np.frombuffer(row["vec"], dtype=np.float32)
        for row in rows
    }


def compare_vectors(
    left: dict[tuple[str, int, str], np.ndarray], right: dict[tuple[str, int, str], np.ndarray]
) -> tuple[bool, float]:
    """Compare two vector maps, returning ``(equal, max_abs_delta)``."""
    if not left and not right:
        return True, 0.0
    if left.keys() != right.keys():
        return False, float("inf")
    worst = 0.0
    for key, vec in left.items():
        delta = float(np.max(np.abs(vec - right[key])))
        worst = max(worst, delta)
    return worst <= VECTOR_TOLERANCE, worst


def _sample_files(root: Path, limit: int, prefer: tuple[str, ...] = ()) -> list[Path]:
    """A bounded slice of the corpus. ``prefer`` moves suffixes to the front instead of filtering.

    Sampling by path order alone gives an alphabetically-biased slice — for a repository whose `.github/`
    directory sorts first, that is a sandbox of markdown, which is the wrong corpus for a chunking
    experiment. Preference ordering keeps the slice mixed but representative.
    """
    files = [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix in {".py", ".md", ".txt", ".toml"} and p.stat().st_size < 200_000
    ]
    if prefer:
        files.sort(key=lambda path: (0 if path.suffix in prefer else 1, str(path)))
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
    backend: str | None = None,
    reuse: str = "chunk",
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
        index_repo(work, inc_db, max_chars=max_chars, backend=backend, reuse=reuse)

        applied: list[str] = []
        for _ in range(mutations):
            applied.append(_apply_one(work, files, rng.choice(MUTATIONS), rng))
        index_repo(work, inc_db, max_chars=max_chars, backend=backend, reuse=reuse)

        full_root = tmp_path / "full"
        shutil.copytree(work, full_root)
        full_db = connect(tmp_path / "full.sqlite3")
        index_repo(full_root, full_db, max_chars=max_chars, backend=backend, reuse="chunk")

        inc = chunk_fingerprints(inc_db)
        full = chunk_fingerprints(full_db)
        vectors_equal, vector_delta = compare_vectors(vector_fingerprints(inc_db), vector_fingerprints(full_db))
        inc_check = verify(inc_db)
        inc_db.close()
        full_db.close()

        return {
            "mutations": mutations,
            "seed": seed,
            "reuse": reuse,
            "applied": applied,
            "chunks_incremental": len(inc),
            "chunks_full": len(full),
            "only_incremental": sorted(inc - full)[:10],
            "only_full": sorted(full - inc)[:10],
            "equal": inc == full,
            "vectors_equal": vectors_equal,
            "vector_max_delta": vector_delta,
            "integrity_ok": bool(inc_check["ok"]),
            "orphan_chunks": inc_check["orphan_chunks"],
            "missing_vectors": inc_check["missing_vectors"],
        }


def _one_line_edit(path: Path, tag: str) -> bool:
    """Make a realistic one-line edit: insert a comment inside the first indented block.

    Inserting *inside* a function is the case that matters — it changes one function's chunk and shifts
    the line numbers of everything below it, which is exactly the situation where a positional chunk
    identity would fail and a content-addressed one survives.
    """
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    if not lines:
        return False
    for index, line in enumerate(lines):
        stripped = line.lstrip()
        if not stripped or stripped.startswith(("#", '"', "'")):
            continue
        indent = line[: len(line) - len(stripped)]
        if len(indent) >= 4:
            lines.insert(index + 1, f"{indent}# touch {tag}")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return True
    lines.append(f"# touch {tag}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def _chunks_in_file(conn: sqlite3.Connection, rel: str) -> int:
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM chunks c JOIN files f ON f.id = c.file_id WHERE f.path = ?", (rel,)
    ).fetchone()
    return int(row["n"]) if row else 0


def reuse_bench(
    corpus_root: str | Path,
    *,
    edits: int = 30,
    seed: int = 0,
    sample: int = 30,
    max_chars: int = 1200,
    backend: str | None = None,
    model: str | None = None,
    modes: tuple[str, ...] = ("chunk", "file"),
) -> dict[str, object]:
    """Measure what one keystroke costs, for each reuse granularity.

    The question M4 exists to answer: after a one-line edit, how much of the file has to be embedded
    again? "chunk" reuses every chunk whose content survived; "file" is the M1-M3 behaviour and is kept
    as the control, so the improvement is measured rather than asserted.
    """
    import time

    rng = random.Random(seed)
    corpus_root = Path(corpus_root).resolve()
    report: dict[str, object] = {"edits": edits, "sample": sample, "modes": {}}

    with tempfile.TemporaryDirectory(prefix="stope-reuse-") as tmp:
        tmp_path = Path(tmp)
        for mode in modes:
            work = tmp_path / mode
            work.mkdir()
            for src in _sample_files(corpus_root, sample, prefer=(".py",)):
                dest = work / src.relative_to(corpus_root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)

            db = connect(tmp_path / f"{mode}.sqlite3")
            first = index_repo(work, db, max_chars=max_chars, backend=backend, model=model, reuse=mode)

            # Edit files the indexer actually kept: editing an excluded file measures nothing.
            rows = db.execute("SELECT f.path, f.language FROM files f ORDER BY f.path").fetchall()
            indexed = [work / r["path"] for r in rows if (work / r["path"]).exists()]
            targets = [path for path, row in zip(indexed, rows) if row["language"] == "python"] or indexed
            if not targets:
                report["modes"][mode] = {"error": "no indexed files to edit"}
                db.close()
                continue

            per_edit: list[dict[str, object]] = []
            for i in range(edits):
                target = targets[i % len(targets)]
                rel = target.relative_to(work).as_posix()
                before = _chunks_in_file(db, rel)
                if not _one_line_edit(target, f"{mode}-{i}"):
                    continue
                started = time.perf_counter()
                stats = index_repo(work, db, max_chars=max_chars, backend=backend, model=model, reuse=mode)
                elapsed = (time.perf_counter() - started) * 1000.0
                per_edit.append(
                    {
                        "file": rel,
                        "chunks_in_file": before,
                        "embedded": stats.chunks_embedded,
                        "new": stats.chunks_new,
                        "dropped": stats.chunks_dropped,
                        "ms": round(elapsed, 2),
                    }
                )

            touched = sum(int(e["chunks_in_file"]) for e in per_edit) or 1
            embedded = sum(int(e["embedded"]) for e in per_edit)
            times = [float(e["ms"]) for e in per_edit] or [0.0]
            times_sorted = sorted(times)

            mode_report: dict[str, object] = {
                "edits_applied": len(per_edit),
                "chunks_in_touched_files": touched,
                "chunks_embedded": embedded,
                "reembed_ratio": round(embedded / touched, 4),
                "mean_ms": round(sum(times) / len(times), 2),
                "p95_ms": round(times_sorted[min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))], 2),
                "max_ms": round(max(times), 2),
                "initial_index_ms": first.elapsed_ms,
                "initial_chunks_embedded": first.chunks_embedded,
                "per_edit": per_edit,
            }

            # Content + vector equivalence for the mode under test, against a full rebuild of the same tree.
            full_root = tmp_path / f"{mode}-full"
            shutil.copytree(work, full_root)
            full_db = connect(tmp_path / f"{mode}-full.sqlite3")
            index_repo(full_root, full_db, max_chars=max_chars, backend=backend, model=model)
            inc_check = verify(db)
            inc_fp = chunk_fingerprints(db)
            full_fp = chunk_fingerprints(full_db)
            vectors_equal, vector_delta = compare_vectors(vector_fingerprints(db), vector_fingerprints(full_db))
            full_db.close()
            db.close()

            mode_report.update(
                {
                    "content_equal": inc_fp == full_fp,
                    "vectors_equal": vectors_equal,
                    "vector_max_delta": vector_delta,
                    "integrity_ok": bool(inc_check["ok"]),
                    "missing_vectors": inc_check["missing_vectors"],
                    "orphan_chunks": inc_check["orphan_chunks"],
                }
            )
            report["modes"][mode] = mode_report  # type: ignore[index]

    modes_report = report["modes"]  # type: ignore[index]
    if "chunk" in modes_report and "file" in modes_report:  # type: ignore[operator]
        chunk_ratio = modes_report["chunk"]["reembed_ratio"]  # type: ignore[index]
        file_ratio = modes_report["file"]["reembed_ratio"]  # type: ignore[index]
        report["ratio_speedup"] = round(file_ratio / chunk_ratio, 2) if chunk_ratio else None
    return report
