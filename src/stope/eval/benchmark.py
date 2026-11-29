"""Benchmark emission: the only writer of ``benchmarks/*.json``.

Shape is fixed by CHARTER §9.1.5 and validated by the umbrella's ``verify.py``:

* ``host`` is mandatory — a number from an unknown machine is not evidence;
* ``date`` must match the file name;
* ``gate.pass`` is the machine's own verdict on the assertion it was run for, and the
  human verdict in ``gates/Mx.toml`` may not contradict it.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

from .. import __version__
from ..models import SCHEMA_VERSION

LIMITATIONS = {
    "chunking": "paragraph windows (M1 baseline); tree-sitter function ranges arrive at M2",
    "ranking": "BM25 only; no dense signal, no reranker, no query rewriting",
    "cjk": "FTS5 unicode61 treats a CJK run as one token: no substring or word-level match",
    "incremental": "per-file granularity: one edited line re-chunks the whole file",
    "corpus": "single repository; multi-repo and cross-repo retrieval are M7",
    "model_cache": "weights live in $XDG_CACHE_HOME/stope/models (~65 MB); fastembed's own default is TMPDIR, which is why the path is set explicitly",
    "cli_cold_start": "each one-shot CLI invocation pays the embedding model load (~285 ms); the query p95 here is the in-process pipeline, not what a shell user feels",
    "rg_baseline": "ripgrep is unranked and traverses in parallel, so its file order (and any rank derived from it) is not deterministic; found_rate is the stable number to quote",
}


def tool_commit(repo_root: str | Path | None = None) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root or Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def host_info() -> dict[str, str]:
    return {
        "runner": os.environ.get("STOPE_RUNNER", f"local-{socket.gethostname().split('.')[0]}"),
        "platform": f"{platform.system().lower()}-{platform.machine()}",
        "python": platform.python_version(),
    }


def build(
    *,
    milestone: str,
    corpus: dict[str, Any],
    metrics: dict[str, float | int],
    assertion: str,
    passed: bool,
    threshold: str = "exists",
    extras: dict[str, Any] | None = None,
    supersedes: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": 1,
        "milestone": milestone,
        "date": date.today().isoformat(),
        "tool": {"version": __version__, "commit": tool_commit()},
        "corpus": corpus,
        "host": host_info(),
        "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()},
        "gate": {"assertion": assertion, "threshold": threshold, "pass": bool(passed)},
        "limitations": LIMITATIONS,
        "index_schema_version": SCHEMA_VERSION,
        "supersedes": supersedes,
    }
    if extras:
        payload["extras"] = extras
    return payload


def write(payload: dict[str, Any], out: str | Path) -> Path:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} exists — benchmarks are immutable; write a new file with supersedes")
    name_date = path.name[:10]  # YYYY-MM-DD prefix
    if name_date != payload["date"]:
        raise ValueError(f"file name date {name_date!r} does not match payload date {payload['date']!r}")
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
