"""Command line interface.

Design rules that come from the charter rather than taste:

* every command can emit JSON with a stable ``schema_version`` (§4 "Interfaces");
* ``find`` can explain its ranking (§4 "``--explain`` shows why each hit ranked");
* ``verify`` never writes (§4 "crash safety");
* ``bench`` refuses to overwrite an existing benchmark (§9.1.5 immutability).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from ..chunk import DEFAULT_MAX_CHARS
from ..eval.benchmark import build as build_benchmark
from ..eval.benchmark import write as write_benchmark
from ..eval.coverage import boundary_integrity, coverage_report
from ..eval.golden import load_golden, rg_baseline, score
from ..eval.incremental import equivalence
from ..index import index_repo, connect, default_db_path, verify as verify_index
from ..scan import DEFAULT_MAX_BYTES
from ..search import search

#: What each milestone asserts, and how the tool decides ``gate.pass`` on its own.
MILESTONE_GATES: dict[str, tuple[str, str]] = {
    "M1": (
        "30 symbol-level queries scored over the public corpus, with a ripgrep baseline recorded",
        "rows>=30 and hit_at_5.bm25 present and hit_at_5.rg present",
    ),
    "M2": (
        "every chunk boundary lands on a syntax node, the spans tile each parsed file without overlap or hole, and parse coverage >= 0.95",
        "coverage.files>=0.95 and boundary_ok",
    ),
}


def _db_for(args: argparse.Namespace) -> Path:
    if getattr(args, "db", None):
        return Path(args.db)
    return default_db_path(getattr(args, "root", ".") or ".")


def _emit(payload: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    if isinstance(payload, str):
        print(payload)


def _fmt_hits(hits: Sequence[Any]) -> str:
    if not hits:
        return "  (no results)"
    lines = []
    for i, hit in enumerate(hits, start=1):
        symbol = f"  [{hit.symbol}]" if hit.symbol else ""
        lines.append(f"  {i:>2}. {hit.ref()}  score={hit.score:.4f}{symbol}")
        if hit.explain:
            terms = ",".join(hit.explain.get("matched_terms", []))
            lines.append(
                f"      matched {hit.explain.get('matched_terms_count', len(hit.explain.get('matched_terms', [])))}"
                f"/{hit.explain.get('terms_in_query', '?')} terms ({terms});"
                f" margin={hit.explain.get('score_margin')}"
            )
    return "\n".join(lines)


def cmd_index(args: argparse.Namespace) -> int:
    db_path = _db_for(args)
    conn = connect(db_path)
    try:
        stats = index_repo(
            args.root,
            conn,
            max_bytes=args.max_bytes,
            max_chars=args.max_chars,
            force=args.force,
        )
    finally:
        conn.close()
    if args.json:
        _emit({"db": str(db_path), **stats.to_json()}, True)
    else:
        print(f"indexed {args.root} -> {db_path}")
        print(
            f"  files: scanned={stats.scanned} indexed={stats.indexed}"
            f" unchanged={stats.unchanged} removed={stats.removed} skipped={stats.skipped}"
        )
        print(f"  chunks: {stats.chunks} new/updated, {stats.reused_chunks} reused")
        print(f"  elapsed: {stats.elapsed_ms} ms")
        if stats.skip_reasons:
            print(f"  skip reasons: {stats.skip_reasons}")
    return 0


def cmd_find(args: argparse.Namespace) -> int:
    conn = connect(_db_for(args))
    try:
        started = time.perf_counter()
        hits = search(conn, args.query, k=args.k, explain=args.explain)
        elapsed_ms = (time.perf_counter() - started) * 1000
    finally:
        conn.close()

    if args.json:
        _emit({"query": args.query, "elapsed_ms": round(elapsed_ms, 2), "hits": [h.to_json() for h in hits]}, True)
    else:
        print(f"{len(hits)} hit(s) for {args.query!r} in {elapsed_ms:.1f} ms")
        print(_fmt_hits(hits))
    return 0


def cmd_stat(args: argparse.Namespace) -> int:
    db_path = _db_for(args)
    conn = connect(db_path)
    try:
        report = coverage_report(conn, args.root)
        boundaries = boundary_integrity(conn, args.root)
        checks = verify_index(conn)
        meta = {row["k"]: row["v"] for row in conn.execute("SELECT k, v FROM meta")}
    finally:
        conn.close()

    payload = {"db": str(db_path), "meta": meta, "coverage": report, "boundaries": boundaries, "verify": checks}
    if args.json:
        _emit(payload, True)
        return 0

    print(f"index: {db_path}")
    print(f"  root={meta.get('root')}  chunks={meta.get('chunks')}  indexed_at_ms={meta.get('indexed_at_ms')}")
    print(f"  coverage: {report['files_chunked']}/{report['files_scanned']} files chunked "
          f"({report['chunked_ratio']:.1%})")
    for language, slot in report["languages"].items():
        print(f"    {language:<16} files={slot['files']:<5} chunked={slot['chunked']:<5} chunks={slot['chunks']}")
    if report["skipped"]:
        print(f"  skipped: {report['skipped']}")
    print(f"  boundaries: ok={boundaries['ok']}  overlaps={boundaries['overlap_count']} holes={boundaries['hole_count']}"
          f"  (checked {boundaries['files_checked']} parsed files)")
    if boundaries["holes"][:3]:
        for hole in boundaries["holes"][:3]:
            print(f"    hole: {hole}")
    print(f"  verify: ok={checks['ok']}  {checks}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    conn = connect(_db_for(args))
    try:
        checks = verify_index(conn)
    finally:
        conn.close()
    _emit(checks, args.json)
    if not args.json:
        print(f"verify: ok={checks['ok']}")
    return 0 if checks["ok"] else 1


def cmd_eval(args: argparse.Namespace) -> int:
    root = args.root
    golden = load_golden(args.golden)
    conn = connect(_db_for(args))
    try:
        bm25 = score(conn, golden, k=args.k)
    finally:
        conn.close()

    payload: dict[str, Any] = {"golden": str(args.golden), "bm25": bm25}
    if args.rg:
        payload["rg"] = rg_baseline(root, golden, k=min(args.k, 5))

    if args.json:
        _emit(payload, True)
        return 0

    print(f"golden set: {payload['golden']}  rows={bm25['rows']}  k={args.k}")
    print(f"  bm25: hit@1={bm25['hit_at_1']:.3f}  hit@5={bm25['hit_at_5']:.3f}  "
          f"hit@{args.k}={bm25['hit_at_10']:.3f}  mrr={bm25['mrr']:.3f}")
    if "rg" in payload and payload["rg"].get("available"):
        rg = payload["rg"]
        print(f"  rg  : found={rg['found_rate']:.3f}  hit@1={rg['hit_at_1']:.3f}  hit@5={rg['hit_at_5']:.3f}"
              f"  mrr={rg['mrr']:.3f}  (unranked: ~{rg['mean_files_listed']:.0f} files listed per query)")
    if bm25["misses"]:
        print(f"  misses: {', '.join(bm25['misses'])}")
    for row in bm25["detail"]:
        mark = "ok " if row["rank"] else "MISS"
        print(f"    {mark} {row['id']:<22} rank={row['rank']}  expected={row['expected']}  top1={row['top1']}")
    return 0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1)))))
    return ordered[idx]


def cmd_bench(args: argparse.Namespace) -> int:
    root = args.root
    golden = load_golden(args.golden)
    db_path = _db_for(args)
    conn = connect(db_path)
    try:
        checks = verify_index(conn)
        if not checks["ok"]:
            print(f"refusing to benchmark a broken index: {checks}", file=sys.stderr)
            return 2
        bm25 = score(conn, golden, k=args.k)
        coverage = coverage_report(conn, root)
        boundaries = boundary_integrity(conn, root)
        latencies: list[float] = []
        for row in golden:
            for _ in range(args.reps):
                started = time.perf_counter()
                search(conn, row["query"], k=args.k)
                latencies.append((time.perf_counter() - started) * 1000)
    finally:
        conn.close()

    kinds = checks.get("chunks_by_kind", {})
    metrics: dict[str, float | int] = {
        "hit_at_1.bm25": bm25["hit_at_1"],
        "hit_at_5.bm25": bm25["hit_at_5"],
        "mrr.bm25": bm25["mrr"],
        "rows": bm25["rows"],
        "chunks": sum(slot["chunks"] for slot in coverage["languages"].values()),
        "chunks_function": kinds.get("function", 0),
        "chunks_class": kinds.get("class", 0),
        "chunks_module": kinds.get("module", 0),
        "coverage.files": coverage["coverage.files"],
        "boundary_ok": 1 if boundaries["ok"] else 0,
        "p95_ms": round(_p95(latencies), 2),
        "p50_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
    }

    if args.rg:
        rg = rg_baseline(root, golden, k=min(args.k, 5))
        if rg.get("available"):
            metrics["hit_at_5.rg"] = rg["hit_at_5"]
            metrics["mrr.rg"] = rg["mrr"]
            metrics["found_rate.rg"] = rg["found_rate"]
            metrics["mean_files_listed.rg"] = rg["mean_files_listed"]

    assertion, threshold = MILESTONE_GATES.get(args.milestone, ("unspecified", "manual"))
    if args.milestone == "M1":
        passed = metrics["rows"] >= 30 and "hit_at_5.bm25" in metrics and "hit_at_5.rg" in metrics
    elif args.milestone == "M2":
        passed = float(metrics["coverage.files"]) >= 0.95 and bool(metrics["boundary_ok"])
    else:
        passed = False

    payload = build_benchmark(
        milestone=args.milestone,
        corpus={
            "name": args.corpus,
            "commit": args.corpus_commit,
            "files": coverage["files_scanned"],
        },
        metrics=metrics,
        assertion=assertion,
        passed=passed,
        threshold=threshold,
        extras={
            "coverage": coverage,
            "boundaries": boundaries,
            "golden_detail": bm25["detail"],
            "misses": bm25["misses"],
            "index_verify": {k: v for k, v in checks.items() if k != "ok"},
        },
    )

    if args.out:
        path = write_benchmark(payload, args.out)
        print(f"wrote {path}")
    if args.json:
        _emit(payload, True)
    else:
        print(f"milestone {args.milestone}: pass={passed}  ({threshold})")
        for key, value in metrics.items():
            print(f"  {key:<20} {value}")
    return 0 if passed else 1


def cmd_incremental(args: argparse.Namespace) -> int:
    result = equivalence(args.root, mutations=args.mutations, seed=args.seed, sample=args.sample)
    if args.json:
        _emit(result, True)
    else:
        print(f"incremental equivalence: equal={result['equal']}  "
              f"chunks={result['chunks_incremental']} (full rebuild: {result['chunks_full']})")
        if not result["equal"]:
            print(f"  only incremental: {result['only_incremental']}")
            print(f"  only full:        {result['only_full']}")
    return 0 if result["equal"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stope", description="Offline, incremental code retrieval.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="build or update the index")
    p.add_argument("root", nargs="?", default=".")
    p.add_argument("--db")
    p.add_argument("--force", action="store_true", help="re-chunk every file")
    p.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    p.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("find", help="retrieve chunks for a query")
    p.add_argument("query")
    p.add_argument("--root", default=".")
    p.add_argument("--db")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--explain", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_find)

    p = sub.add_parser("stat", help="index statistics and parse coverage")
    p.add_argument("--root", default=".")
    p.add_argument("--db")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_stat)

    p = sub.add_parser("verify", help="integrity check (read-only)")
    p.add_argument("--root", default=".")
    p.add_argument("--db")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("eval", help="score the golden set")
    p.add_argument("--root", default=".")
    p.add_argument("--db")
    p.add_argument("--golden", required=True)
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--rg", action="store_true", help="also compute the ripgrep baseline")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("bench", help="emit a benchmark JSON for a milestone gate")
    p.add_argument("--milestone", required=True)
    p.add_argument("--root", default=".")
    p.add_argument("--db")
    p.add_argument("--golden", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--corpus-commit", default="unknown")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--rg", action="store_true")
    p.add_argument("--out")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("incremental", help="incremental-vs-full equivalence property test")
    p.add_argument("--root", required=True)
    p.add_argument("--mutations", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sample", type=int, default=60)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_incremental)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
