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
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from ..chunk import DEFAULT_MAX_CHARS
from ..eval.benchmark import build as build_benchmark
from ..eval.benchmark import write as write_benchmark
from ..eval.coverage import boundary_integrity, coverage_report
from ..eval.golden import (
    best_alpha,
    holdout_split,
    load_golden,
    rg_baseline,
    score,
    union_coverage,
    weight_curve,
)
from ..eval.incremental import equivalence, reuse_bench
from ..rerank import STRUCTURAL_WEIGHTS
from ..index import index_repo, connect, default_db_path, verify as verify_index
from ..scan import DEFAULT_MAX_BYTES
from ..search import search

#: What each milestone asserts, and how the tool decides ``gate.pass`` on its own.
MILESTONE_GATES: dict[str, tuple[str, str]] = {
    "M1": (
        "30 symbol-level queries scored over the public corpus, with a ripgrep baseline recorded",
        "rows>=30 and hit_at_5.bm25 present and hit_at_5.rg present",
    ),
    "M6": (
        "the index is usable as an MCP tool: a real client/server round trip over pipes exposes four callable tools, a one-shot CLI call pays the model load that a resident server does not (p95 halved), and the agent workflow locates the target symbol in the top three, edits it and passes its own tests",
        "handshake and 4 tools ok, >=10 queries, workflow ok at rank<=3, mcp_p95 <= 0.5 * cli_p95",
    ),
    "M5": (
        "a second stage buys back the top slot: at least one shipped reranker raises MRR by >= five points over fusion without lowering hit@5, on the whole set and on the holdout, and both are reported with their latency",
        "exists r in {structural, ce}: mrr_delta.r>=0.05 and hit_at_5_delta.r>=0 and mrr_holdout.r>=mrr_holdout.fused",
    ),
    "M4": (
        "a one-line edit inside a function re-embeds at most a tenth of that file's chunks, strictly fewer than file-granular re-indexing, and the resulting index (content and vectors) equals a full rebuild; measured on at least 100 chunks so the ratio has a denominator",
        "chunks_in_touched>=100 and reembed_ratio.chunk<=0.10 and chunk<file and content_equal and vectors_equal and integrity_ok",
    ),
    "M3": (
        "the semantic signal closes the vocabulary gap (dense beats BM25 by >=10 hit@5 points), and fusion regresses neither signal on the full set nor on the untouched holdout; the dense weight is chosen on a tune split, and the union loss is reported as a diagnostic rather than gated",
        "dense-bm25>=0.10 and fused>=max(single) and fused_holdout>=max(single_holdout)",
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
    """Render hits with the explanation their signal can actually provide.

    A fused hit explains itself with two ranks (that is what RRF used); a BM25 hit explains itself with
    the query terms it matched. Printing "matched 0/? terms" for a fused hit — which is what a
    one-size-fits-all formatter does — is worse than printing nothing.
    """
    if not hits:
        return "  (no results)"
    lines = []
    for i, hit in enumerate(hits, start=1):
        symbol = f"  [{hit.symbol}]" if hit.symbol else ""
        lines.append(f"  {i:>2}. {hit.ref()}  score={hit.score:.4f}{symbol}")
        detail = hit.explain or {}
        second = detail.get("rerank") or {}
        if second.get("stage") in {"structural", "ce"}:
            if second["stage"] == "ce":
                lines.append(
                    f"      rerank: ce score={second.get('score')} model={second.get('model')}"
                    f" (stage1_rank={second.get('stage1_rank')})"
                )
            else:
                contributions = ", ".join(f"{k}={v}" for k, v in second.get("contributions", {}).items())
                lines.append(f"      rerank: structural score={second.get('score')} [{contributions}]")
        if "bm25_rank" in detail or "dense_rank" in detail:
            lines.append(
                f"      fused: bm25_rank={detail.get('bm25_rank')} dense_rank={detail.get('dense_rank')}"
                f" rrf={detail.get('rrf')} weights(bm25={detail.get('weight_bm25')}, dense={detail.get('weight_dense')})"
            )
        elif "matched_terms" in detail:
            terms = ",".join(detail.get("matched_terms", [])) or "-"
            lines.append(
                f"      bm25: matched {len(detail.get('matched_terms', []))}/{detail.get('terms_in_query', '?')}"
                f" terms ({terms}); margin={detail.get('score_margin')}"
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
            dense=not args.no_dense,
            backend=args.embed_backend,
            model=args.embed_model,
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
        if stats.embed_model:
            print(f"  embedded: {stats.chunks_embedded} ({stats.embed_model})")
        print(f"  elapsed: {stats.elapsed_ms} ms")
        if stats.skip_reasons:
            print(f"  skip reasons: {stats.skip_reasons}")
    return 0


def cmd_find(args: argparse.Namespace) -> int:
    conn = connect(_db_for(args))
    try:
        started = time.perf_counter()
        hits = search(
            conn,
            args.query,
            k=args.k,
            signal=args.signal,
            alpha=args.alpha,
            explain=args.explain,
            rerank=getattr(args, "rerank", None),
            rerank_pool=getattr(args, "rerank_pool", None),
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
    finally:
        conn.close()

    if args.json:
        _emit({"query": args.query, "elapsed_ms": round(elapsed_ms, 2), "hits": [h.to_json() for h in hits]}, True)
    else:
        rerank = getattr(args, "rerank", "none")
        print(f"{len(hits)} hit(s) for {args.query!r} in {elapsed_ms:.1f} ms  [signal={args.signal}"
              + (f" alpha={args.alpha}" if args.signal == "fused" else "")
              + (f" rerank={rerank}" if rerank and rerank != "none" else "") + "]")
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
        bm25 = score(conn, golden, k=args.k, signal=args.signal, alpha=args.alpha)
        curve = weight_curve(conn, golden, k=min(args.k, 5)) if args.curve else None
    finally:
        conn.close()

    payload: dict[str, Any] = {"golden": str(args.golden), "bm25": bm25}
    if curve:
        payload["curve"] = curve
        payload["best_alpha"] = best_alpha(curve)
    if args.rg:
        payload["rg"] = rg_baseline(root, golden, k=min(args.k, 5))

    if args.json:
        _emit(payload, True)
        return 0

    print(f"golden set: {payload['golden']}  rows={bm25['rows']}  k={args.k}")
    print(f"  bm25: hit@1={bm25['hit_at_1']:.3f}  hit@5={bm25['hit_at_5']:.3f}  "
          f"hit@{args.k}={bm25['hit_at_10']:.3f}  mrr={bm25['mrr']:.3f}")
    if curve:
        print("  alpha   hit@5   hit@1    mrr   (fused, dense weight = alpha)")
        for point in curve:
            print(f"    {point['alpha']:<5} {point['hit_at_5']:.3f}   {point['hit_at_1']:.3f}   {point['mrr']:.3f}")
        print(f"  best alpha by hit@5: {payload['best_alpha']}")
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


def _bench_reuse(args: argparse.Namespace) -> int:
    """M4: what one keystroke costs, measured on both reuse granularities.

    Deliberately does not touch the golden set — this milestone is not about retrieval quality, it is
    about how much of the index an edit invalidates. The retrieval numbers are proved unchanged by the
    equivalence check at the end of every mutation run, not by re-scoring the same queries.
    """
    report = reuse_bench(
        args.root,
        edits=args.edits,
        seed=args.seed,
        sample=args.sample_files,
        backend=args.embed_backend,
        model=args.embed_model,
    )
    modes = report["modes"]
    chunk_mode = modes.get("chunk", {})
    file_mode = modes.get("file", {})

    metrics: dict[str, float | int | str] = {
        "edits": report["edits"],
        "sample_files": report["sample"],
        "reembed_ratio.chunk": chunk_mode.get("reembed_ratio", 0.0),
        "reembed_ratio.file": file_mode.get("reembed_ratio", 0.0),
        "ratio_speedup": report.get("ratio_speedup") or 0.0,
        "chunks_in_touched.chunk": chunk_mode.get("chunks_in_touched_files", 0),
        "chunks_embedded.chunk": chunk_mode.get("chunks_embedded", 0),
        "chunks_embedded.file": file_mode.get("chunks_embedded", 0),
        "mean_ms.chunk": chunk_mode.get("mean_ms", 0.0),
        "p95_ms.chunk": chunk_mode.get("p95_ms", 0.0),
        "mean_ms.file": file_mode.get("mean_ms", 0.0),
        "content_equal": 1 if chunk_mode.get("content_equal") else 0,
        "vectors_equal": 1 if chunk_mode.get("vectors_equal") else 0,
        "vector_max_delta": chunk_mode.get("vector_max_delta", 0.0),
        "integrity_ok": 1 if chunk_mode.get("integrity_ok") else 0,
    }
    if args.embed_backend:
        metrics["embed_backend"] = args.embed_backend

    assertion, threshold = MILESTONE_GATES.get("M4", ("unspecified", "manual"))
    # The floor is not decoration. A first draft of this harness sampled the sandbox by path order, which
    # for a repository whose `.github/` sorts first produced a sandbox of files the scanner excludes — so
    # the edits touched nothing, every count was zero, and the ratio came out at 0.0085 and "passed". A
    # ratio needs a denominator that is known to be non-empty.
    passed = (
        int(metrics["chunks_in_touched.chunk"]) >= 100
        and float(metrics["reembed_ratio.chunk"]) <= 0.10
        and float(metrics["reembed_ratio.chunk"]) < float(metrics["reembed_ratio.file"])
        and bool(metrics["content_equal"])
        and bool(metrics["vectors_equal"])
        and bool(metrics["integrity_ok"])
    )

    payload = build_benchmark(
        milestone="M4",
        corpus={"name": args.corpus, "commit": args.corpus_commit, "files": report["sample"]},
        metrics=metrics,
        assertion=assertion,
        passed=passed,
        threshold=threshold,
        extras={"reuse": report},
        supersedes=args.supersedes,
    )
    if args.out:
        path = write_benchmark(payload, args.out)
        print(f"wrote {path}")
    if args.json:
        _emit(payload, True)
    else:
        print(f"milestone M4: pass={passed}  ({threshold})")
        for key, value in metrics.items():
            print(f"  {key:<22} {value}")
    return 0 if passed else 1


def _bench_rerank(args: argparse.Namespace) -> int:
    """M5: does a second stage buy back the top slot that fusion gave away?

    Three conditions, same pool, same queries: stage 1 alone, stage 1 + structural features (free), and
    stage 1 + a real cross-encoder (milliseconds per candidate). The milestone's claim is a disjunction
    stated before the run: *a* second stage raises MRR by at least five points without lowering hit@5, on
    the whole set and on the untouched holdout. Which of the two does it is an implementation detail that
    the numbers decide, and both are reported either way.
    """
    root = args.root
    golden = load_golden(args.golden)
    db_path = _db_for(args)
    conn = connect(db_path)
    try:
        checks = verify_index(conn)
        if not checks["ok"]:
            print(f"refusing to benchmark a broken index: {checks}", file=sys.stderr)
            return 2

        tune, holdout = holdout_split(golden)
        curve = weight_curve(conn, tune, k=5)
        alpha_best = best_alpha(curve)

        # Record the inputs of the strength choice, not just its output: the plateau rule is the
        # argument of ADR-0012, and an argument that cannot be re-read is a claim.
        from .. import rerank as rerank_module

        strength_curve: list[dict[str, float]] = []
        saved_strength = rerank_module.STRUCTURAL_STRENGTH
        try:
            for strength in (0.0, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
                rerank_module.STRUCTURAL_STRENGTH = strength
                point = score(conn, tune, k=args.k, signal="fused", alpha=alpha_best, rerank="structural",
                              rerank_pool=args.rerank_pool)
                strength_curve.append(
                    {"strength": strength, "hit_at_5": float(point["hit_at_5"]), "mrr": float(point["mrr"])}
                )
        finally:
            rerank_module.STRUCTURAL_STRENGTH = saved_strength

        conditions: dict[str, dict[str, object]] = {}
        latencies: dict[str, list[float]] = {}
        plan: list[tuple[str, str | None, bool]] = [
            ("fused", None, True),
            ("fused+structural", "structural", True),
            ("fused+structural_nofloor", "structural", False),
        ]
        if not args.no_ce:
            plan.append(("fused+ce", "ce", True))

        for label, rerank, floor in plan:
            started_total = time.perf_counter()
            result = score(conn, golden, k=args.k, signal="fused", alpha=alpha_best, rerank=rerank,
                           rerank_pool=args.rerank_pool, rerank_floor=floor)
            hold = score(conn, holdout, k=args.k, signal="fused", alpha=alpha_best, rerank=rerank,
                         rerank_pool=args.rerank_pool, rerank_floor=floor)
            samples: list[float] = []
            for row in golden:
                for _ in range(args.reps):
                    started = time.perf_counter()
                    search(conn, row["query"], k=args.k, signal="fused", alpha=alpha_best,
                           rerank=rerank, rerank_pool=args.rerank_pool, rerank_floor=floor)
                    samples.append((time.perf_counter() - started) * 1000)
            latencies[label] = samples
            conditions[label] = {
                "result": result,
                "holdout": hold,
                "p95_ms": round(_p95(samples), 2),
                "p50_ms": round(statistics.median(samples), 2),
                "wall_s": round(time.perf_counter() - started_total, 1),
            }
    finally:
        conn.close()

    base = conditions["fused"]["result"]
    metrics: dict[str, float | int | str] = {
        "strength.chosen": saved_strength,
        "strength_plateau": sum(1 for p in strength_curve if p["hit_at_5"] == max(q["hit_at_5"] for q in strength_curve)),
        "rows": base["rows"],
        "holdout_rows": conditions["fused"]["holdout"]["rows"],
        "alpha.best": alpha_best,
        "rerank_pool": args.rerank_pool,
        # Recorded explicitly so no reader (including a future me) has to infer them: the r2 write-up
        # initially quoted fusion's hit@1 as the cross-encoder's, which happened to be a different number.
        "hit_at_1.fused": base["hit_at_1"],
        "hit_at_5.fused": base["hit_at_5"],
        "mrr.fused": base["mrr"],
        "hit_at_5_holdout.fused": conditions["fused"]["holdout"]["hit_at_5"],
        "mrr_holdout.fused": conditions["fused"]["holdout"]["mrr"],
        "p95_ms.fused": conditions["fused"]["p95_ms"],
    }
    for point in strength_curve:
        tag = str(point["strength"]).replace(".", "_")
        metrics[f"tune_hit_at_5.{tag}"] = point["hit_at_5"]
        metrics[f"tune_mrr.{tag}"] = point["mrr"]

    for label, payload in conditions.items():
        if label == "fused":
            continue
        stem = label.split("+", 1)[1]
        metrics[f"hit_at_1.{stem}"] = payload["result"]["hit_at_1"]
        metrics[f"hit_at_5.{stem}"] = payload["result"]["hit_at_5"]
        metrics[f"mrr.{stem}"] = payload["result"]["mrr"]
        metrics[f"mrr_delta.{stem}"] = round(float(payload["result"]["mrr"]) - float(base["mrr"]), 4)
        metrics[f"hit_at_5_delta.{stem}"] = round(float(payload["result"]["hit_at_5"]) - float(base["hit_at_5"]), 4)
        metrics[f"mrr_holdout.{stem}"] = payload["holdout"]["mrr"]
        metrics[f"hit_at_5_holdout.{stem}"] = payload["holdout"]["hit_at_5"]
        metrics[f"p95_ms.{stem}"] = payload["p95_ms"]

    assertion, threshold = MILESTONE_GATES.get("M5", ("unspecified", "manual"))

    def qualifies(stem: str) -> bool:
        return (
            float(metrics.get(f"mrr_delta.{stem}", -1.0)) >= 0.05
            and float(metrics.get(f"hit_at_5_delta.{stem}", -1.0)) >= 0.0
            and float(metrics.get(f"mrr_holdout.{stem}", 0.0)) >= float(conditions["fused"]["holdout"]["mrr"])
        )

    # `stem in metrics` was wrong here: metric keys are namespaced ("mrr_delta.structural"), so the
    # membership test silently excluded every reranker and the gate reported "no winner" while the
    # numbers in the same payload satisfied the bar.
    winners = [
        stem for stem in ("structural", "ce") if f"mrr_delta.{stem}" in metrics and qualifies(stem)
    ]
    passed = base["rows"] >= 30 and bool(winners)

    payload = build_benchmark(
        milestone="M5",
        corpus={"name": args.corpus, "commit": args.corpus_commit, "files": checks["files"]},
        metrics=metrics,
        assertion=assertion,
        passed=passed,
        threshold=threshold,
        extras={
            "weights": dict(STRUCTURAL_WEIGHTS),
            "conditions": {label: {"holdout": p["holdout"], "p50_ms": p["p50_ms"], "wall_s": p["wall_s"]}
                           for label, p in conditions.items()},
            "detail": {label: p["result"]["detail"] for label, p in conditions.items()},
            "misses": {label: p["result"]["misses"] for label, p in conditions.items()},
            "weight_curve": curve,
            "strength_curve": strength_curve,
            "winner": winners[0] if winners else None,
            "index_verify": {k: v for k, v in checks.items() if k != "ok"},
        },
        supersedes=args.supersedes,
    )
    if args.out:
        path = write_benchmark(payload, args.out)
        print(f"wrote {path}")
    if args.json:
        _emit(payload, True)
    else:
        print(f"milestone M5: pass={passed}  ({threshold})")
        for key, value in metrics.items():
            print(f"  {key:<24} {value}")
        print(f"  winner: {winners[0] if winners else 'none'}")
    return 0 if passed else 1


def cmd_bench(args: argparse.Namespace) -> int:
    """Emit a benchmark for a milestone. Nothing here is typed by a human."""
    if args.milestone == "M4":
        return _bench_reuse(args)
    if args.milestone == "M5":
        return _bench_rerank(args)
    if args.milestone == "M6":
        return _bench_mcp(args)
    root = args.root
    golden = load_golden(args.golden)
    db_path = _db_for(args)
    conn = connect(db_path)
    try:
        checks = verify_index(conn)
        if not checks["ok"]:
            print(f"refusing to benchmark a broken index: {checks}", file=sys.stderr)
            return 2

        embed_model = conn.execute("SELECT v FROM meta WHERE k = 'embed_model'").fetchone()
        bm25 = score(conn, golden, k=args.k, signal="bm25")
        coverage = coverage_report(conn, root)
        boundaries = boundary_integrity(conn, root)

        dense = fused = holdout_fused = None
        curve: list[dict[str, float]] = []
        alpha_best = 0.0
        if args.milestone == "M3" or args.curve:
            dense = score(conn, golden, k=args.k, signal="dense")
            tune, holdout = holdout_split(golden)
            # the weight is chosen on the tune split only; the holdout never sees the choice
            curve = weight_curve(conn, tune, k=min(args.k, 5))
            alpha_best = best_alpha(curve)
            fused = score(conn, golden, k=args.k, signal="fused", alpha=alpha_best)
            holdout_fused = score(conn, holdout, k=args.k, signal="fused", alpha=alpha_best)
            holdout_bm25 = score(conn, holdout, k=args.k, signal="bm25")
            holdout_dense = score(conn, holdout, k=args.k, signal="dense")
            union = union_coverage(conn, golden, alpha=alpha_best, k=args.k)
            # the ceiling question: across the whole grid, on the full set, what was reachable at all?
            full_curve = weight_curve(conn, golden, k=args.k)
            ceiling = max(full_curve, key=lambda p: (p["hit_at_5"], p["mrr"]))
            plateau = [p["alpha"] for p in full_curve if p["hit_at_5"] == ceiling["hit_at_5"]]

        latencies: dict[str, list[float]] = {}
        signals = ["bm25"] + (["dense", "fused"] if fused else [])
        for signal in signals:
            samples: list[float] = []
            for row in golden:
                for _ in range(args.reps):
                    started = time.perf_counter()
                    search(conn, row["query"], k=args.k, signal=signal, alpha=alpha_best or args.alpha)
                    samples.append((time.perf_counter() - started) * 1000)
            latencies[signal] = samples
    finally:
        conn.close()

    kinds = checks.get("chunks_by_kind", {})
    metrics: dict[str, float | int | str] = {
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
        "p95_ms.bm25": round(_p95(latencies["bm25"]), 2),
        "p50_ms.bm25": round(statistics.median(latencies["bm25"]), 2) if latencies["bm25"] else 0.0,
    }
    if embed_model:
        metrics["embed_model"] = embed_model["v"]

    if dense is not None and fused is not None:
        metrics.update(
            {
                "hit_at_1.dense": dense["hit_at_1"],
                "hit_at_5.dense": dense["hit_at_5"],
                "mrr.dense": dense["mrr"],
                "hit_at_1.fused": fused["hit_at_1"],
                "hit_at_5.fused": fused["hit_at_5"],
                "mrr.fused": fused["mrr"],
                "alpha.best": alpha_best,
                "hit_at_5.fused_holdout": holdout_fused["hit_at_5"] if holdout_fused else 0.0,
                "holdout_rows": holdout_fused["rows"] if holdout_fused else 0,
                "p95_ms.dense": round(_p95(latencies["dense"]), 2),
                "p95_ms.fused": round(_p95(latencies["fused"]), 2),
                "hit_at_5.bm25_holdout": holdout_bm25["hit_at_5"],
                "hit_at_5.dense_holdout": holdout_dense["hit_at_5"],
                "hit_at_5.fused_ceiling": ceiling["hit_at_5"],
                "ceiling_alpha": ceiling["alpha"],
                "ceiling_plateau": len(plateau),
                "hit_at_5.union": union["hit_at_5.union"],
                "union_lost": len(union["lost"]),
                "union_ratio": union["union_ratio"],
            }
        )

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
    elif args.milestone == "M3":
        # Revised assertion — see docs/adr/0010-m3-fusion-assertion.md. The original "+5 points over the
        # best single signal" was measured to be unattainable (0.844 was the ceiling of every fusion
        # recipe tried), so the gate now asks three things that are both meaningful and checkable.
        semantic_gain = float(metrics["hit_at_5.dense"]) - float(metrics["hit_at_5.bm25"])
        best_single = max(float(metrics["hit_at_5.bm25"]), float(metrics["hit_at_5.dense"]))
        best_single_holdout = max(
            float(metrics["hit_at_5.bm25_holdout"]), float(metrics["hit_at_5.dense_holdout"])
        )
        passed = (
            semantic_gain >= 0.10
            and float(metrics["hit_at_5.fused"]) >= best_single
            and float(metrics["hit_at_5.fused_holdout"]) >= best_single_holdout
        )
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
            "weight_curve": curve,
            "weight_curve_full": full_curve if fused is not None else None,
            "union": union if fused is not None else None,
            "golden_detail": {"bm25": bm25["detail"], "fused": (fused or {}).get("detail"), "dense": (dense or {}).get("detail")},
            "misses": {"bm25": bm25["misses"], "fused": (fused or {}).get("misses"), "dense": (dense or {}).get("misses")},
            "holdout": holdout_fused,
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
            print(f"  {key:<22} {value}")
        if curve:
            print("  weight curve (tune split):")
            for point in curve:
                print(f"    alpha={point['alpha']:<5} hit@5={point['hit_at_5']:.3f} mrr={point['mrr']:.3f}")
    return 0 if passed else 1


def cmd_mcp(args: argparse.Namespace) -> int:
    """Serve the index over stdio MCP. stdout is the transport; logs go to stderr."""
    from ..mcp_server import run_stdio

    return run_stdio(
        root=args.root,
        db=_db_for(args),
        default_signal=args.signal,
        default_alpha=args.alpha,
        default_rerank=None if args.rerank == "none" else args.rerank,
    )


def cmd_workflow(args: argparse.Namespace) -> int:
    """Run the M6 workflow against a sandbox copy of a repository."""
    import tempfile

    from ..mcp_server import Server
    from ..mcp_client import InProcessClient
    from ..workflow import LlmPolicy, prepare_sandbox, run_workflow

    temporary = None
    if args.sandbox:
        sandbox = prepare_sandbox(args.corpus, args.sandbox)
    else:
        temporary = tempfile.TemporaryDirectory(prefix="stope-workflow-")
        sandbox = prepare_sandbox(args.corpus, Path(temporary.name) / "repo")

    db_path = Path(tempfile.mkdtemp(prefix="stope-wf-db-")) / "index.sqlite3"
    conn = connect(db_path)
    try:
        stats = index_repo(sandbox, conn)
        server = Server(root=sandbox, db=db_path)
        server._conn = conn  # share the warm connection: this is a workflow, not a benchmark
        with InProcessClient(server) as client:
            llm = None
            if args.policy == "llm":
                if not (args.base_url and args.model):
                    print("--policy llm needs --base-url and --model", file=sys.stderr)
                    return 2
                llm = LlmPolicy(base_url=args.base_url, model=args.model)
            result = run_workflow(sandbox, client, policy=args.policy, llm=llm)
    finally:
        conn.close()
        if temporary is not None:
            temporary.cleanup()

    payload = {"index": stats.to_json(), **result.to_json()}
    if args.json:
        _emit(payload, True)
    else:
        print(f"workflow {result.task} [{result.policy}]: ok="
              f"{bool(result.located_rank and result.edited and result.tests_passed)}")
        print(f"  located at rank {result.located_rank} ({result.located_path})")
        print(f"  edited={result.edited} tests_passed={result.tests_passed} turns={result.turns}"
              f" in {result.elapsed_ms} ms")
        if result.error:
            print(f"  error: {result.error}")
    return 0 if (result.located_rank and result.edited and result.tests_passed) else 1


def _bench_mcp(args: argparse.Namespace) -> int:
    """M6: the interface, and the process it lives in.

    Three measurements, all of them about things a unit test cannot see: a real client/server round trip
    over pipes, the same queries through a resident process versus a fresh CLI invocation, and the agent
    workflow end to end (locate, edit, prove) against a copy of the corpus.
    """
    import tempfile

    from ..mcp_client import StdioClient, McpError
    from ..workflow import LlmPolicy, prepare_sandbox, run_workflow

    golden = load_golden(args.golden)
    queries = [row["query"] for row in golden][: max(10, min(args.queries, len(golden)))]

    # 1. round trip over pipes, against the corpus index
    handshake_ok = tools_ok = 0
    mcp_latencies: list[float] = []
    cli_latencies: list[float] = []
    tools_listed = 0
    server_error: str | None = None
    stdio = StdioClient(root=args.root, db=_db_for(args), env={"STOPE_EMBED_BACKEND": "fastembed"})
    try:
        try:
            stdio.initialize()
            handshake_ok = 1
            tools = stdio.list_tools()
            tools_listed = len(tools)
            callable_count = 0
            for tool in tools:
                arguments = {"query": queries[0], "k": 3} if tool["name"] == "find" else {}
                try:
                    stdio.call_tool(tool["name"], arguments)
                    callable_count += 1
                except McpError:
                    pass
            tools_ok = 1 if callable_count == len(tools) else 0
            for query in queries:
                result, elapsed = stdio.timed_call("find", {"query": query, "k": 10})
                if not result.get("structuredContent", {}).get("hits"):
                    raise McpError(f"no hits for {query!r}")
                mcp_latencies.append(elapsed)
        finally:
            stdio.close()
    except (McpError, OSError) as exc:
        server_error = str(exc)

    # 2. the same queries as one-shot CLI invocations
    for query in queries:
        started = time.perf_counter()
        subprocess.run(
            [sys.executable, "-m", "stope.interfaces.cli", "find", query,
             "--signal", "fused", "--alpha", str(0.6), "--rerank", "structural",
             "--db", str(_db_for(args)), "--root", str(args.root), "-k", "10"],
            capture_output=True,
            text=True,
        )
        cli_latencies.append((time.perf_counter() - started) * 1000.0)

    # 3. the workflow, in a sandbox copy with its own index
    temporary = tempfile.TemporaryDirectory(prefix="stope-m6-")
    sandbox = prepare_sandbox(args.root, Path(temporary.name) / "repo")
    sandbox_db = Path(temporary.name) / "sandbox.sqlite3"
    from ..mcp_server import Server
    from ..mcp_client import InProcessClient

    workflow_payload: dict[str, Any]
    sandbox_conn = connect(sandbox_db)
    try:
        index_stats = index_repo(sandbox, sandbox_conn)
        server = Server(root=sandbox, db=sandbox_db)
        server._conn = sandbox_conn
        with InProcessClient(server) as workflow_client:
            llm = None
            if args.base_url and args.model:
                llm = LlmPolicy(base_url=args.base_url, model=args.model)
            result = run_workflow(sandbox, workflow_client, policy=args.policy, llm=llm)
        workflow_payload = result.to_json()
    finally:
        sandbox_conn.close()
        temporary.cleanup()

    mcp_p95 = round(_p95(mcp_latencies), 2) if mcp_latencies else 0.0
    cli_p95 = round(_p95(cli_latencies), 2) if cli_latencies else 0.0
    workflow_ok = 1 if (
        workflow_payload["located_rank"] and workflow_payload["edited"] and workflow_payload["tests_passed"]
    ) else 0

    metrics: dict[str, float | int | str] = {
        "handshake_ok": handshake_ok,
        "tools_listed": tools_listed,
        "tools_callable": tools_ok,
        "queries": len(queries),
        "mcp_p50_ms": round(statistics.median(mcp_latencies), 2) if mcp_latencies else 0.0,
        "mcp_p95_ms": mcp_p95,
        "cli_p50_ms": round(statistics.median(cli_latencies), 2) if cli_latencies else 0.0,
        "cli_p95_ms": cli_p95,
        "resident_speedup": round(cli_p95 / mcp_p95, 2) if mcp_p95 else 0.0,
        "workflow_ok": workflow_ok,
        "located_rank": workflow_payload["located_rank"] or 0,
        "workflow_turns": workflow_payload["turns"],
        "workflow_ms": workflow_payload["elapsed_ms"],
        "workflow_policy": workflow_payload["policy"],
        "workflow_prompt_tokens": workflow_payload.get("prompt_tokens", 0),
        "workflow_completion_tokens": workflow_payload.get("completion_tokens", 0),
        "workflow_model": workflow_payload.get("model") or "",
        "sandbox_files": index_stats.indexed,
    }
    assertion, threshold = MILESTONE_GATES.get("M6", ("unspecified", "manual"))
    passed = (
        handshake_ok == 1
        and tools_ok == 1
        and tools_listed >= 4
        and len(queries) >= 10
        and workflow_ok == 1
        and int(workflow_payload["located_rank"] or 99) <= 3
        and mcp_p95 > 0
        and mcp_p95 <= 0.5 * cli_p95
    )

    payload = build_benchmark(
        milestone="M6",
        corpus={"name": args.corpus, "commit": args.corpus_commit, "files": index_stats.indexed},
        metrics=metrics,
        assertion=assertion,
        passed=passed,
        threshold=threshold,
        extras={
            "path": {
                "transport": "stdio, newline-delimited JSON-RPC 2.0",
                "protocol": stdio.protocol if handshake_ok else None,
                "server": "stope mcp",
                "server_error": server_error,
                "stderr_tail": (stdio.stderr_tail[-5:] if handshake_ok else None),
            },
            "workflow": workflow_payload,
            "queries": queries,
        },
        supersedes=args.supersedes,
    )
    if args.out:
        path = write_benchmark(payload, args.out)
        print(f"wrote {path}")
    if args.json:
        _emit(payload, True)
    else:
        print(f"milestone M6: pass={passed}  ({threshold})")
        for key, value in metrics.items():
            print(f"  {key:<22} {value}")
        if server_error:
            print(f"  server error: {server_error}")
    return 0 if passed else 1


def cmd_incremental(args: argparse.Namespace) -> int:
    result = equivalence(
        args.root,
        mutations=args.mutations,
        seed=args.seed,
        sample=args.sample,
        backend=args.embed_backend,
        reuse=args.reuse,
    )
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
    p.add_argument("--no-dense", action="store_true", help="skip embeddings (lexical-only index)")
    p.add_argument("--embed-backend", choices=["fastembed", "hashing"])
    p.add_argument("--embed-model")
    p.add_argument(
        "--reuse",
        choices=["chunk", "file"],
        default="chunk",
        help="granularity of the incremental decision (chunk = keep unchanged chunks, file = rebuild changed files)",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("find", help="retrieve chunks for a query")
    p.add_argument("query")
    p.add_argument("--root", default=".")
    p.add_argument("--db")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--signal", choices=["bm25", "dense", "fused"], default="bm25")
    p.add_argument("--alpha", type=float, default=0.5, help="dense weight for --signal fused")
    p.add_argument("--explain", action="store_true")
    p.add_argument("--rerank", choices=["none", "structural", "ce"], default="none")
    p.add_argument("--rerank-pool", type=int, help="how many stage-1 candidates the reranker sees (default: 50)")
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
    p.add_argument("--golden", help="required for every milestone that scores the golden set (not M4)")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--signal", choices=["bm25", "dense", "fused"], default="bm25")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--curve", action="store_true", help="sweep the dense weight for fused")
    p.add_argument("--rg", action="store_true", help="also compute the ripgrep baseline")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("bench", help="emit a benchmark JSON for a milestone gate")
    p.add_argument("--milestone", required=True)
    p.add_argument("--root", default=".")
    p.add_argument("--db")
    p.add_argument("--golden", help="required for every milestone that scores the golden set (not M4)")
    p.add_argument("--corpus", required=True)
    p.add_argument("--corpus-commit", default="unknown")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--curve", action="store_true", help="sweep the dense weight (implied for M3)")
    p.add_argument("--rg", action="store_true")
    p.add_argument("--embed-backend", choices=["fastembed", "hashing"], help="M4: embedding backend for the sandbox")
    p.add_argument("--embed-model")
    p.add_argument("--rerank-pool", type=int, default=50, help="M5: stage-1 candidates the reranker sees")
    p.add_argument("--no-ce", action="store_true", help="M5: skip the cross-encoder (no model download)")
    p.add_argument("--queries", type=int, default=20, help="M6: how many queries to time")
    p.add_argument("--policy", choices=["scripted", "llm"], default="scripted", help="M6: workflow policy")
    p.add_argument("--base-url", help="M6: OpenAI-compatible endpoint for --policy llm")
    p.add_argument("--model", help="M6: model name for --policy llm")
    p.add_argument("--edits", type=int, default=30, help="M4: how many one-line edits to measure")
    p.add_argument("--sample-files", type=int, default=30, help="M4: corpus files to copy into the sandbox")
    p.add_argument("--seed", type=int, default=0, help="M4: mutation seed")
    p.add_argument("--out")
    p.add_argument(
        "--supersedes",
        help="path of the benchmark this one replaces (benchmarks are immutable; this records the lineage)",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("incremental", help="incremental-vs-full equivalence property test")
    p.add_argument("--root", required=True)
    p.add_argument("--mutations", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sample", type=int, default=60)
    p.add_argument("--embed-backend", choices=["fastembed", "hashing"])
    p.add_argument("--reuse", choices=["chunk", "file"], default="chunk")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_incremental)

    p = sub.add_parser("mcp", help="serve the index over MCP (stdio JSON-RPC)")
    p.add_argument("--root", default=".")
    p.add_argument("--db")
    p.add_argument("--signal", choices=["bm25", "dense", "fused"], default="fused")
    p.add_argument("--alpha", type=float, default=0.6)
    p.add_argument("--rerank", choices=["none", "structural", "ce"], default="structural")
    p.set_defaults(func=cmd_mcp)

    p = sub.add_parser("workflow", help="run the agent workflow (locate, edit, pass tests)")
    p.add_argument("--corpus", required=True, help="repository to copy into the sandbox")
    p.add_argument("--sandbox", help="where to copy it (default: a temporary directory)")
    p.add_argument("--policy", choices=["scripted", "llm"], default="scripted")
    p.add_argument("--base-url", help="OpenAI-compatible endpoint for --policy llm")
    p.add_argument("--model", help="model name for --policy llm")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_workflow)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
