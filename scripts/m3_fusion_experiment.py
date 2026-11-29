"""M3 exploration: can fusion actually clear best-single + 5 points?

Not part of the shipped pipeline — a measurement script. It answers one question: is the M3 gate
achievable with a better fusion recipe, or is the assertion itself wrong?
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from stope.eval.golden import load_golden, score
from stope.index import connect
from stope.models import hit_at_k
from stope.search import RRF_K, _row_to_hit, fuse, search_bm25, search_dense
from stope.embed import get_embedder

DB = "/tmp/req3.db"
GOLDEN = "eval/golden/requests.jsonl"
K = 10


def ranks_for(conn, rows, pool, embedder):
    out = []
    for row in rows:
        out.append(
            (
                row,
                search_bm25(conn, row["query"], k=pool),
                search_dense(conn, row["query"], k=pool, embedder=embedder),
            )
        )
    return out


def minmax(values):
    if not values:
        return values
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def eval_ranker(prepared, ranker, k=K):
    results = []
    for row, bm25, dense in prepared:
        hits = ranker(bm25, dense)
        rank = None
        for i, hit in enumerate(hits, start=1):
            if hit.path == row["path"] and hit.overlaps(int(row["start_line"]), int(row["end_line"])):
                rank = i
                break
        results.append({"rank": rank})
    ranks = [r["rank"] for r in results if r["rank"]]
    return {
        "hit_at_5": round(hit_at_k(results, 5), 4),
        "mrr": round(sum(1 / r for r in ranks) / len(results), 4) if results else 0.0,
    }


def score_fusion(alpha: float, k=K):
    def ranker(bm25_hits, dense_hits):
        bn = minmax([h.score for h in bm25_hits])
        dn = minmax([h.score for h in dense_hits])
        combined = {}
        meta = {}
        for hit, s in zip(bm25_hits, bn):
            combined[hit.chunk_id] = combined.get(hit.chunk_id, 0.0) + (1 - alpha) * s
            meta.setdefault(hit.chunk_id, hit)
        for hit, s in zip(dense_hits, dn):
            combined[hit.chunk_id] = combined.get(hit.chunk_id, 0.0) + alpha * s
            meta.setdefault(hit.chunk_id, hit)
        return [meta[cid] for cid, _ in sorted(combined.items(), key=lambda kv: -kv[1])[:k]]

    return ranker


def main() -> None:
    golden = load_golden(GOLDEN)
    conn = connect(DB)
    embedder = get_embedder()

    singles = {"bm25": score(conn, golden, k=K, signal="bm25")["hit_at_5"],
               "dense": score(conn, golden, k=K, signal="dense")["hit_at_5"]}
    print("singles:", singles, "| best:", max(singles.values()))

    for pool in (50, 100, 200):
        prepared = ranks_for(conn, golden, pool, embedder)
        print(f"\n--- pool={pool} ---")
        for rrf_k in (10, 30, 60):
            best = (0.0, 0.0)
            for alpha in [i / 10 for i in range(0, 11)]:
                stats = eval_ranker(prepared, lambda b, d, a=alpha, rk=rrf_k: fuse(b, d, alpha=a, k=K, rrf_k=rk))
                if stats["hit_at_5"] > best[0]:
                    best = (stats["hit_at_5"], alpha)
            print(f"  rrf_k={rrf_k:<3} best hit@5={best[0]:.3f} at alpha={best[1]}")
        best = (0.0, 0.0)
        for alpha in [i / 10 for i in range(0, 11)]:
            stats = eval_ranker(prepared, score_fusion(alpha))
            if stats["hit_at_5"] > best[0]:
                best = (stats["hit_at_5"], alpha)
        print(f"  score-fusion best hit@5={best[0]:.3f} at alpha={best[1]}")

    conn.close()


if __name__ == "__main__":
    main()
