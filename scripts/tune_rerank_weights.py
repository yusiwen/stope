"""Choose the one measured parameter of the structural reranker, on the tune split.

The model has a **fixed shape** (a prior over five features) and **one scalar**: the strength of the
bonus added to the reciprocal-rank term. That is deliberate. An earlier version tuned six weights
independently on the tune split, picked a vector that looked fine there, and lost eleven MRR points on
the holdout — with twenty-six rows, six free parameters is a noise-fitting machine. One parameter and a
prior is the honest version of the same idea.

The selection rule is the same one M3 used for the fusion weight, stated as a constraint and an
objective:

    hit@5 is the constraint (stay on the best plateau), MRR is the objective (maximise inside it).

Usage:
    uv run python scripts/tune_rerank_weights.py --db <index> --golden eval/golden/requests.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from stope import rerank  # noqa: E402
from stope.rerank import choose_strength  # noqa: E402
from stope.eval.golden import holdout_split, load_golden, score  # noqa: E402
from stope.index import connect  # noqa: E402

GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)


def _score_at(conn, rows, strength: float, alpha: float) -> dict[str, float]:
    saved = rerank.STRUCTURAL_STRENGTH
    rerank.STRUCTURAL_STRENGTH = strength
    try:
        result = score(conn, rows, k=10, signal="fused", alpha=alpha, rerank="structural")
    finally:
        rerank.STRUCTURAL_STRENGTH = saved
    return {"hit_at_5": float(result["hit_at_5"]), "mrr": float(result["mrr"])}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--golden", required=True)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    conn = connect(args.db)
    golden = load_golden(args.golden)
    tune, holdout = holdout_split(golden)

    points: list[tuple[float, dict[str, float]]] = []
    for strength in GRID:
        points.append((strength, _score_at(conn, tune, strength, args.alpha)))
        print(f"  strength={strength:<5} tune hit@5={points[-1][1]['hit_at_5']:.4f} mrr={points[-1][1]['mrr']:.4f}")

    chosen = choose_strength(points)
    full = _score_at(conn, golden, chosen, args.alpha)
    held = _score_at(conn, holdout, chosen, args.alpha)
    base = score(conn, golden, k=10, signal="fused", alpha=args.alpha)
    base_held = score(conn, holdout, k=10, signal="fused", alpha=args.alpha)

    payload = {
        "strength": chosen,
        "prior": rerank.STRUCTURAL_PRIOR,
        "alpha": args.alpha,
        "tune_hit_at_5": dict(points)[chosen]["hit_at_5"] if chosen in dict(points) else None,
        "full_hit_at_5": full["hit_at_5"],
        "full_mrr": full["mrr"],
        "fused_hit_at_5": base["hit_at_5"],
        "fused_mrr": base["mrr"],
        "mrr_delta": round(full["mrr"] - float(base["mrr"]), 4),
        "holdout_hit_at_5": held["hit_at_5"],
        "holdout_mrr": held["mrr"],
        "holdout_mrr_delta": round(held["mrr"] - float(base_held["mrr"]), 4),
        "curve": [{"strength": s, **p} for s, p in points],
    }
    print(json.dumps(payload, indent=2) if args.json else f"\nchosen strength = {chosen}")
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
