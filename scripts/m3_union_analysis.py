"""Measure whether fusion achieves the union of what each signal finds at rank<=5.

The M3 question after the weight sweep is no longer "does fusion add 5 points" (it does not, the ceiling
is measured) but "does fusion lose anything either signal found". That is a sharper and less gameable
claim: a fused ranker should be a superset of its inputs, not a compromise between them.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from stope.eval.golden import load_golden, score
from stope.index import connect

DB = "/tmp/req3.db"
GOLDEN = "eval/golden/requests.jsonl"

golden = load_golden(GOLDEN)
conn = connect(DB)

bm25 = {row["id"]: row["rank"] for row in score(conn, golden, k=10, signal="bm25")["detail"]}
dense = {row["id"]: row["rank"] for row in score(conn, golden, k=10, signal="dense")["detail"]}
fused = {row["id"]: row["rank"] for row in score(conn, golden, k=10, signal="fused", alpha=0.6)["detail"]}

ids = sorted(golden, key=lambda r: r["id"])
hit = lambda ranks: {i for i in ranks if ranks[i] and ranks[i] <= 5}

h_bm25, h_dense, h_fused = hit(bm25), hit(dense), hit(fused)
union = h_bm25 | h_dense
print(f"rows={len(ids)}")
print(f"hit@5 bm25={len(h_bm25)} dense={len(h_dense)} fused={len(h_fused)} union={len(union)}")
print(f"found by either but lost by fusion: {sorted(union - h_fused)}")
print(f"found by fusion but by neither:     {sorted(h_fused - union)}")
print(f"neither signal finds (ceiling):     {sorted(set(bm25) - union)}")
conn.close()
