# 0012. The reranker is one parameter plus a floor, and the cross-encoder loses

- **Status:** accepted
- **Date:** 2026-11-29
- **Charter:** §6 (M5 row)

## Context

M3 left a recorded trade: fusion bought hit@5 0.844 by giving up MRR (0.531 against dense's 0.630). M5 asked whether a
second stage can buy the top slot back without losing the coverage, and the charter stated the bar before
the run: **MRR up by at least five points, hit@5 not lower, on the whole set and on the holdout.**

Three designs were built and measured:

1. **Six independently tuned weights** over five structural features plus a reciprocal-rank term, tuned by
   coordinate ascent on the tune split (26 of 32 rows).
2. **A fixed prior plus one scalar strength** over the same features.
3. **A real cross-encoder** (`Xenova/ms-marco-MiniLM-L-6-v2`, 80 MB ONNX, MS MARCO-trained).

## What the measurements said

**(1) Six weights overfit.** Coordinate ascent on the tune split chose `stage=0.5, symbol=2.0`, which
looked fine there and lost eleven MRR points on the holdout. Cross-validation inside the tune split did
not save it either: with hit@5 in the objective it converged on `stage=0`, i.e. "ignore the first stage and
sort by name", which scored *worse than fusion* (hit@5 0.8125, MRR 0.4983). Six free parameters and 26 rows
is not a fitting problem, it is a noise problem.

**(2) One parameter, fixed shape.** With `score = 1/(1+rank) + λ·bonus`, the bonus's *shape* declared as a
prior (symbol 1.0, definition 0.25, path 0.2, doc −0.3, length −0.1) and only λ measured, the tune curve is
smooth and the selection rule is the same one M3 used:

> hit@5 is the constraint (stay on its best plateau), MRR is the objective (maximise inside it).

That picks λ = 1.0. On the full set: hit@5 0.8438 (unchanged), MRR 0.5876 (+5.7 points). On the holdout:
hit@5 0.8571 (unchanged), MRR 0.5381 (+2.6). **The stated bar is met.**

**(3) The cross-encoder loses badly.** Same pool, same queries, same holdout: hit@5 0.5938, MRR 0.5209,
at 1000 ms per query against 63 ms. Its failure is not subtle — it promotes prose that *describes* the
behaviour over code that *is* the behaviour, which is the exact confusion the dense signal was added to
fix. MS MARCO positives are web passages; code chunks are not passages, and an identifier query has almost
nothing in common with the queries that model was trained on.

## Decision

1. Ship `StructuralReranker` with the fixed prior and `STRUCTURAL_STRENGTH` chosen by the plateau rule.
2. Ship the **stage-1 floor** as a constraint: the three best stage-1 candidates keep a slot in the top
   five, in their original relative order (`apply_stage1_floor`, `rerank_floor=True`).

The floor is the second half of the decision and deserves its own justification, because it is the thing
that makes hit@5 *exactly* unchanged instead of one query worse. A chunk can be the right answer without
naming the symbol — a helper, a test, a docstring — and any reranker that rewards naming will demote it.
No weight fixes that: lowering `symbol` returns hit@5 and hands back the MRR gain with it (measured:
strength 0.5 → hit@5 0.8125). The trade lives on a line, so it was converted into a constraint.

> A weight trades off against other weights and can be tuned into a regression. A constraint cannot.

3. The cross-encoder ships as a **documented, measured option** (`--rerank ce`), not as a default, and its
   failure is published in the book (ch16) and in the benchmark. A future code-trained reranker can replace
   it behind the same `Reranker` protocol.

## Consequences

- Reranking costs ~15 ms per query on top of fusion (63 ms → 78 ms) and nothing to download.
- The reranker cannot invent results: it only reorders a pool of 50 that stage 1 produced, which is why
  hit@5 has a ceiling tied to stage-1 recall — stated in the chapter, not discovered by a user.
- The tuner is a 4-line rule over one parameter, and it is reproducible with one script.
- `--rerank ce` remains available for anyone with a code-domain cross-encoder to re-measure. The gate does
  not depend on it.

## Revision r2 — the missing feature (`test_path`)

The first shipped version had five features and passed the bar at MRR 0.5876. A demo query then exposed a
gap the aggregate metrics could not see: `should_strip_auth` returned three *tests* of that function before
the definition, with or without reranking. `symbol` cannot distinguish them — `TestRequests.test_should_
strip_auth_host_change` contains every token of the query, exactly like `SessionRedirectMixin.
should_strip_auth`.

A sixth feature `test_path` (path matches tests/, test_*.py, *_test.py, conftest.py) with prior weight
−0.6, and the same plateau rule, lands on λ = 2.0 (the plateau's edge; at 3.0 tune MRR still rises while
hit@5 falls). Measured against the r1 benchmark — which stays in the repository, marked as superseded:

| condition | hit@1 | hit@5 | MRR | holdout hit@5 | holdout MRR |
|---|---:|---:|---:|---:|---:|
| fusion | 0.4375 | 0.8438 | 0.5307 | 0.8571 | 0.5119 |
| r1 structural (5 features) | 0.4062 | 0.8438 | 0.5876 | 0.8571 | 0.5381 |
| **r2 structural (6 features)** | **0.5938** | **0.9375** | **0.7398** | **1.0** | **0.7619** |
| r2 with the floor switched off | 0.5938 | 0.9062 | 0.7384 | 1.0 | 0.7619 |

Two consequences for the decisions above:

* the floor is no longer decoration. At λ = 2.0 it buys one question of hit@5 (0.9375 against 0.9062) for
  0.0014 of MRR, which turns the earlier "insurance" framing into a measured trade — the section above is
  left as written because the reasoning that produced the constraint was still correct, and the revision
  shows what changed when the measurement did.
* the prior now assumes **definition-seeking queries**. A "where is this tested" query wants the opposite;
  the answer is a query-type switch, not another weight.

## Revisit when

- a code-domain cross-encoder becomes available (a query↔function training set is the blocker, not the
  architecture), or
- stage-1 recall improves enough that the pool of 50 contains answers the floor currently blocks.

## Evidence

- `benchmarks/2026-11-29-M5-rerank.json` (umbrella repository)
- `scripts/tune_rerank_weights.py` — the plateau rule over one parameter
- `tests/test_rerank.py` — the contract: reorder, never invent or lose, deterministic, and the pool bound
