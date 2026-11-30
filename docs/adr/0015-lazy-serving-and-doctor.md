# 0015. Two clocks, and a tool that measures the local machine

- **Status:** accepted
- **Date:** 2026-11-30
- **Milestone:** M8
- **Supersedes nothing.** Amends nothing in ADR-0014; it is the answer to the two rows that ADR carried.

## Context

M7 closed with two red rows (ADR-0014). M8 must decide *what to do about them* without changing any number
the book has already published, because both fixes touch retrieval quality if done the obvious way:

- embedding the corpus takes hours on this hardware (~15k characters/s measured on real code);
- dense retrieval is an exact sweep, so 1M chunks projects to ~350–550 ms against a 300 ms bar.

The obvious fixes are "embed faster" and "add an ANN index". The first does not exist at a price worth paying
(a 33M-parameter CPU model is what buys offline, dependency-free retrieval); the second changes every ranking
in chapters 8–18 and therefore needs its own holdout and its own bar (M9).

## Decision 1 — two clocks, and the index is useful between them

`stope index` takes `--defer-embedding`: chunking, FTS rows and metadata commit in hundreds of milliseconds,
and vectors are left pending. `stope embed` finishes them in per-batch transactions, resumable by construction
(an interrupted run loses at most the batch it was in). `stope find --signal fused` on a partly embedded index
fuses against whatever vectors exist and prints the coverage it used.

Measured on the development machine (gin, 119 files): lexical index 112–118 ms; the same corpus embedded
50 s; a 10k-file repository of the same profile projects to 124 minutes.

The consequence is the decision: **"fully dense" is an asynchronous property of the index, and "searchable" is
a synchronous one.** A tool that conflates them makes its user wait two hours for a feature they did not ask
for yet.

## Decision 2 — `verify` reports corruption and incompleteness separately

`verify()["ok"]` is structural: schema, FTS divergence, orphan chunks, duplicate ordinals. Embedding coverage
is a separate block (`embedding.complete`), and `missing_vectors` is counted from the join rather than from
`chunks - vectors` — the subtraction reported zero missing vectors for an index that had none, which is the
difference between "nothing is owed" and "everything is owed".

Two consumers depend on the distinction:

- `bench` refuses an index whose vectors are incomplete, naming the fix. A benchmark is a record; scoring one
  against partial vectors records a number nobody can reproduce.
- `stat`/`doctor` report incompleteness as a *state*, with an ETA, not as an error.

## Decision 3 — `doctor` measures, it does not quote

`stope doctor` answers the question a user actually has ("on my repository, on my CPU, right now") and it
refuses to answer it with someone else's benchmark:

1. **Measure in-process.** Query latency is measured over 12 queries sampled from the index's own symbols × 5
   repetitions, and reported as p50 *and* p95. Embedding throughput is measured by re-embedding 64 of the
   index's own chunks (without storing them — measuring must not mutate the index). Disk cost, chunk counts
   and parse status come from the index itself.
2. **Label projections as projections.** The 1M figure is a slope extrapolation from this index's chunk count
   and says so in the cell next to it.
3. **Refuse to over-claim near a bar.** Within 20% of a threshold the row says the verdict can flip between
   runs, because on this machine query p95 moved between 36 and 58 ms across identical benchmark runs
   (ADR-0014 Revision).
4. **Say when a measurement is optimistic.** Latency measured while the dense signal is incomplete is flagged:
   a partly embedded index makes the sweep cheaper, so the row would flatter the machine exactly when the
   index is least useful.

## Consequences

- The user-facing promise becomes: *a first result in under a second, a dense signal that arrives while you
  work, and a report that tells you which of the two you have.*
- `doctor` gives M9 a measuring instrument for free: the ANN work will be judged by the same rows, on the same
  machine, with recall added.
- Nothing published changes: deferred embedding produces vector-identical results (tested), and the
  exact-sweep numbers in chapters 8–18 remain the numbers of the exact sweep.

## Alternatives considered

| option | why not |
|---|---|
| Quantise the embedding model (INT8) to make indexing fast enough to block on | changes the vectors, so every published ranking needs re-measuring; leaves the wait at minutes, not seconds |
| Embed in a background daemon on first `find` | a CLI that spawns daemons is a service in disguise; `stope embed` is explicit, scriptable and resumable |
| Report a single "ready" flag and hide the two clocks | the user then cannot tell "the answer is not in the repository" from "the answer is not embedded yet" |
| Have `doctor` replay the recorded benchmark | answering a local question with a remote measurement is the failure mode this milestone exists to avoid |

## Evidence

- `benchmarks/2026-11-30-M7b-slo.json` — the corrected dense numbers doctor is judged against
- `tests/test_lazy.py` (6), `tests/test_doctor.py` (7)
- book chapters 23–25
