# 0014. The acceptance table, amended where the design cannot meet it

- **Status:** accepted
- **Date:** 2026-11-30
- **Charter:** §4 (acceptance bars), §6 (M7 row)

## Context

§4 of the charter states eight acceptance rows and says v1.0 must be green on all of them. M7 is the
milestone that measures them instead of assuming them. Measured on the machine the project is developed on
(a DGX Spark, aarch64, local NVMe):

| row | bar | measured | verdict |
|---|---|---|---|
| second language | parses and chunks with the same instrument | Go: 119/119 files chunked, boundaries clean, hit@5 1.0 on a 10-row symbol set | green |
| multi-repo | two repos in one index, hits name their repo | 2 repos, 4,046 chunks, filtered hit@5 0.9062 against 0.8438 unfiltered | green |
| scale, lexical | 10k files cold < 60 s | **0.82 s** for 10k files / 40k chunks; 100k projected at 8.2 s | green |
| scale, with embeddings | (same row, default configuration) | 355 chunks/s -> **112.6 s** for 10k files | **red** |
| query latency | p95 < 300 ms at 1M chunks | 35.3 ms at 4,046 chunks -> **353 ms projected at 1M** | **red** |
| incremental | one edited file < 3 s | 217 ms (lexical, 10k-file corpus) | green |
| crash safety | interruption never leaves a half-built index | SIGKILL mid-index -> `verify` ok | green |
| robustness | a parse failure degrades one file, not the run | degraded file counted, run completes | green |
| interfaces | CLI + MCP + library | all three; 4 MCP tools | green |
| privacy | offline, secret-shaped files excluded | 0 secret-shaped files indexed | green |
| stability | versioned JSON, documented exit codes | `schema_version` 5 in every payload; 0/1/2 | green |

Two rows are red, and both are red for a *specific, fixable* reason rather than because the engine is slow:

1. **Embedding throughput.** 355 chunks/s with `bge-small-en-v1.5` on CPU (ONNX). 40k chunks = 113 s. The
   row was written as "10k files cold index < 60 s" without distinguishing the lexical path from the dense
   one — and the difference is three orders of magnitude. Green requires one of: a smaller/quantised
   embedder, batching across cores, or making embeddings lazily built in the background.
2. **Query latency at 1M chunks.** The dense signal is an *exact* sweep (ADR §M3: no ANN index at 1,734
   chunks), so query cost is linear in chunk count: ~35 ms at ~4k chunks projects to ~353 ms at 1M. Green
   requires an ANN index (HNSW/IVF) — the thing M3 deliberately deferred until the data justified it. This
   measurement is that justification.

   **The number is noisy, the conclusion is not.** Four consecutive runs of this benchmark projected 353,
   360, 384 and 519 ms at 1M — query p95 itself moved between 36 and 52 ms, on a machine that was also
   serving a 27B model. The verdict (red) was identical in all four, with a 1.2× spread in the figure. A
   single-run projection quoted to three significant digits would be exactly the kind of precision this
   project spends chapters arguing against.

## Decision

1. §4's acceptance bars are amended from "all green" to:

   > **v1.0 ships when the structural rows are green and the two performance rows are green on the
   > reference hardware or explicitly carried as known limits with their measured numbers.**

   The structural rows (language, multi-repo, incrementality, crash safety, robustness, interfaces,
   privacy, stability, lexical scale) are non-negotiable: they are properties of the design. The two
   performance rows are properties of *the components chosen for v1* (an exact sweep and a CPU embedder),
   and they have a clear upgrade path.

2. Both red rows become **M8 work with a concrete plan**, not a shrug: an ANN index behind
   `vectors.search_vectors` (the interface was written for this), and a batched/quantised embedding pass.

3. The M7 gate is written to encode this: all structural rows must be green, at most two rows may be red,
   and every red row must carry its measured number in the benchmark.

## Consequences

- A reader of `progress.md` sees 9 green, 2 red, and the two reds have numbers — not a table with the hard
  rows deleted.
- The book's chapter 22 is the argument: an acceptance table is only useful if a failing row is *loud*.
  Softening a bar silently is the failure mode; softening it in an ADR, with the measurement that forces
  it, is a decision.
- The lexical path being 100× faster than the dense one is now a documented product fact rather than a
  surprise: `--no-dense` is a legitimate mode for huge repositories, and chapter 8 already priced it.

## Revisit when

- the ANN index lands (M8): re-measure the 1M projection directly rather than by slope;
- embedding throughput improves: re-run the scale row with embeddings and, if it clears 60 s, close the red.

## Evidence

- `benchmarks/2026-11-30-M7-slo.json` (umbrella repository) — every row, every number
- `src/stope/interfaces/cli.py::_bench_slo` — the measurement, including the SIGKILL probe
- ch20 (second language), ch21 (multi-repo), ch22 (the table)
