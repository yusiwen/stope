# 0011. Chunk identity is content plus symbol

- **Status:** accepted
- **Date:** 2026-11-29
- **Charter:** §6 (M4 row)

## Context

M1–M3 decided incrementality at file granularity: a changed file's hash meant every chunk of it was
dropped and re-embedded. On `psf/requests` that is 73 chunks and roughly 700 ms to change one function
body in `models.py`.

The question M4 had to answer first is not "how do we go faster" but **"what makes two chunks the same
chunk?"** Three candidates were considered:

| identity | survives an edit above it | survives a symbol rename | distinguishes duplicate bodies |
|---|---|---|---|
| `(path, ord)` | no | yes | yes |
| `(path, body sha256)` | yes | yes | **no** |
| `(path, body sha256, symbol)` | yes | **no** | yes |

## Decision

`(path, body sha256, symbol)` — content plus the fields that participate in the chunk's *meaning*.

- **`path`** because the path is part of the embedded text (`embedding_text`), so a moved file must not
  inherit vectors that describe another location.
- **`body sha256`** because position is exactly what an edit destroys; content is what survives.
  Equality of the digest implies equality of the text, so a matched chunk needs no re-write beyond its
  span.
- **`symbol`** because it is also in the embedded text. Reusing a vector across a rename would keep an
  embedding describing the old name — cheaper and silently wrong.

Duplicate bodies (two identical one-line functions) are matched in document order, not as a set, so
repeated runs against unchanged content are stable rather than shuffling ids.

Reused chunks keep their row id, their FTS row and their vector; only `ord`, `start_line`, `end_line` and
`symbol_kind` are updated. `ord` has no uniqueness constraint, so a transaction may pass through a
transient collision as long as it commits clean — `verify()` asserts `duplicate_ord == 0`.

## Consequences

- A one-line edit re-embeds one chunk: measured re-embedding ratio 0.0611 against 1.0 for file
  granularity, 16.4x fewer embeddings (M4 benchmark).
- A pure line shift re-embeds nothing, which is the strongest available evidence that the identity is
  right: spans changed, content did not.
- The costs that remain are *intentional* and are listed in chapter 13: rename a symbol (1 chunk), move a
  file (whole file), change `max_chars` (whole index), grow a chunk past `max_chars` (the split pieces are
  new).
- The incremental contract now covers three tables, not one. Content equivalence was extended to vector
  equivalence (`max |Δ| ≤ 1e-4`), and the property test runs in CI against a deterministic hashing
  backend so it is a gate rather than an occasional experiment.

## Rejected

- **Positional identity** — invalidates everything below any edit; the worst possible property for the
  case that happens constantly.
- **Content hash alone** — collides on duplicates, and would let a renamed function silently inherit the
  old identity's vector, which is a correctness bug dressed as an optimisation.
- **Per-token reuse** — requires a model with incremental state; a different architecture, and one whose
  failures are invisible. Documented in chapter 13 as future work, not as a shortcut.

## Evidence

- `benchmarks/2026-11-29-M4-reuse.json` (umbrella repository)
- `tests/test_reuse.py` — 10 tests, including "a pure line shift embeds nothing" and "a moved chunk keeps
  its row id"
- `src/stope/eval/incremental.py` — `reuse_bench`, `vector_fingerprints`, `compare_vectors`
