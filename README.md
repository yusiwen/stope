# stope

An offline, incremental **code retrieval engine**. One SQLite file, one command, no service, no
network.

`stope` indexes a repository into chunks that map back to `file:line`, retrieves them with BM25 over
FTS5 or dense embeddings, fuses the two signals, and reorders the top of the list with a structural
reranker. It exists so that an agent — or a person — can find the right code without reading the whole
tree.

The design decisions, the failures and the measurements behind each step are documented in the
companion book, *Search over Source*.

## Status

**v0.9.0 (M9 — approximate retrieval; all nine charter milestones closed).** Working today:

- `stope index <repo>` — scan, filter (binaries, secrets, vendored trees), chunk, store in SQLite
- `stope find "<query>"` — lexical, dense or fused retrieval (`--signal bm25|dense|fused`),
  `--explain` shows the evidence behind each rank
- `stope ann --build` — build the HNSW sidecar `find --ann` queries; opt-in, the exact sweep is the
  default
- `stope doctor` — measures **this** machine and **this** index against the charter's acceptance bars:
  query latency (p50/p95 over sampled queries), embedding throughput on the index's own chunks, dense
  coverage with an ETA, disk cost, and the environment (sqlite/FTS5, model, cache). Refuses to quote a
  recorded benchmark, and says when a row is within noise of its bar
- `stope embed` — embeds the chunks that have no vector yet, in committed batches, resumable
- `stope stat` — parse coverage per language plus integrity checks
- `stope verify` — read-only integrity check (orphan chunks, FTS divergence, duplicate ordinals)
- `stope eval --golden …` — symbol-level scoring (`hit@1`, `hit@5`, `MRR`) with an optional
  ripgrep baseline for comparison
- `stope bench --milestone …` — emits the benchmark JSON a milestone gate consumes
- `stope incremental` — property test: incremental index must equal a full rebuild

Also: `stope mcp` serves the index over MCP (stdio JSON-RPC) with four tools — `find`, `stat`, `verify`,
`index` — so an agent can search, check coverage, check integrity and re-index; `stope workflow` runs the
locate→edit→test loop against a sandbox copy. `stope find ... --rerank structural|ce` reorders the top of
the list with a second stage
(`--explain` shows every feature's contribution); `stope eval --curve` sweeps the fusion weight, `stope bench` emits the milestone benchmark, and
`stope incremental` proves incremental indexing equals a full rebuild — content *and* vectors.

Measured on `psf/requests` (32 symbol-level queries): BM25 hit@5 0.500, dense 0.812, fused 0.844
(`α=0.6`) at p95 48 ms in-process.

Second stage (`--rerank structural`): hit@5 0.844 -> 0.938 and MRR 0.531 -> 0.740, for no extra latency
(30 ms/query against 34). Six features with a fixed prior and one measured strength; `--explain` prints
each feature's contribution. The stage-1 floor keeps the first stage's top three inside the top five and
is worth one question of hit@5 at that strength. A cross-encoder (`--rerank ce`) was measured too: hit@5
0.688 at 1172 ms per query — worse on both axes, because ms-marco is trained on web passages. See
`docs/adr/0012`.

Incremental cost of a one-line edit: **25 of 409 chunks re-embedded** (ratio 0.0611) at 62.6 ms mean,
against 1.0 and 525.7 ms when file granularity is forced with `--reuse file`. A pure line shift embeds
nothing.

Note for interactive use: a one-shot CLI call with a dense signal also pays ~285 ms to load the
embedding model. `--signal bm25` avoids it entirely; `stope mcp` avoids it by staying up, and is the
real fix (see below).

Model weights are cached at `$STOPE_MODEL_CACHE`, else `$XDG_CACHE_HOME/stope/models`, else
`~/.cache/stope/models` (~65 MB for `bge-small-en-v1.5`). The path is explicit because fastembed
defaults to `TMPDIR`, and a cache under a pruned scratch directory turns "download once" into
"download every few days".

Measured (M6): a resident MCP server answers in 25.4 ms p95 where a one-shot CLI call costs 397.6 ms —
the 285 ms model load disappears when the process stays up. The scripted workflow locates the target
symbol at rank 1, edits it and passes its own tests in one pass.

A second language and many repositories (M7): `--repo` scopes a query, hits name their repository, and a Go
file is chunked through the same profile mechanism as Python — `stope index gin --repo gin` next to
`stope index requests --repo requests` puts both in one SQLite file (4,046 chunks, 213 files). Go retrieval on
a ten-row golden set: hit@5 1.000 / MRR 0.950. On the two-repo index the Python set scores 0.9062 filtered
against 0.8438 unfiltered.

Dense indexing is deferred by default: `stope index` writes chunks in milliseconds and leaves vectors
pending (`--dense now` blocks until every chunk has one), `stope embed` finishes them in resumable
batches, and `find --signal fused` on a partly embedded index reports exactly how much of the dense
signal it has. Measured on this CPU: lexical 119 files in 118 ms, the same corpus embedded at ~15k
characters/s — over two hours for a 10k-file repository. That gap (G1) is still open, and the answer
was to stop blocking on it, not to quantise the model: quantising would change the vectors and move
every ranking above.

Approximate retrieval is opt-in. `stope ann --build` writes an HNSW sidecar and `find --ann` queries
it; the default stays the exact sweep, which at these sizes is both faster and more accurate. The
graph pays off past tens of thousands of chunks.

## Why the incremental decision is per chunk

Identity is `(path, content hash, symbol)` — content plus the fields that appear in the embedded text.
Position is deliberately excluded: an insertion at the top of a file shifts every span below it, so a
positional identity would invalidate the whole file on the most common edit there is. See
`docs/adr/0011-chunk-identity.md`.

## Install

Not on PyPI yet — `uv tool install stope` fails, because there is no such package there. Install from the
repository:

```bash
uv tool install --from git+https://github.com/yusiwen/stope stope
stope --version       # 0.9.0 (index schema 5)
```

From a checkout (for development):

```bash
uv sync
uv run stope --help
```

`stope index` needs nothing else; the first `find` downloads the embedding model (453 MB) into
`~/.cache/stope/models`. `--dense defer` is the default, so the lexical index is searchable before the
vectors exist — `stope embed` fills them in later.

## Use

```bash
# index a repository (the index lives in ~/.cache/stope by default, not in your tree)
stope index ~/code/requests

# ask a question about it
stope find "where does the session retry on connection errors" -k 5 --explain

# is the index healthy, and what did the scanner skip?
stope stat

# score a golden set, with the ripgrep baseline beside it
stope eval --golden eval/golden/requests.jsonl --root ~/code/requests --rg
```

Chunk shape, at M1:

```
$ stope find "send the prepared request" -k 3
3 hit(s) for 'send the prepared request' in 1.8 ms
   1. requests/sessions.py:675-742  score=6.4821  [send]
   2. requests/adapters.py:317-395  score=4.9110  [send]
   3. requests/models.py:317-368    score=3.2204  [prepare]
```

## What it does not do

| Limitation | Why it stands |
|---|---|
| Renaming a symbol or moving a file still re-embeds (both are in the embedded text) | by design; see ADR-0011 |
| Dense retrieval needs 45 s to index and ~40 ms per query | accepted at M3; deferred by default, not removed |
| Approximate search is opt-in (`find --ann` over a built sidecar); the default is the exact sweep | M9: at these sizes the graph is slower and less accurate |
| CJK text is one token per run (FTS5 `unicode61`): no word-level match | a tokeniser property; `src/stope/search.py` |

## Layout

```
src/stope/
  models.py        Chunk / Symbol / Hit — the shared data model and JSON contract
  scan.py          which files are worth indexing, and why the rest are not
  chunk_ast.py     tree-sitter chunking (Query API only; no Python node walks)
  chunk.py         paragraph-window chunker, the fallback for prose
  embed.py         embedding backends (fastembed; hashing for offline tests)
  vectors.py       vector storage + exact cosine search
  ann.py           the opt-in HNSW sidecar, with its own recall measurement
  index.py         SQLite schema, incremental update, integrity checks
  search.py        bm25 | dense | fused retrieval, plus the two-stage plumbing
  rerank.py        second stage: structural features (one tuned strength) and a cross-encoder
  doctor.py        `stope doctor`: this machine and this index against the acceptance bars
  mcp_server.py    MCP over stdio: initialize / tools/list / tools/call, four tools
  mcp_client.py    in-process and subprocess clients (the subprocess one is what proves the transport)
  workflow.py      the friction test: locate, edit, pass tests — scripted or model-driven policy
  eval/            golden set, coverage, boundary integrity, incremental equivalence
  interfaces/      cli — every subcommand listed above, `mcp` and `workflow` included
docs/adr/          architecture decision records
```

## License

Apache-2.0. See `LICENSE`.
