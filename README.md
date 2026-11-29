# stope

An offline, incremental **code retrieval engine**. One SQLite file, one command, no service, no
network.

`stope` indexes a repository into chunks that map back to `file:line`, retrieves them with BM25 over
FTS5, and is being extended toward fused lexical + structural + semantic retrieval. It exists so that
an agent — or a person — can find the right code without reading the whole tree.

The design decisions, the failures and the measurements behind each step are documented in the
companion book, *Search over Source*.

## Status

**M1 (baseline retrieval).** Working today:

- `stope index <repo>` — scan, filter (binaries, secrets, vendored trees), chunk, store in SQLite
- `stope find "<query>"` — BM25 retrieval, `--explain` shows matched terms and score margin
- `stope stat` — parse coverage per language plus integrity checks
- `stope verify` — read-only integrity check (orphan chunks, FTS divergence, duplicate ordinals)
- `stope eval --golden …` — symbol-level scoring (`hit@1`, `hit@5`, `MRR`) with an optional
  ripgrep baseline for comparison
- `stope bench --milestone …` — emits the benchmark JSON a milestone gate consumes
- `stope incremental` — property test: incremental index must equal a full rebuild

Not yet: tree-sitter chunking (M2), dense retrieval and fusion (M3), reranking (M5), MCP server (M6),
a second language (M7).

## Install

```bash
uv tool install stope        # or: uvx stope --help
```

From a checkout:

```bash
uv sync
uv run stope --help
```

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

## What it does not do (yet)

| Limitation | Lands at |
|---|---|
| Paragraph-window chunking: a function can be split across two chunks | M2 (tree-sitter) |
| BM25 only — identifier matching, no semantic recall | M3 (dense + fusion) |
| No reranking; ranking is whatever BM25 says | M5 |
| CJK text is one token per run (FTS5 `unicode61`): no word-level match | recorded in every benchmark, revisit at M3 |
| Per-file incrementality: one edited line re-chunks the file | M4 (chunk-level lineage) |
| Single repository | M7 |

## Layout

```
src/stope/
  models.py        Chunk / Symbol / Hit — the shared data model and JSON contract
  scan.py          which files are worth indexing, and why the rest are not
  chunk.py         chunking (M1 baseline)
  index.py         SQLite schema, incremental update, integrity checks
  search.py        BM25 retrieval
  eval/            the three instruments: golden set, coverage, incremental equivalence
  interfaces/      cli (mcp and api arrive later)
```

## License

Apache-2.0. See `LICENSE`.
