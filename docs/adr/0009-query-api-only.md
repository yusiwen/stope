# 0009. Match with the Query API, never with a Python node walk

- **Status:** accepted
- **Date:** 2026-02-08 (original decision) · **reconstructed 2026-11-30** (see *Provenance*)
- **Milestone:** M2 (chunking)

> **Provenance.** This ADR was cited for a year before it existed as a file: `src/stope/chunk_ast.py` opens with
> "ADR-0009" and the M2 gate's rationale cites "ADR-0009 rule 1". The decision itself was made and followed from
> the first chunker; only the record was missing. What follows is a reconstruction from the code that obeys it,
> the chapter that argues it (book ch06 §6.1), and the rule as it is stated in both — not a paraphrase of a
> document nobody kept. The reconstruction is dated and marked as such rather than back-dated.

## Context

The chunker needs to find every function, class and module-level gap in a file. tree-sitter exposes two ways to
do that from Python:

1. **Walk the tree** — `for child in node.children`, recursively, testing `node.type` at each step.
2. **Query** — hand a pattern to tree-sitter's query engine, which runs in C and returns *captures*.

Both produce the same spans. They differ by an order of magnitude in cost, and the difference is invisible on a
test corpus: 30 files do not tell you that your indexer takes 40 seconds on a real repository.

## Decision

> Matching is done by tree-sitter's Query API, in C. Python may inspect **captured** nodes only —
> `child_by_field_name`, span positions, and a bounded ancestor chain to build a qualified name. No recursive
> traversal of the tree in Python.

The query is the specification of what a definition is, per language, and lives in the `LanguageProfile`:

```
(function_definition) @def
(class_definition)    @def
```

Consequences that follow from the rule rather than from taste:

1. **Language support is data.** Adding Go meant writing a query and five node sets, not a second traversal
   algorithm (book ch20).
2. **The cost of a language is the cost of its query.** There is no per-language Python loop to re-optimise.
3. **Naming is bounded.** A qualified name (`Session.send`, `Engine.Serve`) comes from a bounded ancestor chain
   over *captured* nodes — the one place Python touches structure, and it stops after a fixed number of hops.

## What the rule is not

It is not "never touch nodes". Nested-definition suppression needs to know whether a captured definition sits
inside another captured definition; that is answered from the capture set and span containment, which is
arithmetic on positions, not a walk.

## Evidence

- `src/stope/chunk_ast.py` — `QUERY` per profile, `QueryCursor`, span arithmetic; no recursive descent
- `eval/coverage.py` — `boundary_integrity` checks the *result* (no overlaps, no holes), which is what makes the
  rule auditable from outside
- M2 benchmark: 36/36 Python files parsed, 0 overlaps, 0 holes; index 2,187 → 1,734 chunks
- book ch06 §6.1 ("tree-sitter, and the rule about walking nodes") and ch20 §20.1

## Consequences

- A language whose constructs cannot be expressed as a query needs a different mechanism, and that is the point
  at which a per-language module earns its keep (book ch20 §20.4 argues this for Rust).
- The rule is cheap to violate silently: one `for child in node.children` in a slow path reintroduces the cost
  without changing a single test outcome. The defence is the profile abstraction — there is nowhere natural to
  put the walk.
