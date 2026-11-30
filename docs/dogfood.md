# Dogfooding log — the v1.0 clock

`CHARTER.md` §1 says v1.0 is done when **both** of these hold:

1. the author uses it instead of `grep`/IDE global search on real work for two consecutive weeks without
   falling back;
2. a stranger installs it from the README and gets a working index within ten minutes.

Criterion 2 is testable in an afternoon and was measured at M8 (install, index, first result — all in
seconds). Criterion 1 cannot be tested, only *lived*: it needs a calendar, and it started on 2026-11-30. This
file exists so that the claim has a record instead of a memory.

## Rules for this log

- **One row per day**, including days the answer is "did not use it". A gap in the log is not a neutral fact;
  it is a day of not dogfooding, and the two-week counter restarts at the first gap after a genuine fallback.
- **Falling back is recorded, not hidden.** `grep` wins for exact strings and that is expected — the counter
  restarts only when the fallback is a *search for behaviour* ("where does redirect handling live"), which is
  the thing this engine claims to be better at. Say which kind it was.
- **Real tasks only.** No manufactured queries to make the log look busy.
- **The first row is a defect list, not a success.** Whatever breaks on day one is the most valuable output of
  the whole exercise.

## The log

| Day | Date | Task (real work) | Used stope? | Fell back to | What broke / what was missing |
|---|---|---|---|---|---|
| 0 | 2026-11-30 | Setup: README install path re-tested from a pristine environment | n/a | n/a | **Three defects, all fixed today.** (1) README said `uv tool install stope`; the package is not on PyPI, so the documented path fails. (2) `pyproject.toml` reported 0.7.0 while tags said v0.9.0, so an install from git printed the wrong version. (3) `stope find` against a missing index raised `sqlite3.OperationalError: no such table: repos` — a traceback as a stranger's first experience. All three are the same species: a record asserting something the tool does not do. |

## Open questions this log is meant to answer

- Does `find` actually beat IDE search for *behavioural* questions, or does it only look good on the golden
  set's 32 questions? (This is the dogfooding question that measurement cannot answer.)
- Which signal gets used in practice — bare `find`, `--signal fused`, `--rerank structural`? If the author
  always types the same three flags, one of them should be the default.
- How often is the answer "not in the index" because the repo was not indexed, i.e. is `stope index` cheap
  enough to run by habit?
- Does the MCP surface get used at all, or is the CLI sufficient for a human? M6 measured the MCP speedup for
  an *agent*; this log is the only evidence about a person.
