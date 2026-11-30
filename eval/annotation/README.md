# The annotation round

The golden set decides every quality number in the book: `hit@5`, `MRR`, every ranking comparison in chapters
8–22. It has 42 questions, and a set that small cannot distinguish a two-point difference from noise — worse, if
two people read a question differently, the number measures the disagreement rather than the engine.

This round exists to answer one question: **can two annotators apply this question set to the same items and
land on the same answer?** Everything here is scaffolding for that number. It is not a dataset-building exercise.

## What is being judged

100 questions across two repositories (80 `requests`, 20 `gin`), stratified by the kind of question:

| kind | what it looks like | why it is separate |
|---|---|---|
| `behavioural` | "where does a session actually put the request on the wire" | what a person actually asks; intent, not vocabulary |
| `symbol` | `Session.send`, `morsel_to_cookie` | the lexical path's easy case — a control |
| `error` | "when is `TooManyRedirects` raised" | failure paths are where retrieval quietly misses |
| `crosscut` | "where are both the request side and the response side of cookies handled" | two locations must both be plausible; tests whether the question has one answer |

For each item the page shows **6–12 candidate locations** and asks which one answers the question, or
`not in this list`.

The candidate pool is the union of the engine's fused top-6, ripgrep's first hits, and locations proposed while
writing the questions. It is deliberately **not** the engine's own top-k: a set whose candidates all come from the
ranker can never contain an answer the ranker missed, and agreement on it would say nothing about recall.

## Rules

- **Blind by construction.** The page carries the packet (no scores, no ranks, no ground truth) and only your own
  answers. There is no route that lists another annotator's work.
- **`not in this list` is a decision**, not a skip. It is recorded as `__unknown__` and it is the most informative
  answer in the round: disagreement about it means the *candidate pool* is wrong, not the annotator.
- **No item may be left blank.** The export refuses until every item has an answer, because a blank compares as
  agreement in a naive kappa (two annotators each skipping half the set would score 1.0).
- **Answer the question as written.** If two candidates both fit, pick the one the wording points at, and note the
  ambiguity in `notes` — the wording is what gets rewritten, not the pick.
- **Do not consult the engine.** Running `stope find` on an item and picking its top hit turns the round into a
  test of agreement with the engine, which is the exact thing the ground truth is meant to arbitrate.

## Running it

```bash
# build the packets from the question files (once per corpus change)
uv run python -m stope.eval.annotation.build_packet \
  --db /tmp/multi.db --repo requests --root ~/.cache/stope/corpora/requests \
  --questions eval/golden/requests-v2.questions.jsonl --out eval/annotation/packet-requests.json

uv run python -m stope.eval.annotation.build_packet \
  --db /tmp/multi.db --repo gin --root ~/.cache/stope/corpora/gin \
  --questions eval/golden/gin-v2.questions.jsonl --out eval/annotation/packet-gin.json

# merge, then serve
uv run python -m stope.eval.annotation.serve \
  --packet eval/annotation/packet-all.json --state eval/annotation/state --port 8791
```

The server prints one link per annotator and stores answers under `eval/annotation/state/answers/<token>.json`
(`0600`, gitignored). Tokens live in `eval/annotation/state/tokens.json` and are **reused across restarts**, so a
link already sent keeps working.

## Computing agreement

```bash
uv run python -m stope.eval.annotation.kappa \
  --packet eval/annotation/packet-all.json \
  --a answers-A.json --b answers-B.json --out eval/annotation/round-1.json
```

Cohen's kappa over candidate ids, blanks excluded and counted, `__unknown__` treated as a category, per-kind
agreement reported beside the pooled figure, and **the disagreement list printed** — that list is the deliverable.
A pooled 0.7 can hide one candidate that nobody reads the same way, and that candidate is where the question gets
rewritten.

Thresholds (`scripts`-enforced): below 0.41 the round exits non-zero; 0.61+ is usable with the disagreements
documented; 0.81+ means the question is answerable as written.

## Disclosed limitation

Annotator A in round 1 is the agent that wrote the questions. That is a useful rater — it knows the intent — but
it is **not** an independent one, so the kappa is a *lower bound on question clarity*, not evidence that another
human would agree. The round's report says so next to the number, and the fix (a second human rater) is recorded
as an open gap rather than papered over with the number the pair produces.
