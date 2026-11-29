"""Second-stage reranking: reorder the top of the list with information the first stage threw away.

The fusion stage bought hit@5 0.844 by giving up the top slot (MRR 0.531 against dense's 0.630). That is
not a defect to fix in the fusion — it is what rank fusion does. It optimises for *agreement* between two
rankers, and agreement is a poor proxy for "this is the function you meant". Closing that gap needs a
stage that looks at the *query and the candidate together*, which is what this module is.

Two implementations, deliberately:

* `StructuralReranker` — features you can explain to a person (does the query name the symbol? does it
  name a path segment? is this a definition or a doc?), combined by weights tuned on the tune split. Costs
  microseconds and no download.
* `CrossEncoderReranker` — a real cross-encoder (`ms-marco-MiniLM-L-6-v2`, 80 MB ONNX) that reads query
  and chunk together. Costs milliseconds per candidate, and that cost is measured, not hidden.

Both speak the same `Reranker` protocol, so the milestone compares them on the same footing instead of
arguing about which one "feels" better.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from typing import Any, Protocol, Sequence

from .models import Hit

DEFAULT_CE_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

#: Domain words that say nothing about *where* code lives. A query containing them is prose, and a doc
#: chunk is a perfectly good answer for it — so the doc penalty must not fire.
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*")
#: Test code answers "how is it used", not "where is it defined". A query that names a symbol is asking
#: for the definition, so a test path is a strong negative — and without this feature the reranker cannot
#: tell a test called `test_should_strip_auth` from the function it tests: both match the name equally.
_TEST_PATH = re.compile(
    r"(^|/)(tests?|testing|specs?)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$"
)
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

DOC_LANGUAGES = frozenset({"markdown", "text", "restructuredtext", "rst"})

#: The shape of the structural bonus — a **prior**, not a measurement. Six weights and twenty-six tune
#: rows is an overfitting machine: an early version of this file tuned all six independently and picked a
#: weight vector that lost eleven MRR points on the holdout. The shape below says only what is obvious
#: about code (naming the symbol matters most, prose answering an identifier query is wrong), and exactly
#: one scalar — ``STRUCTURAL_STRENGTH`` — is measured, on the tune split, by
#: `scripts/tune_rerank_weights.py`.
STRUCTURAL_PRIOR: dict[str, float] = {
    "symbol": 1.0,
    "definition": 0.25,
    "path": 0.2,
    "test_path": -0.6,
    "doc": -0.3,
    "length": -0.1,
}

#: Multiplier on the bonus. ``stage`` (the reciprocal-rank term) is fixed at 1.0 so the reranker can never
#: degenerate into "ignore the first stage and sort by name" — which is what an untuned coordinate ascent
#: does the moment hit@5 is coarse enough to hide the damage.
STRUCTURAL_STRENGTH = 2.0

#: Effective weights, kept for reporting and for callers that want to override the whole thing.
STRUCTURAL_WEIGHTS: dict[str, float] = {"stage": 1.0, **STRUCTURAL_PRIOR}


def _split_identifier(token: str) -> list[str]:
    """`should_strip_auth` / `shouldStripAuth` -> ['should','strip','auth'] (lowercased)."""
    parts: list[str] = []
    for piece in token.split("_"):
        parts.extend(_CAMEL.findall(piece) or [piece])
    return [p.lower() for p in parts if p]


def query_tokens(query: str) -> list[str]:
    """Identifier-aware tokens, deduplicated, order preserved."""
    seen: dict[str, None] = {}
    for match in _IDENT.findall(query):
        for part in _split_identifier(match):
            seen.setdefault(part, None)
        seen.setdefault(match.lower(), None)
    return list(seen)


@dataclass(slots=True)
class Candidate:
    """A stage-1 hit plus the text and metadata a reranker needs."""

    hit: Hit
    text: str
    language: str
    symbol_kind: str

    @property
    def path_tokens(self) -> set[str]:
        tokens: set[str] = set()
        for part in re.split(r"[/._\-]", self.hit.path):
            tokens.update(_split_identifier(part))
        return tokens


class Reranker(Protocol):
    """Reorder candidates. Implementations must be deterministic for a fixed input."""

    name: str

    def rerank(self, query: str, candidates: Sequence[Candidate]) -> list[Hit]: ...


class NullReranker:
    """The control: stage 1's order, unchanged. Kept so "no rerank" is a measured condition."""

    name = "none"

    def rerank(self, query: str, candidates: Sequence[Candidate]) -> list[Hit]:
        return [
            replace(c.hit, explain={**c.hit.explain, "rerank": {"stage": "none"}}) for c in candidates
        ]


class StructuralReranker:
    """A linear model over features that are cheap, explainable and code-specific.

    Every feature answers a question a person would ask about a search result, and every contribution is
    written into ``hit.explain["rerank"]`` so a ranking can be audited rather than trusted.
    """

    name = "structural"

    def __init__(self, weights: dict[str, float] | None = None, strength: float | None = None) -> None:
        if weights is not None:
            self.weights = dict(weights)
        else:
            scale = STRUCTURAL_STRENGTH if strength is None else strength
            self.weights = {"stage": 1.0, **{k: v * scale for k, v in STRUCTURAL_PRIOR.items()}}

    def features(self, query: str, candidate: Candidate, stage_rank: int) -> dict[str, float]:
        q_tokens = set(query_tokens(query))
        symbol_tokens: set[str] = set()
        if candidate.hit.symbol:
            for part in re.split(r"[._]", candidate.hit.symbol):
                symbol_tokens.update(_split_identifier(part))
        symbol_hit = len(q_tokens & symbol_tokens) / len(q_tokens) if (q_tokens and symbol_tokens) else 0.0
        path_hit = len(q_tokens & candidate.path_tokens) / len(q_tokens) if q_tokens else 0.0

        # "doc" fires only when the query is identifier-shaped: a query that names a symbol has no
        # business answering with a paragraph of prose, but a natural-language question may.
        identifier_query = any("_" in t or any(c.isupper() for c in t) for t in _IDENT.findall(query))
        is_doc = 1.0 if candidate.language in DOC_LANGUAGES and identifier_query else 0.0

        return {
            "stage": 1.0 / (1.0 + stage_rank),
            "symbol": symbol_hit,
            "path": path_hit,
            "definition": 1.0 if candidate.symbol_kind in {"function", "class"} else 0.0,
            "test_path": 1.0 if _TEST_PATH.search(candidate.hit.path) else 0.0,
            "doc": is_doc,
            "length": min(len(candidate.text) / 1200.0, 1.0),
        }

    def rerank(self, query: str, candidates: Sequence[Candidate]) -> list[Hit]:
        scored: list[tuple[float, dict[str, float], Candidate]] = []
        for stage_rank, candidate in enumerate(candidates):
            features = self.features(query, candidate, stage_rank)
            score = sum(self.weights.get(name, 0.0) * value for name, value in features.items())
            scored.append((score, features, candidate))
        scored.sort(key=lambda item: -item[0])

        hits: list[Hit] = []
        for score, features, candidate in scored:
            contributions = {
                name: round(self.weights.get(name, 0.0) * value, 4) for name, value in features.items()
            }
            hits.append(
                replace(
                    candidate.hit,
                    score=round(score, 6),
                    source=f"{candidate.hit.source}+{self.name}",
                    explain={
                        **candidate.hit.explain,
                        "rerank": {"stage": self.name, "score": round(score, 6), "contributions": contributions},
                    },
                )
            )
        return hits


class CrossEncoderReranker:
    """A real cross-encoder: query and chunk are read together, one forward pass per candidate."""

    name = "ce"

    def __init__(self, model_name: str | None = None, cache_dir: str | None = None, batch: int = 16) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # lazily: tests must not need it

        from .embed import default_model_cache

        self.model_name = model_name or os.environ.get("STOPE_RERANK_MODEL") or DEFAULT_CE_MODEL
        self.batch = batch
        self._model = TextCrossEncoder(
            model_name=self.model_name, cache_dir=cache_dir or str(default_model_cache())
        )

    def rerank(self, query: str, candidates: Sequence[Candidate]) -> list[Hit]:
        if not candidates:
            return []
        documents = [candidate.text for candidate in candidates]
        scores = [float(s) for s in self._model.rerank(query, documents, batch_size=self.batch)]
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])

        hits: list[Hit] = []
        for position in order:
            candidate = candidates[position]
            hits.append(
                replace(
                    candidate.hit,
                    score=round(scores[position], 6),
                    source=f"{candidate.hit.source}+{self.name}",
                    explain={
                        **candidate.hit.explain,
                        "rerank": {
                            "stage": self.name,
                            "score": round(scores[position], 6),
                            "model": self.model_name,
                            "stage1_rank": position,
                        },
                    },
                )
            )
        return hits


def apply_stage1_floor(
    ordered: Sequence[Hit], stage1_ids: Sequence[int], *, keep: int = 3, within: int = 5
) -> list[Hit]:
    """Guarantee the first stage's best candidates stay inside the first ``within`` results.

    A reranker is allowed to decide what comes first; it is not allowed to *bury* what the first stage
    already got right. That happens for a specific reason: a chunk can be the answer without naming the
    symbol, and any reranker that rewards name matching will demote it.

    The floor is a window swap rather than an insertion: a protected chunk that fell outside the window
    exchanges places with the lowest-ranked *unprotected* chunk still inside it. Inserting instead of
    swapping would push the window's own members out one by one and defeat the purpose.

    This is a constraint, not a weight: weights trade off against each other and can be tuned into a
    regression, whereas a constraint cannot. With ``keep == within`` the set of results is frozen and
    ``hit@5`` becomes invariant by construction.
    """
    protected = list(dict.fromkeys(stage1_ids[:keep]))
    if not protected:
        return list(ordered)
    protected_set = set(protected)
    within = max(0, min(within, len(ordered)))

    window = list(ordered[:within])
    rest = list(ordered[within:])

    for chunk_id in protected:
        if any(hit.chunk_id == chunk_id for hit in window):
            continue
        index = next((i for i, hit in enumerate(rest) if hit.chunk_id == chunk_id), None)
        if index is None:  # not in this result set at all
            continue
        window.append(rest.pop(index))
        # evict the last unprotected member so the window keeps its size and its incumbent order
        for position in range(len(window) - 1, -1, -1):
            if window[position].chunk_id not in protected_set:
                rest.insert(0, window.pop(position))
                break
    return window + rest


def choose_strength(points: Sequence[tuple[float, dict[str, float]]]) -> float:
    """Pick the bonus strength: best hit@5 plateau first, best MRR inside it, smaller strength last.

    The rule is the same one M3 used for the fusion weight, with the roles of the metrics stated
    explicitly: **hit@5 is a constraint, MRR is the objective.** Optimising MRR alone walks off the hit@5
    plateau (measured: strength 2.0 gives the best tune MRR and hit@5 0.760), which is the trade this
    milestone exists to *avoid*, not to make.

    Lives in the package rather than the tuning script so the rule can be tested without a corpus.
    """
    if not points:
        raise ValueError("no candidate strengths")
    best_hit5 = max(point["hit_at_5"] for _strength, point in points)
    plateau = [(strength, point) for strength, point in points if point["hit_at_5"] == best_hit5]
    best_mrr = max(point["mrr"] for _strength, point in plateau)
    inside = [strength for strength, point in plateau if point["mrr"] == best_mrr]
    return min(inside)


def get_reranker(kind: str | None = None, **kwargs: Any) -> Reranker:
    """Resolve a reranker by name. ``None`` and ``"none"`` mean "keep stage 1's order"."""
    resolved = (kind or os.environ.get("STOPE_RERANK", "none")).lower()
    if resolved in {"", "none", "null"}:
        return NullReranker()
    if resolved == "structural":
        return StructuralReranker(**kwargs)
    if resolved in {"ce", "cross-encoder", "crossencoder"}:
        return CrossEncoderReranker(**kwargs)
    raise ValueError(f"unknown reranker {kind!r}; expected one of 'none', 'structural', 'ce'")


RERANKERS = ("none", "structural", "ce")
