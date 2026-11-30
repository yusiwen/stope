"""Cohen's kappa over two annotators' candidate picks, with the rules that make the number mean something.

The number measures the *rubric*, not the annotators: low agreement means two people read the question or the
candidates differently, and the fix is a sharper question, not "be more careful".

Four rules are enforced here because a kappa computed without them is usually wrong in the flattering direction:

1. **Blanks are excluded, and reported.** A missing answer is `null` on both sides, and a naive implementation
   scores two nulls as a match. Two annotators each skipping half the items would then reach perfect agreement.
2. **`__unknown__` is a real category.** "The answer is not in this list" is a judgement, and disagreement about
   it is the most informative kind: it means the candidate pool, not the annotator, is the problem.
3. **Per-class agreement is reported next to the overall figure.** A pooled 0.7 can hide one candidate id that
   nobody agrees on, and that id is a location two people read differently.
4. **The disagreement list is the deliverable.** Every disagreeing pair is printed with both picks so the
   question or the candidate set can be rewritten; the scalar is a summary of that list, not a result on its own.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

UNKNOWN = "__unknown__"

#: Interpretation ladder for Cohen's kappa (Landis & Koch), named so a report cannot quietly round 0.61 into "good".
LADDER = [
    (0.81, "almost perfect — the question is answerable as written"),
    (0.61, "substantial — usable, with the disagreements listed"),
    (0.41, "moderate — rewrite the questions that disagree before freezing the set"),
    (0.21, "fair — the rubric needs a precedence rule"),
    (-1.0, "poor — the questions are ambiguous, not the annotators careless"),
]


def _pairs(a: dict[str, Any], b: dict[str, Any]) -> tuple[list[tuple[str, Any, Any]], int]:
    """Aligned (id, a_pick, b_pick) for ids answered by both, plus the number skipped as blank."""
    both: list[tuple[str, Any, Any]] = []
    skipped = 0
    for item_id in sorted(set(a) | set(b)):
        left, right = a.get(item_id), b.get(item_id)
        if left is None or right is None:
            skipped += 1
            continue
        both.append((item_id, left, right))
    return both, skipped


def cohens_kappa(pairs: list[tuple[str, Any, Any]]) -> float:
    n = len(pairs)
    if n == 0:
        return float("nan")
    observed = sum(1 for _, left, right in pairs if left == right) / n
    left_counts = Counter(left for _, left, _ in pairs)
    right_counts = Counter(right for _, _, right in pairs)
    expected = sum((left_counts[label] / n) * (right_counts[label] / n) for label in set(left_counts) | set(right_counts))
    if expected >= 1.0:
        # Both annotators used exactly one label each and the same one: agreement is 1 and chance is 1, so the
        # statistic is undefined. Reporting 1.0 would be a fabrication and NaN would look like a bug.
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def verdict(kappa: float) -> str:
    if kappa != kappa:  # NaN
        return "no comparable items — nothing was measured"
    for threshold, text in LADDER:
        if kappa >= threshold:
            return text
    return LADDER[-1][1]


def analyse(packet: dict[str, Any], answers_a: dict[str, Any], answers_b: dict[str, Any]) -> dict[str, Any]:
    kinds = {item["id"]: item.get("kind", "unclassified") for item in packet["items"]}
    pairs, skipped = _pairs(answers_a, answers_b)

    overall = cohens_kappa(pairs)
    by_kind: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[tuple[str, Any, Any]]] = defaultdict(list)
    for pair in pairs:
        grouped[kinds.get(pair[0], "unclassified")].append(pair)
    for kind, rows in sorted(grouped.items()):
        by_kind[kind] = {
            "items": len(rows),
            "kappa": round(cohens_kappa(rows), 4),
            "agreed": sum(1 for _, left, right in rows if left == right),
        }

    disagreements = [
        {"id": item_id, "kind": kinds.get(item_id), "a": left, "b": right}
        for item_id, left, right in pairs
        if left != right
    ]
    unknown_rate_a = sum(1 for _, left, _ in pairs if left == UNKNOWN) / len(pairs) if pairs else 0.0
    unknown_rate_b = sum(1 for _, _, right in pairs if right == UNKNOWN) / len(pairs) if pairs else 0.0
    agreed_unknown = sum(1 for _, left, right in pairs if left == right == UNKNOWN)

    return {
        "items_in_packet": len(packet["items"]),
        "comparable": len(pairs),
        "skipped_blank": skipped,
        "kappa": round(overall, 4),
        "verdict": verdict(overall),
        "agreed": sum(1 for _, left, right in pairs if left == right),
        "by_kind": by_kind,
        "unknown_share_a": round(unknown_rate_a, 3),
        "unknown_share_b": round(unknown_rate_b, 3),
        "agreed_unknown": agreed_unknown,
        "disagreements": disagreements,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="agreement between two annotators")
    parser.add_argument("--packet", required=True)
    parser.add_argument("--a", required=True, help="answers-<label>.json from annotator A")
    parser.add_argument("--b", required=True, help="answers-<label>.json from annotator B")
    parser.add_argument("--out", help="write the full report as json")
    args = parser.parse_args(argv)

    packet = json.loads(Path(args.packet).read_text(encoding="utf-8"))
    a = json.loads(Path(args.a).read_text(encoding="utf-8"))["answers"]
    b = json.loads(Path(args.b).read_text(encoding="utf-8"))["answers"]
    report = analyse(packet, a, b)

    print(f"packet {report['items_in_packet']} items · comparable {report['comparable']} · blank {report['skipped_blank']}")
    print(f"kappa {report['kappa']} — {report['verdict']}")
    print(f"agreed {report['agreed']}/{report['comparable']} · 'not in list' {report['unknown_share_a']:.0%} / {report['unknown_share_b']:.0%}")
    for kind, row in report["by_kind"].items():
        print(f"  {kind:<14} n={row['items']:<3} kappa {row['kappa']:<7} agreed {row['agreed']}")
    if report["disagreements"]:
        print(f"\n{len(report['disagreements'])} disagreement(s) — these are the questions to rewrite:")
        for row in report["disagreements"]:
            print(f"  {row['id']:<6} {row['kind']:<12} A={row['a']}  B={row['b']}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.out}")
    # A round with no comparable items measured nothing; a kappa below 0.41 means the set is not frozen yet.
    return 0 if report["kappa"] == report["kappa"] and report["kappa"] >= 0.41 else 1


if __name__ == "__main__":
    raise SystemExit(main())
