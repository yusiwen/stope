"""The annotation round's own tests: agreement arithmetic and the export gate.

The number this produces is going to be quoted as evidence that the golden set is answerable, so the arithmetic
is tested against a hand-computed table rather than against itself, and the gate is tested as a refusal.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from stope.eval.annotation import kappa as K
from stope.eval.annotation import serve as S


def _packet(n: int) -> dict:
    return {
        "repo": "test",
        "count": n,
        "items": [
            {"id": f"i{index}", "kind": "behavioural" if index % 2 else "symbol", "query": "q", "candidates": []}
            for index in range(n)
        ],
    }


def test_kappa_matches_a_hand_computed_table() -> None:
    # A: X X Y Y / B: X Y Y Y  ->  observed 3/4 = .75
    # P(A=X)=.5 P(A=Y)=.5 ; P(B=X)=.25 P(B=Y)=.75  ->  expected = .125 + .375 = .5
    # kappa = (.75 - .5) / (1 - .5) = .5
    pairs = [("1", "X", "X"), ("2", "X", "Y"), ("3", "Y", "Y"), ("4", "Y", "Y")]
    assert K.cohens_kappa(pairs) == pytest.approx(0.5)


def test_perfect_agreement_is_one() -> None:
    pairs = [(str(i), "a", "a") for i in range(10)]
    assert K.cohens_kappa(pairs) == pytest.approx(1.0)


def test_a_blank_is_not_agreement() -> None:
    # `None` and "absent" are the same thing: an item one side did not answer. Neither may enter the computation —
    # a naive implementation compares None == None, so two annotators each skipping half the set score 1.0.
    a = {"1": "x", "2": "x", "3": None}
    b = {"1": "x", "2": "y"}
    pairs, skipped = K._pairs(a, b)
    assert len(pairs) == 2
    assert skipped == 1
    assert all(left is not None and right is not None for _, left, right in pairs)


def test_unknown_is_a_category_and_the_chance_baseline_is_why_kappa_exists() -> None:
    pairs = [(str(i), K.UNKNOWN, K.UNKNOWN) for i in range(8)] + [("x", "a", "b")]
    raw = 8 / 9
    kappa = K.cohens_kappa(pairs)
    # Raw agreement is 0.889, but both annotators concentrated on one label, so chance agreement is high too and
    # kappa lands near 0.47. This is the statistic doing its job: "we both said 'not in the list'" is weak
    # evidence when one of the two labels holds almost every answer.
    assert kappa < raw
    assert 0.4 < kappa < 0.5


def test_analyse_reports_kinds_and_disagreements() -> None:
    packet = _packet(4)
    a = {"i0": "p", "i1": "p", "i2": "q", "i3": "q"}
    b = {"i0": "p", "i1": "q", "i2": "q", "i3": K.UNKNOWN}
    report = K.analyse(packet, a, b)
    assert report["comparable"] == 4
    assert report["skipped_blank"] == 0
    assert {d["id"] for d in report["disagreements"]} == {"i1", "i3"}
    assert set(report["by_kind"]) == {"behavioural", "symbol"}
    assert report["agreed"] == 2
    assert "kappa" in report and isinstance(report["verdict"], str)


def test_verdict_ladder_names_the_failure_mode() -> None:
    assert "almost perfect" in K.verdict(0.85)
    assert "rewrite" in K.verdict(0.5)
    assert "poor" in K.verdict(0.0)


# ── the server and its export gate ────────────────────────────────────────────────────────────────
@pytest.fixture()
def live(tmp_path: Path):
    packet = _packet(3)
    packet_path = tmp_path / "packet.json"
    packet_path.write_text(json.dumps(packet), encoding="utf-8")
    state = tmp_path / "state"
    tokens_path = state / "tokens.json"

    S.Handler.packet = packet
    S.Handler.tokens = S.load_tokens(tokens_path, count=2)
    S.Handler.state = state
    state.mkdir(parents=True, exist_ok=True)

    server = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    token = next(iter(S.Handler.tokens))
    try:
        yield f"http://{host}:{port}", token, S.Handler.tokens
    finally:
        server.shutdown()
        server.server_close()


def _get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_page_renders_with_the_packet_but_without_truth(live) -> None:
    base, token, _ = live
    status, body = _get(f"{base}/{token}/")
    assert status == 200
    text = body.decode()
    assert '"items"' in text  # packet injected
    assert "expected" not in text  # no ground truth anywhere in the page
    assert "__unknown__" in text


def test_unknown_token_is_refused(live) -> None:
    base, _, _ = live
    status, _ = _get(f"{base}/not-a-token/")
    assert status == 404


def test_export_is_blocked_while_any_item_is_unanswered(live) -> None:
    base, token, _ = live
    status, body = _get(f"{base}/api/export/{token}")
    assert status == 409
    assert b"unanswered" in body


def test_export_succeeds_once_every_item_is_answered(live) -> None:
    base, token, _ = live
    payload = json.dumps({"by_id": {"i0": "p", "i1": K.UNKNOWN, "i2": "q"}}).encode()
    request = urllib.request.Request(
        f"{base}/api/answers/{token}", data=payload, headers={"content-type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        assert response.status == 200
    status, body = _get(f"{base}/api/export/{token}")
    assert status == 200
    exported = json.loads(body)
    assert exported["answers"]["i1"] == K.UNKNOWN
    assert len(exported["answers"]) == 3


def test_tokens_are_reused_across_restarts(tmp_path: Path) -> None:
    path = tmp_path / "tokens.json"
    first = S.load_tokens(path, count=2)
    second = S.load_tokens(path, count=2)
    # A link already distributed must keep working: minting fresh tokens per start strands every open round.
    assert first == second
    assert path.stat().st_mode & 0o777 == 0o600
