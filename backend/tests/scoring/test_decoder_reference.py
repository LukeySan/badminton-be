"""The decoder port reproduces research's decoded results on the 4 labeled matches.

The fixtures (tests/fixtures/score_reference/<match>.json) come from research:
    python score_detected.py matches_fast.json --fix match5:15=near \\
        --export-reference <folder>
per match: each chapter's evidence (as the worker stores it), and at each of experiment
10's question stages (no answers, after round 1, after round 2, every answer correct)
the decoder's inputs and research's Viterbi path, posteriors and games.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from app.scoring import inputs
from app.scoring.decoder import (
    DecodedRally,
    DecoderRally,
    MaybeState,
    Start,
    Step,
    path_end_changes,
    path_games,
    posteriors,
    posteriors_full,
    viterbi,
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "score_reference"
MATCHES = sorted(p.stem for p in FIXTURES.glob("*.json"))


def load(name: str) -> dict[str, Any]:
    with open(FIXTURES / f"{name}.json") as fh:
        data: dict[str, Any] = json.load(fh)
    return data


def as_input(e: dict[str, Any]) -> DecoderRally:
    """Research's input dict (serve keys written as "near|R")."""
    out: dict[str, Any] = dict(e)
    if e["serve"] is not None:
        out["serve"] = {tuple(k.split("|")): p for k, p in e["serve"].items()}
    return out  # type: ignore[return-value]


def state(s: MaybeState) -> list[Any]:
    """Research's state: without a_far (research always switched ends, which the
    decoder's default switch_prior=1 does too)."""
    return ["done"] if s is None else list(s[:5])


def step_json(d: Step | None) -> dict[str, Any] | None:
    if d is None:
        return None
    return {
        "state": state(d.state),
        "winner": d.winner,
        "side": d.side,
        "serve": None if d.serve is None else list(d.serve),
    }


def path_json(path: list[DecodedRally]) -> list[dict[str, Any]]:
    return [{**(step_json(d) or {}), "hidden": step_json(d.hidden)} for d in path]


def start_of(data: dict[str, Any]) -> Start:
    return Start(**data["start"])


def test_all_four_matches_are_there() -> None:
    assert MATCHES == ["match1", "match3", "match4", "match5"]


@pytest.mark.parametrize("name", MATCHES)
def test_inputs_from_stored_evidence_match_research(name: str) -> None:
    """The worker's stored numbers -> research's decoder inputs, exactly."""
    data = load(name)
    expected = data["stages"][0]["inputs"]  # no answers
    for chapter, want in zip(data["chapters"], expected, strict=True):
        got = inputs.decoder_rally(
            inputs.Evidence(
                p_near_serves=chapter["p_near_serves"],
                p_far_court_right=chapter["p_far_court_right"],
                setup_windows=chapter["setup_windows"],
                gap_setups=chapter["gap_setups"],
                q_near_landing=chapter["q_near_landing"],
            ),
            classifier=chapter["p_real_classifier"],
            gap_before=chapter["gap_before"],
        )
        assert got == as_input(want)


@pytest.mark.parametrize("name", MATCHES)
@pytest.mark.parametrize("stage", [0, 1, 2])
def test_decoded_results_match_research(name: str, stage: int) -> None:
    data = load(name)
    ref = data["stages"][stage]
    rallies = [as_input(e) for e in ref["inputs"]]
    start = start_of(data)
    path = viterbi(rallies, start, serve_eps=inputs.SERVE_EPS)
    assert path_json(path) == ref["viterbi"]
    assert [list(g) for g in path_games(path)] == ref["games"]
    post, hidden = posteriors(rallies, start, serve_eps=inputs.SERVE_EPS)
    for got, want in zip(post, ref["posteriors"], strict=True):
        assert got["near"] == pytest.approx(want["near"], abs=1e-12)
        assert got["far"] == pytest.approx(want["far"], abs=1e-12)
        assert got[None] == pytest.approx(want["none"], abs=1e-12)
    for got, want in zip(hidden, ref["hidden"], strict=True):
        assert got["near"] == pytest.approx(want["near"], abs=1e-12)
        assert got["far"] == pytest.approx(want["far"], abs=1e-12)


def test_research_numbers_after_the_questions() -> None:
    """Sanity check on the fixtures themselves: after round 2, match 3's and match 5's
    games have their true final scores (EXPERIMENTS.md experiment 10; match 4 keeps a
    missed point nobody was asked about: 11-14, truly 12-14)."""
    assert load("match3")["stages"][2]["games"] == [[1, 17, 21, True]]
    assert load("match5")["stages"][2]["games"] == [
        [1, 21, 17, True],
        [2, 21, 13, True],
    ]
    assert load("match4")["stages"][2]["games"] == [[1, 11, 14, False]]


@pytest.mark.parametrize("name", MATCHES)
@pytest.mark.parametrize("stage", [0, 1, 2])
def test_choosing_end_changes_keeps_the_benchmark_scores(name: str, stage: int) -> None:
    """The app decodes with the end changes chosen from the serves (SWITCH_PRIOR), not
    assumed (research). On the 4 benchmark matches that gives research's winners and
    games at every question stage. Match 5, the only one with a game change, did
    switch ends (its serve-court labels fit the rules 68/68): chosen at every stage,
    and asked about before any answers (0.89 < END_CHANGE_SURE)."""
    data = load(name)
    rallies = [as_input(e) for e in data["stages"][stage]["inputs"]]
    start = start_of(data)
    app = viterbi(rallies, start, serve_eps=inputs.SERVE_EPS,
                  switch_prior=inputs.SWITCH_PRIOR)  # fmt: skip
    assert [list(g) for g in path_games(app)] == data["stages"][stage]["games"]
    assert [d.winner for d in app] == [
        d["winner"] for d in data["stages"][stage]["viterbi"]
    ]
    changes = path_end_changes(app)
    if name != "match5":
        assert changes == []
        return
    ((change, _, switched),) = changes
    assert (change, switched) == ("after_game_1", True)
    post = posteriors_full(rallies, start, serve_eps=inputs.SERVE_EPS,
                           switch_prior=inputs.SWITCH_PRIOR)  # fmt: skip
    sure = post.switched["after_game_1"]
    assert sure > 0.85
    assert (sure < inputs.END_CHANGE_SURE) == (stage == 0)
