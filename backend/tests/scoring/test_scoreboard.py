"""app/scoring/scoreboard.py: what the scoreboard shows at a source time, and score
overlays cut into pieces along the footage under them (reordered clips, slow-mo)."""

import bisect
import dataclasses
import json
import os
from pathlib import Path
from typing import Any

from app.models import Team
from app.scoring.score import MatchIn, compute
from app.scoring.scoreboard import (
    Board,
    board_at,
    resolve_score_overlays,
    score_steps,
    state_steps,
)
from tests.scoring.builder import build

# Rally k (from 0) is 10+20k .. 18+20k s. Winners and the score after each (near-far):
W: list[Team | None] = ["near", "near", "far", "near", "far", "far", "near", "near"]
# 1-0, 2-0, 2-1, 3-1, 3-2, 3-3, 4-3, 5-3


def data_for(
    winners: list[Team | None], hidden: tuple[int, ...] = (), first: int = 0
) -> dict[str, Any]:
    rallies, evidence = build(winners, hidden=hidden)
    m = MatchIn(rallies=rallies, start_id=rallies[first].id, end_id=rallies[-1].id,
                evidence=evidence)  # fmt: skip
    return compute(m).data()


def board(
    near: int, far: int, server: Team | None, games: tuple[int, int] = (0, 0)
) -> Board:
    return Board("Britney & Mai", "Ken & Joe", games[0], games[1], near, far, server)


STEPS = score_steps(data_for(W), "Britney & Mai", "Ken & Joe")


def test_during_a_rally_the_score_going_into_it_after_its_end_the_score_after() -> None:
    assert board_at(STEPS, 5.0) is None  # before the match
    assert board_at(STEPS, 12.0) == board(0, 0, "near")  # rally 1: first server near
    assert board_at(STEPS, 17.99) == board(0, 0, "near")
    assert board_at(STEPS, 18.0) == board(1, 0, "near")  # its end: the point is in
    assert board_at(STEPS, 25.0) == board(1, 0, "near")  # the break
    assert board_at(STEPS, 52.0) == board(2, 0, "near")  # rally 3, won by far
    assert board_at(STEPS, 58.0) == board(2, 1, "far")
    assert board_at(STEPS, 500.0) == board(5, 3, "near")  # after the match: final


def test_nothing_before_the_matchs_first_rally() -> None:
    steps = score_steps(data_for(W, first=2), "A", "B")
    assert board_at(steps, 35.0) is None  # rally 2: warm-up, not in the match
    shown = board_at(steps, 52.0)
    assert shown is not None and (shown.near, shown.far) == (0, 0)


def test_a_missed_point_counts_from_the_next_rally() -> None:
    """The 5th point has no chapter (rally 5 is at 110 s): the break after rally 4
    still shows 3-1; rally 5 starts at 3-2, far serving."""
    steps = score_steps(data_for(W, hidden=(4,)), "Britney & Mai", "Ken & Joe")
    assert board_at(steps, 95.0) == board(3, 1, "near")
    assert board_at(steps, 112.0) == board(3, 2, "far")


def test_after_a_game_its_final_score_until_the_next_rally_then_0_0() -> None:
    winners: list[Team | None] = ["near"] * 22
    steps = score_steps(data_for(winners), "Britney & Mai", "Ken & Joe")
    game_point = 10 + 20 * 20  # the 21st rally: 410-418 s; the 22nd starts at 430 s
    assert board_at(steps, game_point + 1) == board(20, 0, "near")
    # Its end: that game's final score, the games count already updated
    assert board_at(steps, game_point + 8) == board(21, 0, "near", games=(1, 0))
    assert board_at(steps, game_point + 19.9) == board(21, 0, "near", games=(1, 0))
    # The next rally: the new game at 0-0, the game's winner serving
    assert board_at(steps, game_point + 20) == board(0, 0, "near", games=(1, 0))
    assert board_at(steps, game_point + 21) == board(0, 0, "near", games=(1, 0))


def test_after_the_matchs_last_point_its_final_score_stays() -> None:
    winners: list[Team | None] = ["near"] * 42
    steps = score_steps(data_for(winners), "Britney & Mai", "Ken & Joe")
    last = 10 + 20 * 41
    assert board_at(steps, last + 1) == board(20, 0, "near", games=(1, 0))
    final = board(21, 0, None, games=(2, 0))  # no serving dot
    assert board_at(steps, last + 8) == final
    assert board_at(steps, last + 500) == final


def test_no_names_and_no_score() -> None:
    steps = score_steps(data_for(W), None, "")
    shown = board_at(steps, 12.0)
    assert shown is not None and (shown.near_name, shown.far_name) == (
        "Side A",
        "Side B",
    )
    assert score_steps(None, "A", "B") == [(float("-inf"), None)]
    assert score_steps({"rallies": []}, "A", "B") == [(float("-inf"), None)]


def seg(start: float, end: float, slow: bool = False) -> dict[str, Any]:
    return {"start": start, "end": end, "slow_mo": slow, "rally_id": None}


def score(start: float, end: float) -> dict[str, Any]:
    return {
        "type": "score",
        "start": start,
        "end": end,
        "x": 0.2,
        "y": 0.1,
        "size": 0.05,
    }


def pieces(
    snapshot: dict[str, Any],
) -> list[tuple[float, float, Board] | dict[str, Any]]:
    out: list[tuple[float, float, Board] | dict[str, Any]] = []
    for o in resolve_score_overlays(snapshot, STEPS)["overlays"]:
        if o["type"] == "scoreboard":
            assert (o["x"], o["y"], o["size"]) == (0.2, 0.1, 0.05)
            out.append((o["start"], o["end"], Board(**o["board"])))
        else:
            out.append(o)
    return out


def test_reordered_clips_show_the_score_of_their_own_footage() -> None:
    """Rally 4 (70-78 s), then rally 2 (from 29 s, slow-mo), then warm-up footage
    before the match; one scoreboard in two parts, a text overlay between them."""
    text = {"type": "text", "text": "Wow", "start": 1, "end": 2, "x": 0.5, "y": 0.8,
            "size": 0.06}  # fmt: skip
    snapshot = {
        "segments": [seg(69, 80), seg(29, 34, slow=True), seg(0, 5)],
        "overlays": [score(0, 21), text, score(21, 26)],
    }
    assert pieces(snapshot) == [
        (0.0, 9.0, board(2, 1, "far")),  # rally 4 under way: the score going in
        (9.0, 11.0, board(3, 1, "near")),  # its end at 78 s: the point is in
        (11.0, 21.0, board(1, 0, "near")),  # rally 2 (and the second before it)
        text,  # drawing order kept; the second part (warm-up) shows nothing
    ]


def test_the_switch_at_a_rally_end_inside_slow_motion() -> None:
    snapshot = {"segments": [seg(76, 80, slow=True)], "overlays": [score(0, 8)]}
    assert pieces(snapshot) == [
        (0.0, 4.0, board(2, 1, "far")),  # 76-78 s at half speed
        (4.0, 8.0, board(3, 1, "near")),
    ]


def test_a_part_shorter_than_its_clip_and_a_replay() -> None:
    snapshot = {
        "segments": [seg(75, 80), seg(75, 80)],  # the end of rally 4, twice
        "overlays": [score(2, 8)],
    }
    assert pieces(snapshot) == [
        (2.0, 3.0, board(2, 1, "far")),  # 77-78 s: rally 4 still on
        (3.0, 5.0, board(3, 1, "near")),  # 78-80 s
        (5.0, 8.0, board(2, 1, "far")),  # the replay: 75-78 s again
    ]


def test_without_a_score_the_board_never_shows() -> None:
    snapshot = {"segments": [seg(69, 80)], "overlays": [score(0, 11)]}
    assert (
        resolve_score_overlays(snapshot, score_steps(None, None, None))["overlays"]
        == []
    )


# --- the fixture shared with the frontend -----------------------------------------
# tests/fixtures/scoreboard/boards.json: a decoded match (as GET /score gives it) and
# what the board shows at many moments. The frontend's copy (badminton-frontend
# tests/fixtures/scoreboard/boards.json) is checked by src/components/Score/
# score.test.ts against its boardAt(), so the editor preview, the Highlights board
# and the export can't disagree. After changing the rule here:
#   UPDATE_SCOREBOARD_FIXTURE=1 uv run pytest tests/scoring/test_scoreboard.py
# then copy the file to the frontend.

FIXTURE = Path(__file__).parents[1] / "fixtures" / "scoreboard" / "boards.json"


def shared_match() -> dict[str, Any]:
    """Game 1 won 21-1 by the near team; in game 2 a rally the user marked "not a
    point" (rally 24) and a point with no chapter (the far team's, before rally 26)."""
    winners: list[Team | None] = ["near"] * 20 + ["far", "near"]
    winners += ["far", None, "near", "far", "near"]
    rallies, evidence = build(winners, hidden=(25,))
    rallies[23] = dataclasses.replace(rallies[23], counts=False)
    m = MatchIn(rallies=rallies, start_id=rallies[0].id, end_id=rallies[-1].id,
                evidence=evidence)  # fmt: skip
    data = compute(m).data()
    return {
        "near_name": "Britney & Mai",
        "far_name": None,
        "first_server": data["first_server"],
        "rallies": [
            {k: r[k] for k in ("rally_id", "start", "end", "score")}
            for r in data["rallies"]
        ],  # fmt: skip
        "missed_points": [
            {k: p[k] for k in ("before_rally_id", "score")}
            for p in data["missed_points"]
        ],  # fmt: skip
    }


def state_at(steps: list[tuple[float, dict[str, Any] | None]], t: float) -> Any:
    return steps[bisect.bisect_right([s for s, _ in steps], t) - 1][1]


def build_fixture() -> dict[str, Any]:
    score = shared_match()
    steps = state_steps(score)
    times = {0.0, 9.99}
    for r in score["rallies"]:
        times |= {r["start"] - 0.01, r["start"], r["start"] + 4, r["end"] - 0.01,
                  r["end"], r["end"] + 6}  # fmt: skip
    times.add(score["rallies"][-1]["end"] + 500)
    checks = []
    for t in sorted(round(x, 2) for x in times):
        s = state_at(steps, t)
        board = None if s is None else {
            "game": s["game"], "near": s["near"], "far": s["far"],
            "games_near": s["games_near"], "games_far": s["games_far"],
            "server": s["server"], "over": s["match_end"],
        }  # fmt: skip
        checks.append({"t": t, "board": board})
    return {
        "about": "What the scoreboard shows at a source time (backend "
        "app/scoring/scoreboard.py, drawn by exports; frontend src/components/Score/"
        "score.ts boardAt, the editor preview and Highlights): nothing before the "
        "match, during a rally the score going into it, from its end the score after "
        "it; after a game's last point that game's final score (games updated) until "
        "the next rally starts, then 0-0. Made by backend tests/scoring/"
        "test_scoreboard.py (UPDATE_SCOREBOARD_FIXTURE=1).",
        "score": score,
        "checks": checks,
    }


def test_shared_fixture_is_up_to_date() -> None:
    built = build_fixture()
    if os.environ.get("UPDATE_SCOREBOARD_FIXTURE"):
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(built, indent=1) + "\n")
    assert json.loads(FIXTURE.read_text()) == json.loads(json.dumps(built))


def test_shared_fixture_covers_the_rule() -> None:
    """The fixture's match has what the rule is about."""
    checks = {c["t"]: c["board"] for c in build_fixture()["checks"]}
    score = shared_match()
    r = {x["rally_id"]: x for x in score["rallies"]}
    # Game 1's last point (rally 22): 21-1 until rally 23 starts, then 0-0 in game 2
    assert checks[r[22]["end"]] == {"game": 1, "near": 21, "far": 1, "games_near": 1,
                                    "games_far": 0, "server": "near", "over": False}  # fmt: skip
    assert checks[round(r[23]["start"] - 0.01, 2)]["near"] == 21
    assert checks[r[23]["start"]] == {"game": 2, "near": 0, "far": 0, "games_near": 1,
                                      "games_far": 0, "server": "near", "over": False}  # fmt: skip
    # Rally 24 isn't a point: the same score after it
    assert checks[r[24]["end"]] == checks[r[24]["start"]]
    # The missed point (far's) counts from rally 26's start
    assert [p["before_rally_id"] for p in score["missed_points"]] == [26]
    assert (
        checks[r[26]["start"]]["far"]
        == checks[round(r[26]["start"] - 0.01, 2)]["far"] + 1
    )
    assert checks[0.0] is None
