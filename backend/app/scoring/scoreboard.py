"""
The scoreboard an export shows, from the video's decoded score (ScoreResult.data).
Pure: no database (crud.scoreboard_steps loads the inputs), no drawing (the worker's
scoreboard_image.py draws it).

What it shows at a SOURCE time t (seconds in the original video), like a TV
broadcast:
  - during a rally (start <= t < end): the score going into that point;
  - from the rally's end on (the lead-out, the break): the score after it;
  - before the match's first rally: nothing; after its last: the final score
    (rallies outside the match bounds aren't in the score, so they show the last
    score before them, or nothing before the match).
A missed point (no chapter) counts from the start of the rally after it. After a
game's last point the board keeps that game's final score (e.g. 21-17), with the
winner's games count already updated, until the next rally starts; from then on 0-0
in the new game, the game's winner serving. After the match's last point its final
score stays, without a serving dot. The frontend's board (src/components/Score/
score.ts, editor preview and Highlights) follows the same rule; the shared fixture
tests/fixtures/scoreboard/boards.json keeps the two in step.

resolve_score_overlays() turns each "score" overlay of an export snapshot into
"scoreboard" pieces with fixed numbers: the footage under an overlay is whatever
segments play then (reordered clips, replays, slow-mo), so each piece follows the
source time of the segment underneath and is cut wherever the score changes there.
"""

import bisect
import itertools
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from app.models import SLOW_MO_FACTOR, Team

DEFAULT_NAMES = ("Side A", "Side B")  # the upload screen's placeholders


@dataclass(frozen=True)
class Board:
    near_name: str  # the near team (near_name): the board's first row
    far_name: str
    games_near: int
    games_far: int
    near: int  # points in the current game
    far: int
    server: Team | None  # serving dot; None once the match is over


Steps = list[tuple[float, Board | None]]  # (from this source time on, what shows)


def _board(state: dict[str, Any], names: tuple[str, str]) -> Board:
    return Board(
        near_name=names[0],
        far_name=names[1],
        games_near=int(state["games_near"]),
        games_far=int(state["games_far"]),
        near=int(state["near"]),
        far=int(state["far"]),
        server=state.get("server"),
    )


def into_rally(state: dict[str, Any]) -> dict[str, Any]:
    """The score going into a rally: after a game's last point, the new game at 0-0
    (games and server as they were after that point)."""
    if state.get("game_end") and not state.get("match_end"):
        game = int(state.get("game", 1)) + 1
        return {**state, "game": game, "near": 0, "far": 0, "game_end": False}
    return state


StateSteps = list[tuple[float, dict[str, Any] | None]]


def state_steps(data: dict[str, Any] | None) -> StateSteps:
    """The score (a ScoreState dict) that shows from each source time on, from
    ScoreResult.data; None: nothing shows (before the match, or no score)."""
    steps: StateSteps = [(-math.inf, None)]
    if not data or not data.get("rallies"):
        return steps
    state: dict[str, Any] = {
        "game": 1, "near": 0, "far": 0, "games_near": 0, "games_far": 0,
        "server": data.get("first_server"), "game_end": False, "match_end": False,
    }  # fmt: skip
    missed: dict[int, list[dict[str, Any]]] = {}
    for point in data.get("missed_points", []):
        missed.setdefault(int(point["before_rally_id"]), []).append(point)
    for rally in data["rallies"]:
        for point in missed.get(int(rally["rally_id"]), []):
            state = point["score"]
        steps.append((float(rally["start"]), into_rally(state)))
        state = rally["score"]
        steps.append((float(rally["end"]), state))
    return steps


def score_steps(
    data: dict[str, Any] | None, near_name: str | None, far_name: str | None
) -> Steps:
    """The board that shows from each source time on (None: no board)."""
    names = (near_name or DEFAULT_NAMES[0], far_name or DEFAULT_NAMES[1])
    return [(t, None if s is None else _board(s, names)) for t, s in state_steps(data)]


def board_at(steps: Steps, t: float) -> Board | None:
    times = [s for s, _ in steps]
    return steps[bisect.bisect_right(times, t) - 1][1]


def _pieces(
    segments: Sequence[dict[str, Any]], steps: Steps, start: float, end: float
) -> list[tuple[float, float, Board | None]]:
    """The output stretch [start, end) cut where the board changes: (output start,
    output end, board), following the source time of the segment underneath."""
    out: list[tuple[float, float, Board | None]] = []
    position = 0.0
    times = [s for s, _ in steps]
    for segment in segments:
        factor = SLOW_MO_FACTOR if segment.get("slow_mo") else 1.0
        src_start, src_end = float(segment["start"]), float(segment["end"])
        length = (src_end - src_start) * factor
        lo, hi = max(start, position), min(end, position + length)
        if hi > lo:
            s0 = src_start + (lo - position) / factor
            s1 = src_start + (hi - position) / factor
            cuts = [t for t in times if s0 < t < s1]
            for u0, u1 in itertools.pairwise([s0, *cuts, s1]):
                out.append(
                    (
                        position + (u0 - src_start) * factor,
                        position + (u1 - src_start) * factor,
                        board_at(steps, u0),
                    )
                )
        position += length
    merged: list[tuple[float, float, Board | None]] = []
    for piece in out:
        if (
            merged
            and merged[-1][2] == piece[2]
            and abs(merged[-1][1] - piece[0]) < 1e-9
        ):
            merged[-1] = (merged[-1][0], piece[1], piece[2])
        else:
            merged.append(piece)
    return merged


def resolve_score_overlays(snapshot: dict[str, Any], steps: Steps) -> dict[str, Any]:
    """The snapshot with each "score" overlay replaced, in place in the list (drawing
    order), by "scoreboard" overlays with fixed numbers: {type, start, end, x, y,
    size, board}. Stretches where the board doesn't show are left out."""
    overlays: list[dict[str, Any]] = []
    for overlay in snapshot.get("overlays", []):
        if overlay.get("type") != "score":
            overlays.append(overlay)
            continue
        for lo, hi, board in _pieces(
            snapshot.get("segments", []), steps, float(overlay["start"]),
            float(overlay["end"]),
        ):  # fmt: skip
            if board is None or round(hi, 3) <= round(lo, 3):
                continue
            overlays.append(
                {"type": "scoreboard", "start": round(lo, 3), "end": round(hi, 3),
                 "x": overlay["x"], "y": overlay["y"], "size": overlay["size"],
                 "board": asdict(board)}
            )  # fmt: skip
    return {**snapshot, "overlays": overlays}
