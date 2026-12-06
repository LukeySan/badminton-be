"""The 4 labeled matches as the app sees them: research's chapters and stored evidence
(tests/fixtures/score_reference) as score.compute inputs, and their true games (with
research's --fix match5:15=near; EXPERIMENTS.md experiment 9) as match facts."""

import json
from pathlib import Path
from typing import Any

from app.scoring import decoder
from app.scoring.score import Computed, EvidenceIn, MatchIn, RallyIn, compute

FIXTURES = Path(__file__).parents[1] / "fixtures" / "score_reference"
UNFINISHED = decoder.UNFINISHED
# Team A (near at the start) first; one entry per game in the video
TRUE_FINALS: dict[str, list[tuple[int, int] | str]] = {
    "match1": [UNFINISHED],  # 2-3, the clip ends mid-game
    "match3": [(17, 21)],
    "match4": [UNFINISHED],  # 12-14
    "match5": [(21, 17), (21, 13)],
}


def match_in(name: str, facts: bool = False) -> MatchIn:
    data: dict[str, Any] = json.loads((FIXTURES / f"{name}.json").read_text())
    rallies, evidence = [], {}
    prev_end = None
    for k, c in enumerate(data["chapters"], 1):
        rallies.append(RallyIn(id=k, start=c["start"], end=c["end"],
                               confidence=c["p_real_classifier"]))  # fmt: skip
        evidence[k] = EvidenceIn(
            start=c["start"], end=c["end"], prev_end=prev_end,
            p_near_serves=c["p_near_serves"], p_far_court_right=c["p_far_court_right"],
            setup_windows=c["setup_windows"], gap_setups=c["gap_setups"],
            q_near_landing=c["q_near_landing"],
        )  # fmt: skip
        prev_end = c["end"]
    finals = TRUE_FINALS[name]
    return MatchIn(
        rallies=rallies, start_id=1, end_id=len(rallies), evidence=evidence,
        facts=decoder.Facts(games=len(finals), finals=dict(enumerate(finals, 1)))
        if facts else None,
    )  # fmt: skip


def run(name: str, facts: bool = False) -> Computed:
    return compute(match_in(name, facts))
