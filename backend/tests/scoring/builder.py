"""Synthetic matches for the scoring tests: rallies every 20 s, and the serve
evidence the rules imply for a known sequence of winners (what a perfect serve read
would give, at the trust levels the worker uses)."""

from collections.abc import Sequence

from app.models import Team
from app.scoring import decoder
from app.scoring.score import EvidenceIn, RallyIn

SPACING, LENGTH = 20.0, 8.0
P_SIDE, P_COURT = 0.98, 0.9


def serve_evidence(state: decoder.MaybeState) -> tuple[float | None, float | None]:
    """What a perfect serve read gives: the serving SIDE (where the server's team
    stands now) and the camera-view court."""
    if state is None:
        return None, None
    side, court = decoder.Match(decoder.Start()).serve(state)
    p_near = P_SIDE if side == "near" else 1 - P_SIDE
    return p_near, P_COURT if court == "R" else 1 - P_COURT


def team_of(w: Team | None) -> decoder.Outcome:
    return None if w is None else ("A" if w == "near" else "B")


def build(
    winners: Sequence[Team | None],
    first: decoder.Team = "A",
    hidden: Sequence[int] = (),
    stays: Sequence[decoder.EndChange] = (),
) -> tuple[list[RallyIn], dict[int, EvidenceIn]]:
    """Rallies with ids 1.. for each winner (a TEAM, named by its side at the start;
    None: not a point); the rallies at the indexes in `hidden` were played but have no
    chapter (missed by the detector): the next rally's serve shows them, and the gap
    before it is 30 s with 2 set-ups. The players change ends by the rules, except at
    the end-change points in `stays`; the serve evidence shows the sides they're on."""

    def switch(state: decoder.MaybeState, w: Team | None) -> bool:
        change = decoder.end_change(state, decoder.step(state, team_of(w)))
        return change not in stays

    state: decoder.MaybeState = decoder.Start().state(first)
    rallies: list[RallyIn] = []
    evidence: dict[int, EvidenceIn] = {}
    t, prev_end = 0.0, None
    gap_setups = 0
    for i, w in enumerate(winners):
        if i in hidden:
            t += SPACING
            gap_setups = 2
            state = decoder.advance(state, team_of(w), switch(state, w))
            continue
        rally_id = len(rallies) + 1
        start = 10.0 + t
        rallies.append(
            RallyIn(id=rally_id, start=start, end=start + LENGTH, confidence=0.99)
        )
        p_near, far_r = serve_evidence(state)
        evidence[rally_id] = EvidenceIn(
            start=start, end=start + LENGTH, prev_end=prev_end, p_near_serves=p_near,
            p_far_court_right=far_r, setup_windows=3, gap_setups=gap_setups,
            q_near_landing=0.5,
        )  # fmt: skip
        gap_setups = 0
        prev_end = start + LENGTH
        state = decoder.advance(state, team_of(w), switch(state, w))
        t += SPACING
    return rallies, evidence
