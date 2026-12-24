"""
A video's score from its rallies, their evidence and the user's answers. No database
here: crud.redecode_score loads the inputs, calls compute() and stores the result.

Questions (research experiment 10, round 1; round 2's "who won this rally?" became the
`unsure` flag on decoded rallies, which the user flips if wrong):
  real_rally    P(not a point) between 0.2 and 0.8: "was this a real point?"
  missed_point  the decoder put a missed point in a gap, or P(missed point) >= 0.5;
                also where the user deleted a rally (= "no point here", so the score
                moves) but the serves, decoded without that, still say P >= 0.5
  last_point    the match's last rally: no next serve shows who won it
Answered questions disappear; every answer re-decodes, so new ones can appear.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from app.models import (
    EndChange,
    FirstServer,
    ScoreEndChange,
    ScoreGame,
    ScoreMissedPoint,
    ScoreQuestion,
    ScoreRally,
    ScoreState,
    Side,
    SwitchEnds,
    Team,
)
from app.scoring import decoder, inputs

REAL_BAND = (0.2, 0.8)  # ask "real point?" when P(not a point) is in here
HOLE_FLAG = 0.5  # ask "missed a point?" from this P(missed point)
UNSURE_BELOW = 0.8  # decoded outcome less likely than this: "check" it
ACCEPT_AT = 0.8  # v1.1 shows rallies with p >= 0.8 without asking (maybes below)
LAST_POINT_SURE = 0.95  # "who won the last point?" isn't asked from here
FRESH_SECONDS = 0.25  # evidence for times within this of the rally's still counts
SHORT_RALLY = 2.5  # s: mention the length in the "real point?" reason below this

TEAM_OF: dict[Team, decoder.Team] = {"near": "A", "far": "B"}
FactsStatus = Literal["none", "used", "ignored"]
TEAM_NAME: dict[decoder.Team, Team] = {"A": "near", "B": "far"}
NUMBER_WORDS = {1: "a", 2: "two", 3: "three", 4: "four", 5: "five"}


@dataclass(frozen=True)
class RallyIn:
    id: int
    start: float
    end: float
    source: str = "model"  # rules | model | user
    confidence: float | None = None
    is_maybe: bool = False
    counts: bool | None = None  # the user's answer: a point or not
    winner: Team | None = None  # the user's: who won it


@dataclass(frozen=True)
class EvidenceIn:
    """A RallyEvidence row: the numbers, and the times they were computed for."""

    start: float
    end: float
    prev_end: float | None
    p_near_serves: float | None = None
    p_far_court_right: float | None = None
    setup_windows: int | None = None
    gap_setups: int | None = None
    q_near_landing: float | None = None


@dataclass(frozen=True)
class GapIn:
    t: float
    missed_point: bool
    winner: Team | None = None
    # From deleting a rally there (missed_point False): the user's "not a point"
    # holds, but it's re-checked against the serves (a question if they disagree)
    deleted: bool = False


@dataclass(frozen=True)
class MatchIn:
    rallies: Sequence[RallyIn]  # all the video's rallies, in time order
    start_id: int
    end_id: int
    first_server: FirstServer = "unknown"
    evidence: dict[int, EvidenceIn] = field(default_factory=dict)
    gaps: Sequence[GapIn] = ()  # oldest first: a later answer for the same gap wins
    duration: float | None = None
    switched_ends: dict[str, bool] = field(default_factory=dict)  # user's answers
    switch_setting: SwitchEnds = "unsure"  # "do you switch ends between games?"
    facts: decoder.Facts | None = None  # games played, final scores


@dataclass
class Computed:
    first_server: Team | None
    rallies: list[ScoreRally]
    missed_points: list[ScoreMissedPoint]
    games: list[ScoreGame]
    end_changes: list[ScoreEndChange]
    questions: list[ScoreQuestion]
    evidence_missing: int  # in-match rallies without (fresh) serve evidence
    facts: FactsStatus = "none"

    def data(self) -> dict[str, Any]:
        """What ScoreResult.data stores."""
        return {
            "first_server": self.first_server,
            "rallies": [r.model_dump() for r in self.rallies],
            "missed_points": [m.model_dump() for m in self.missed_points],
            "games": [g.model_dump() for g in self.games],
            "end_changes": [c.model_dump() for c in self.end_changes],
            "facts": self.facts,
            "evidence_missing": self.evidence_missing,
        }


# --- Evidence freshness -----------------------------------------------------------


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= FRESH_SECONDS


def usable_evidence(
    rallies: Sequence[RallyIn], k: int, ev: EvidenceIn | None
) -> inputs.Evidence | None:
    """The parts of rallies[k]'s stored evidence still valid for its current times:
    serve + set-ups need the same start; the gap scan also the same previous rally
    end; the landing the same end. None: no usable serve evidence."""
    if ev is None:
        return None
    rally = rallies[k]
    prev_end = rallies[k - 1].end if k > 0 else None
    serve_ok = _close(ev.start, rally.start)
    landing = ev.q_near_landing if _close(ev.end, rally.end) else None
    if not serve_ok:
        return inputs.Evidence(q_near_landing=landing) if landing is not None else None
    return inputs.Evidence(
        p_near_serves=ev.p_near_serves,
        p_far_court_right=ev.p_far_court_right,
        setup_windows=ev.setup_windows,
        gap_setups=ev.gap_setups if _close(ev.prev_end, prev_end) else None,
        q_near_landing=landing,
    )


def needs_evidence(
    rallies: Sequence[RallyIn], evidence: dict[int, EvidenceIn]
) -> list[int]:
    """Ids of rallies with no evidence, or evidence for other times."""
    out = []
    for k, rally in enumerate(rallies):
        ev = evidence.get(rally.id)
        prev_end = rallies[k - 1].end if k > 0 else None
        if ev is None or not (
            _close(ev.start, rally.start)
            and _close(ev.end, rally.end)
            and _close(ev.prev_end, prev_end)
        ):
            out.append(rally.id)
    return out


# --- Decoding -------------------------------------------------------------------


def kept_by_user(rally: RallyIn) -> bool:
    """The user added it, or confirmed / reshaped a "maybe": a rally to them."""
    if rally.source == "user":
        return True
    return (
        rally.confidence is not None
        and rally.confidence < ACCEPT_AT
        and not rally.is_maybe
    )


def _gap_index(rallies: Sequence[RallyIn], lo: int, hi: int, t: float) -> int | None:
    """Index j (lo <= j <= hi) of the in-match rally whose preceding gap contains t;
    None when t is inside a rally or outside the match."""
    for j in range(lo, hi + 1):
        before = rallies[j - 1].end if j > 0 else -math.inf
        if before <= t < rallies[j].start:
            return j
        if rallies[j].start <= t < rallies[j].end:
            return None
    return None


def compute(m: MatchIn) -> Computed:
    rallies = list(m.rallies)
    index = {r.id: i for i, r in enumerate(rallies)}
    lo, hi = sorted((index[m.start_id], index[m.end_id]))
    in_match = rallies[lo : hi + 1]

    gap_answers: dict[int, GapIn] = {}
    for answered in m.gaps:
        j = _gap_index(rallies, lo, hi, answered.t)
        if j is not None:
            gap_answers[j] = answered

    evidence: list[inputs.Evidence | None] = []
    ev_in: list[decoder.DecoderRally] = []
    unclamped: dict[int, decoder.DecoderRally] = {}  # k -> before a deletion's "no"
    for j in range(lo, hi + 1):
        rally = rallies[j]
        usable = usable_evidence(rallies, j, m.evidence.get(rally.id))
        evidence.append(usable)
        e = inputs.decoder_rally(
            usable,
            classifier=rally.confidence,
            gap_before=None if j == lo else rally.start - rallies[j - 1].end,
            kept_by_user=kept_by_user(rally),
        )
        if rally.winner is not None:
            e["winner"] = TEAM_OF[rally.winner]
        elif rally.counts is not None:
            e["counts"] = rally.counts
        answer = gap_answers.get(j)
        if answer is not None and answer.deleted:
            unclamped[j - lo] = e.copy()
        if answer is not None:
            e["p_hidden"] = 1.0 if answer.missed_point else 0.0
            if answer.missed_point and answer.winner is not None:
                e["hidden_winner"] = TEAM_OF[answer.winner]
        ev_in.append(e)

    start = decoder.Start(
        first_server=None if m.first_server == "unknown" else m.first_server
    )
    match = decoder.Match(start)
    switches = effective_switches(m)
    facts = m.facts or None
    path, full = _decode(ev_in, start, switches, facts)
    facts_status: FactsStatus = "none"
    if facts is not None:
        facts_status = "used" if decoder.fits_facts(path, facts) else "ignored"
        if facts_status == "ignored":  # no score fits them: decode without, and ask
            facts = None
            path, full = _decode(ev_in, start, switches, facts)
    post, hid = full.rallies, full.hidden
    # Deleted rallies: P(missed point) in their gaps from the serves alone
    disagree: dict[int, float] = {}
    if unclamped:
        free_in = [unclamped.get(k, e) for k, e in enumerate(ev_in)]
        unforced = decoder.posteriors_full(
            free_in, start, serve_eps=inputs.SERVE_EPS,
            switch_prior=inputs.SWITCH_PRIOR, switches=switches, facts=facts,
        )  # fmt: skip
        for k in unclamped:
            p_missed = unforced.hidden[k]["near"] + unforced.hidden[k]["far"]
            if p_missed >= HOLE_FLAG:
                disagree[lo + k] = p_missed
    # A yes / no setting the serves contradict strongly: P(switched) per change,
    # decoded without the setting (only the per-change answers)
    contradicted: dict[str, float] = {}
    if m.switch_setting != "unsure":
        free = decoder.posteriors_full(
            ev_in, start, serve_eps=inputs.SERVE_EPS, switch_prior=inputs.SWITCH_PRIOR,
            switches=m.switched_ends, facts=facts,
        )  # fmt: skip
        for change, _, _ in decoder.path_end_changes(path):
            p = free.switched.get(change)
            if change in m.switched_ends or p is None:
                continue
            other = 1 - p if m.switch_setting == "yes" else p
            if other >= inputs.END_CHANGE_SURE:
                contradicted[change] = p
    end_changes = [
        ScoreEndChange(
            change=change,
            at_rally_id=in_match[k].id,
            switched=switched,
            confidence=round(
                full.switched.get(change, inputs.SWITCH_PRIOR)
                if switched
                else 1 - full.switched.get(change, inputs.SWITCH_PRIOR),
                4,
            ),
            decided_by="user" if change in m.switched_ends
            else "setting" if change in switches else "decoder",
        )
        for change, k, switched in decoder.path_end_changes(path)
    ]  # fmt: skip

    score = _Scorer()
    out_rallies: list[ScoreRally] = []
    missed: list[ScoreMissedPoint] = []
    for k, (rally, d) in enumerate(zip(in_match, path, strict=True)):
        j = lo + k
        if d.hidden is not None:
            said = gap_answers.get(j)
            missed.append(
                ScoreMissedPoint(
                    before_rally_id=rally.id,
                    after_rally_id=rallies[j - 1].id if j > 0 else None,
                    winner=None
                    if d.hidden.winner is None
                    else TEAM_NAME[d.hidden.winner],
                    winner_side=d.hidden.side,
                    confirmed=said is not None and said.missed_point,
                    score=score.after(d.hidden.state, d.hidden.winner),
                )
            )
        by_user = rally.winner is not None or rally.counts is not None
        confidence = post[k][d.side]
        out_rallies.append(
            ScoreRally(
                rally_id=rally.id,
                number=j + 1,
                start=rally.start,
                end=rally.end,
                counts=d.winner is not None,
                winner=None if d.winner is None else TEAM_NAME[d.winner],
                winner_side=d.side,
                confidence=round(confidence, 4),
                unsure=not by_user and confidence < UNSURE_BELOW,
                decided_by="user" if by_user else "decoder",
                score=score.after(d.state, d.winner),
            )
        )

    games = [
        ScoreGame(
            game=g,
            near=a,
            far=b,
            finished=done,
            winner=(None if not done else ("near" if a > b else "far")),
        )
        for g, a, b, done in decoder.path_games(path)
    ]
    first = path[0].hidden or path[0] if path else None
    first_server = (
        TEAM_NAME[first.state[4]]
        if first is not None and first.state is not None
        else None
    )
    questions = _questions(
        m, rallies, lo, hi, path, post, hid, match, gap_answers, evidence, disagree
    ) + _end_change_questions(m, rallies, lo, path, match, end_changes, contradicted)
    if facts_status == "ignored":
        last = rallies[hi]
        questions.append(ScoreQuestion(
            id="final_scores", kind="final_scores", rally_id=last.id, rally_number=hi + 1,
            loop_start=max(0.0, last.start - 1, last.end - 6), loop_end=last.end + 2,
            reason="The score doesn't add up with the final scores you entered",
            team_sides=_team_sides(match, path[-1].state),
        ))  # fmt: skip
    questions.sort(key=_question_time(rallies))
    return Computed(
        first_server=first_server,
        rallies=out_rallies,
        missed_points=missed,
        games=games,
        end_changes=end_changes,
        questions=questions,
        facts=facts_status,
        evidence_missing=sum(
            1
            for e in evidence
            if e is None or e.p_near_serves is None and e.setup_windows is None
        ),
    )


class _Scorer:
    """The running score, for "score after this point"."""

    def __init__(self) -> None:
        self.last = ScoreState(
            game=1, near=0, far=0, games_near=0, games_far=0, server=None,
            game_end=False, match_end=False,
        )  # fmt: skip

    def after(self, state: decoder.MaybeState, winner: decoder.Outcome) -> ScoreState:
        if state is None or winner is None:
            # not a point (or after the match): the score stays; server unchanged
            if state is not None:
                self.last = self.last.model_copy(
                    update={"server": TEAM_NAME[state[4]], "game_end": False,
                            "match_end": False}
                )  # fmt: skip
            else:
                self.last = self.last.model_copy(update={"game_end": False})
            return self.last
        ga, gb, a, b = state[:4]
        a, b = (a + 1, b) if winner == "A" else (a, b + 1)
        game_won = decoder.game_winner(a, b)
        if game_won == "A":
            ga += 1
        elif game_won == "B":
            gb += 1
        match_end = ga == 2 or gb == 2
        self.last = ScoreState(
            game=state[0] + state[1] + 1,
            near=a,
            far=b,
            games_near=ga,
            games_far=gb,
            server=None if match_end else TEAM_NAME[winner],
            game_end=game_won is not None,
            match_end=match_end,
        )
        return self.last


# --- Questions --------------------------------------------------------------------


def _seconds(x: float) -> str:
    return f"{x:.1f}"


def _real_reason(rally: RallyIn, ev: inputs.Evidence | None) -> str:
    parts = []
    length = rally.end - rally.start
    if length < SHORT_RALLY:
        parts.append(f"only {_seconds(length)} seconds long")
    if ev is not None and ev.setup_windows == 0:
        parts.append("nobody seemed set for a serve")
    if rally.confidence is not None and rally.confidence < 0.5:
        parts.append("the rally finder wasn't sure about it")
    if not parts:
        parts.append("the serves before and after it don't settle it")
    text = ", and ".join(parts)
    return text[0].upper() + text[1:]


def _missed_reason(gap: float, setups: int | None, decoder_put_one: bool) -> str:
    text = f"{gap:.0f}-second gap"
    if setups:
        word = NUMBER_WORDS.get(setups, str(setups))
        return f"{text} with {word} serve set-up{'s' if setups > 1 else ''}"
    if decoder_put_one:
        return f"{text}, and the next serve doesn't fit the score"
    return text


def _team_sides(match: decoder.Match, state: decoder.MaybeState) -> dict[Team, Side]:
    if state is None:
        return {"near": "near", "far": "far"}
    a_side = match.side_of_a(state)
    return {"near": a_side, "far": decoder.other(a_side)}


def _questions(
    m: MatchIn,
    rallies: list[RallyIn],
    lo: int,
    hi: int,
    path: list[decoder.DecodedRally],
    post: list[decoder.SideProbs],
    hid: list[decoder.SideProbs],
    match: decoder.Match,
    gap_answers: dict[int, GapIn],
    evidence: list[inputs.Evidence | None],
    disagree: dict[int, float],
) -> list[ScoreQuestion]:
    """disagree: gaps of deleted rallies where the serves still say P(missed point)
    >= HOLE_FLAG (index j -> that P)."""
    end_of_video = m.duration if m.duration is not None else math.inf
    found: list[tuple[float, ScoreQuestion]] = []
    for k, d in enumerate(path):
        j = lo + k
        rally = rallies[j]
        sides = _team_sides(match, d.state)
        answered = rally.counts is not None or rally.winner is not None
        p_not = post[k][None]
        if not answered and REAL_BAND[0] <= p_not < REAL_BAND[1]:
            found.append((rally.start, ScoreQuestion(
                id=f"real_rally:{rally.id}", kind="real_rally", rally_id=rally.id,
                rally_number=j + 1,
                loop_start=max(0.0, rally.start - 1), loop_end=min(end_of_video, rally.end + 1),
                reason=_real_reason(rally, evidence[k]), probability=round(p_not, 4),
                team_sides=sides,
            )))  # fmt: skip
        p_missed = hid[k]["near"] + hid[k]["far"]
        free = j > lo and j not in gap_answers
        if free and (d.hidden is not None or p_missed >= HOLE_FLAG) or j in disagree:
            prev = rallies[j - 1]
            ev = evidence[k]
            reason = (
                "A rally was removed here, but the serve after it says a point was played"
                if j in disagree
                else _missed_reason(rally.start - prev.end,
                                    ev.gap_setups if ev else None, d.hidden is not None)
            )  # fmt: skip
            found.append(((prev.end + rally.start) / 2, ScoreQuestion(
                id=f"missed_point:{rally.id}", kind="missed_point", rally_id=rally.id,
                rally_number=j + 1, previous_rally_id=prev.id,
                loop_start=prev.end, loop_end=rally.start, reason=reason,
                probability=round(disagree.get(j, p_missed), 4),
                team_sides=_team_sides(match, d.hidden.state if d.hidden else d.state),
            )))  # fmt: skip
    last = rallies[hi]
    # Asked unless already known: from the user, or settled (a remembered final
    # score does that; the landing alone never gets there)
    settled = bool(post) and max(post[-1].values()) >= LAST_POINT_SURE
    if last.winner is None and last.counts is not False and path and not settled:
        found.append((math.inf, ScoreQuestion(
            id=f"last_point:{last.id}", kind="last_point", rally_id=last.id,
            rally_number=hi + 1,
            loop_start=max(0.0, last.start - 1, last.end - 6),
            loop_end=min(end_of_video, last.end + 2),
            reason="No next serve to show who won it",
            team_sides=_team_sides(match, path[-1].state),
        )))  # fmt: skip
    found.sort(key=lambda item: item[0])
    return [q for _, q in found]


END_CHANGE_TEXT: dict[EndChange, str] = {
    "after_game_1": "after game 1",
    "after_game_2": "after game 2",
    "game_3_at_11": "at 11 in game 3",
}


def _end_change_questions(
    m: MatchIn,
    rallies: list[RallyIn],
    lo: int,
    path: list[decoder.DecodedRally],
    match: decoder.Match,
    end_changes: list[ScoreEndChange],
    contradicted: dict[str, float],
) -> list[ScoreQuestion]:
    """ "Did the players switch ends after game 1?" for each change the decoder isn't
    END_CHANGE_SURE of, and for each one the match setting decided but the serves
    contradict (P(the other choice) >= END_CHANGE_SURE): looping the start of the
    first rally after it, where you see who serves from which side."""
    end_of_video = m.duration if m.duration is not None else math.inf
    index = {r.id: j for j, r in enumerate(rallies)}
    out = []
    for c in end_changes:
        where = END_CHANGE_TEXT[c.change]
        if c.decided_by == "setting" and c.change in contradicted:
            p_switched = contradicted[c.change]
            reason = (
                f"You said you switch ends, but the serves say you stayed {where}"
                if m.switch_setting == "yes"
                else f"You said you don't switch ends, but the serves say you did {where}"
            )
        elif c.decided_by == "decoder" and c.confidence < inputs.END_CHANGE_SURE:
            p_switched = c.confidence if c.switched else 1 - c.confidence
            reason = f"Players often stay put {where}, and the serves don't settle it"
        else:
            continue
        j = index[c.at_rally_id]
        rally = rallies[j]
        out.append(ScoreQuestion(
            id=f"switched_ends:{c.change}", kind="switched_ends", rally_id=rally.id,
            rally_number=j + 1, previous_rally_id=rallies[j - 1].id if j > 0 else None,
            loop_start=max(0.0, rally.start - 3), loop_end=min(end_of_video, rally.start + 5),
            reason=reason,
            probability=round(p_switched, 4),
            team_sides=_team_sides(match, path[j - lo].state),
            change=c.change,
        ))  # fmt: skip
    return out


def _question_time(rallies: list[RallyIn]) -> Callable[[ScoreQuestion], float]:
    """Time order: a question about a rally at its start, a missed point in the
    middle of its gap, an end change just before the rally after it, the last point
    last."""
    by_id = {r.id: r for r in rallies}

    def at(q: ScoreQuestion) -> float:
        rally = by_id[q.rally_id]
        if q.kind == "last_point":
            return math.inf
        if q.kind == "final_scores":  # about the whole match: first
            return -math.inf
        if q.kind == "missed_point" and q.previous_rally_id is not None:
            return (by_id[q.previous_rally_id].end + rally.start) / 2
        if q.kind == "switched_ends":
            return rally.start - 1e-3
        return rally.start

    return at


def effective_switches(m: MatchIn) -> dict[str, bool]:
    """The end changes decided before decoding: the match setting (yes / no: every
    change), overridden per change by the quick check's answers."""
    out: dict[str, bool] = {}
    if m.switch_setting != "unsure":
        out = dict.fromkeys(decoder.END_CHANGES, m.switch_setting == "yes")
    return {**out, **m.switched_ends}


def _decode(
    ev_in: list[decoder.DecoderRally],
    start: decoder.Start,
    switches: dict[str, bool],
    facts: decoder.Facts | None,
) -> tuple[list[decoder.DecodedRally], decoder.Posteriors]:
    path = decoder.viterbi(
        ev_in, start, serve_eps=inputs.SERVE_EPS, switch_prior=inputs.SWITCH_PRIOR,
        switches=switches, facts=facts,
    )  # fmt: skip
    full = decoder.posteriors_full(
        ev_in, start, serve_eps=inputs.SERVE_EPS, switch_prior=inputs.SWITCH_PRIOR,
        switches=switches, facts=facts,
    )  # fmt: skip
    return path, full
