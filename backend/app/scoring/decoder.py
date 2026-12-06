"""
Badminton's scoring rules as a hidden Markov model: decodes a doubles match's score from
noisy per-rally evidence. Ported from research (../badminton-test/TrackNetV3/
score_decode.py, experiments 8-10) with the same arithmetic, so the same evidence gives
the same result (tests/scoring/test_decoder_reference.py checks all 4 labeled matches).
Plain Python, CPU only: the API re-decodes after every answer or fix.

Rules: rally scoring to 21, win by 2, 30 caps the game (29-29 -> next point wins); best
of 3 games. The winner of a rally serves the next one; the winner of a game serves first
in the next game. The server serves from their RIGHT service court when the serving
side's score is even, from the LEFT when odd. Ends change after every game and in game 3
when the leading score first reaches 11, if the players follow the rules.

TEAMS, NOT SIDES. Teams are named by where they stand at the first rally given to the
decoder: team A = the near side (closest to the camera) then, team B = far. The score,
the server and every outcome are in teams; the evidence is in sides (who serves from
which side and court, where the shuttle landed, who won a missed point by side), so it
goes through where team A stands NOW: `Match.side_of_a(state)`, used by `Match.serve`
(serving side + camera-view court), `_emissions` (the landing) and `_hidden` (a missed
point's winner by side).

Where team A stands is part of the state (a_far), not worked out from the score:
casual players often don't change ends. At each END-CHANGE POINT (`end_change`: after
game 1, after game 2, at 11 in game 3) the decoder chooses between "switched" (prior
`switch_prior`) and "stayed", like any hidden variable, from the serves after it;
`switches` clamps the user's answers. switch_prior=1 (the default here) always
switches, research's assumption, and then gives research's results exactly (one
branch, no weight added); the app uses inputs.SWITCH_PRIOR. `posteriors_full` reports
P(switched) per end-change point.

MATCH FACTS (`Facts`, optional, from the user): how many games the video has and the
final score of each game (or "didn't finish" for the last). Near-certain, not
absolute: a game that ends against them, or a path that ends against them, costs a
factor FACT_EPS (1e-6), so the decoder only breaks a fact when the evidence leaves no
fitting path; `fits_facts` tells whether a decoded path broke one (the app then
decodes without them and asks the user to check them).

State (before a rally): (games_A, games_B, score_A, score_B, server, a_far), or None
once the match is over (research's DONE). Each rally's outcome is A, B or None (not a
point: let, warm-up, a fake rally).

Evidence per rally (a DecoderRally, all optional):
    q_near         P(near side won | landing)
    serve          {(server side, service court L/R as seen from the camera): p}
    p_real         P(the detected rally is real); a fake one is "not a point" and its
                   serve evidence is noise
    p_hidden       P(a point the detector missed right before this rally)
    hidden_q_near  P(the near side won that missed point)
App additions (answers the user gave; research clamped q_near / p_real instead):
    winner         "A" / "B": this rally was a point won by that team
    counts         True: a point (not a let, warm-up, ...); False: not a point
    hidden_winner  "A" / "B": who won the missed point before it (with p_hidden 1)
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, NotRequired, TypedDict

import numpy as np
import numpy.typing as npt

Team = Literal["A", "B"]
Side = Literal["near", "far"]
Court = Literal["L", "R"]
Outcome = Team | None
State = tuple[int, int, int, int, Team, int]  # ..., server, a_far (A on the far side)
MaybeState = State | None  # None: the match is over
EndChange = Literal["after_game_1", "after_game_2", "game_3_at_11"]
END_CHANGES: tuple[EndChange, ...] = ("after_game_1", "after_game_2", "game_3_at_11")
NEG = -1e18
TEAMS: tuple[Team, Team] = ("A", "B")


class DecoderRally(TypedDict):
    q_near: NotRequired[float | None]
    serve: NotRequired[dict[tuple[Side, Court], float] | None]
    p_real: NotRequired[float]
    p_hidden: NotRequired[float]
    hidden_q_near: NotRequired[float]
    winner: NotRequired[Team]
    counts: NotRequired[bool]
    hidden_winner: NotRequired[Team]


@dataclass(frozen=True)
class Start:
    """Score when the first given rally is played, by SIDE as seen at that moment."""

    game: int = 1
    near: int = 0
    far: int = 0
    games_near: int = 0
    games_far: int = 0
    first_server: Side | None = None  # None = unknown

    def state(self, server: Team) -> State:
        return (self.games_near, self.games_far, self.near, self.far, server, 0)


def game_winner(a: int, b: int) -> Team | None:
    if (a >= 21 and a - b >= 2) or a == 30:
        return "A"
    if (b >= 21 and b - a >= 2) or b == 30:
        return "B"
    return None


def step(state: MaybeState, winner: Outcome) -> MaybeState:
    """State after a rally won by winner (A / B / None): the score only; where the
    teams stand doesn't change here (see end_change)."""
    if winner is None or state is None:
        return state
    ga, gb, a, b, _, a_far = state
    a, b = (a + 1, b) if winner == "A" else (a, b + 1)
    g = game_winner(a, b)
    if g is None:
        return (ga, gb, a, b, winner, a_far)
    ga, gb = (ga + 1, gb) if g == "A" else (ga, gb + 1)
    if ga == 2 or gb == 2:
        return None
    return (ga, gb, 0, 0, g, a_far)


def end_change(before: MaybeState, after: MaybeState) -> EndChange | None:
    """The end-change point a point passes, if any: a game ended (and the match goes
    on), or in game 3 the leading score reached 11."""
    if before is None or after is None:
        return None
    games = before[0] + before[1]
    if after[0] + after[1] != games:
        return "after_game_1" if games == 0 else "after_game_2"
    if games == 2 and max(before[2], before[3]) < 11 <= max(after[2], after[3]):
        return "game_3_at_11"
    return None


def flip(state: State) -> State:
    """The same score, the teams on the other ends."""
    ga, gb, a, b, server, a_far = state
    return (ga, gb, a, b, server, 1 - a_far)


def advance(state: MaybeState, winner: Outcome, switch: bool = True) -> MaybeState:
    """State after a point, the teams switching ends at an end-change point if
    `switch` (the rules). For simulations and tests."""
    after = step(state, winner)
    if switch and after is not None and end_change(state, after) is not None:
        return flip(after)
    return after


def other(side: Side) -> Side:
    return "far" if side == "near" else "near"


class Match:
    """Rules relative to a start: which side each team is on, who serves from where.
    The serve depends only on the state, so it's cached per state (the decoder asks
    for each of ~1,000 states per rally)."""

    def __init__(self, start: Start) -> None:
        self.start = start
        self._serve: dict[State, tuple[Side, Court]] = {}

    def side_of_a(self, state: State) -> Side:
        """Where team A stands now (the state's a_far)."""
        return "far" if state[5] else "near"

    def side_of(self, team: Team, state: State) -> Side:
        sa = self.side_of_a(state)
        return sa if team == "A" else other(sa)

    def serve(self, state: State) -> tuple[Side, Court]:
        """(server side, service court L/R as seen from the camera) before a rally."""
        serve = self._serve.get(state)
        if serve is None:
            _, _, a, b, server, _ = state
            side = self.side_of(server, state)
            right = (a if server == "A" else b) % 2 == 0
            # The near server faces away from the camera (their right = camera right);
            # the far server faces it (their right = camera left).
            court: Court = "R" if (side == "near") == right else "L"
            serve = self._serve[state] = (side, court)
        return serve

    def initial_states(self) -> list[State]:
        fs = self.start.first_server
        if fs is None:
            return [self.start.state("A"), self.start.state("B")]
        return [self.start.state("A" if fs == "near" else "B")]


def _clip(p: float, lo: float = 0.02) -> float:
    return min(1 - lo, max(lo, p))


def _log(x: float) -> float:
    return math.log(x) if x > 0 else NEG


def _emissions(
    match: Match,
    state: MaybeState,
    rally: DecoderRally,
    p_none: float,
    use_serve: bool,
    serve_eps: float,
) -> dict[Outcome, float]:
    """log P(outcome, evidence | state) for each outcome A / B / None.

    A fake rally (1 - p_real) is "not a point" and its serve evidence is noise, so None
    mixes a real non-point (a let: serve evidence counts) with a fake (it doesn't)."""
    p_real = rally.get("p_real", 1.0)
    counts = rally.get("counts")
    if counts is not None or "winner" in rally:
        p_real = 1.0 if counts is not False else 0.0
    if state is None:  # a rally after the match: as unlikely as any non-point
        return {None: _log(p_real * p_none * 0.5 + (1 - p_real) * 0.5)}
    out: dict[Outcome, float] = {}
    q = rally.get("q_near")
    q = 0.5 if q is None else _clip(q)
    near_team = "A" if match.side_of_a(state) == "near" else "B"
    log_serve = 0.0
    serve = rally.get("serve")
    if use_serve and serve:
        side, court = match.serve(state)
        p = serve.get((side, court), 0.0)
        log_serve = math.log(4 * ((1 - serve_eps) * p + serve_eps / 4))  # vs uniform
    for team in TEAMS:
        like = q if team == near_team else 1 - q
        out[team] = _log(p_real * (1 - p_none) / 2) + math.log(like) + log_serve
    out[None] = _log(p_real * p_none * 0.5 * math.exp(log_serve) + (1 - p_real) * 0.5)
    winner = rally.get("winner")
    if winner is not None:
        return {winner: out[winner]}
    if counts is True:
        return {team: out[team] for team in TEAMS}
    if counts is False:
        return {None: out[None]}
    return out


def _hidden(
    match: Match, state: MaybeState, rally: DecoderRally
) -> list[tuple[Outcome, float]]:
    """A point the detector missed, right before this rally: [(event, log weight)] with
    event None (no hidden point) or a team."""
    h = rally.get("p_hidden", 0.0)
    if h <= 0 or state is None:
        return [(None, 0.0)]
    qn = _clip(rally.get("hidden_q_near", 0.5), 1e-4)
    near_team = "A" if match.side_of_a(state) == "near" else "B"
    out: list[tuple[Outcome, float]] = [(None, math.log(1 - h))] if h < 1 else []
    forced = rally.get("hidden_winner")
    for team in TEAMS:
        if forced is not None and team != forced:
            continue
        out.append((team, math.log(h) + math.log(qn if team == near_team else 1 - qn)))
    return out


Transition = list[tuple[Outcome, float, MaybeState]]
Layer = Callable[[MaybeState], Transition]
Switches = Mapping[str, bool]  # the user's answers: end-change point -> switched


FACT_EPS = 1e-6  # the weight of breaking a match fact
LOG_FACT_EPS = math.log(FACT_EPS)
UNFINISHED = "unfinished"


@dataclass(frozen=True)
class Facts:
    """What the user remembers about the match. games: how many games the video has
    (1-3; None: not sure). finals: per game number, the final score (score_A,
    score_B), or UNFINISHED for a last game that didn't finish; games not listed:
    not remembered."""

    games: int | None = None
    finals: Mapping[int, tuple[int, int] | str] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.games is not None or bool(self.finals)


def game_end_fits(facts: Facts | None, before: MaybeState, winner: Outcome) -> bool:
    """Does the point (won by `winner` from `before`) end a game in a way the facts
    allow? Points that don't end a game always fit. With `games` known, no game
    after the last ends, and the match can't be over before it (the video's last game
    may end without the match being over: a casual one-game match)."""
    if not facts or before is None or winner is None:
        return True
    ga, gb, a, b = before[:4]
    a, b = (a + 1, b) if winner == "A" else (a, b + 1)
    if game_winner(a, b) is None:
        return True
    game = ga + gb + 1
    final = facts.finals.get(game)
    if final == UNFINISHED or (final is not None and final != (a, b)):
        return False
    if facts.games is not None:
        if game > facts.games:
            return False
        if step(before, winner) is None and game < facts.games:
            return False
    return True


def games_played(state: State) -> int:
    """Games the match has had up to this state: at 0-0 after a game ended, the next
    one hasn't started."""
    ga, gb, a, b = state[:4]
    return ga + gb if (a, b) == (0, 0) and ga + gb > 0 else ga + gb + 1


def end_fits(facts: Facts | None, state: MaybeState) -> bool:
    """Does the path's last state fit the facts? (Game ends were checked as they
    happened; a finished match was checked when it finished.)"""
    if not facts or state is None:
        return True
    played = games_played(state)
    if facts.games is not None and played != facts.games:
        return False
    in_progress = played == state[0] + state[1] + 1
    final = facts.finals.get(played)
    # A final score for a game the path left unfinished: it should have ended
    return not (in_progress and final is not None and final != UNFINISHED)


def switch_probability(
    change: EndChange, switch_prior: float, switches: Switches | None
) -> float:
    if switches is not None and change in switches:
        return 1.0 if switches[change] else 0.0
    return switch_prior


def _moves(
    s: MaybeState,
    weights: list[tuple[Outcome, float]],
    switch_prior: float,
    switches: Switches | None,
    facts: Facts | None = None,
) -> Transition:
    """Each outcome to the state after it, for the Viterbi path; at an end-change
    point two branches, switched and stayed, weighted p : 1-p scaled so the likelier
    one adds nothing: choosing doesn't make the point that reaches the change less
    likely than any other point (with plain log p, a game's last point lost log 0.8,
    and match 3 ended its game one point earlier than research did). p = 1: only the
    switch, nothing added (research's arithmetic exactly). Forward-backward uses the
    true probabilities (posteriors_full)."""
    out: Transition = []
    for e, w in weights:
        t = step(s, e)
        if not game_end_fits(facts, s, e):
            w += LOG_FACT_EPS
        change = end_change(s, t)
        if change is None:
            out.append((e, w, t))
            continue
        assert t is not None
        p = switch_probability(change, switch_prior, switches)
        if p >= 1:
            out.append((e, w, flip(t)))
            continue
        likelier = max(p, 1 - p)
        if p > 0:
            out.append((e, w + math.log(p / likelier), flip(t)))
        out.append((e, w + math.log((1 - p) / likelier), t))
    return out


def _layers(
    match: Match,
    rallies: Sequence[DecoderRally],
    p_none: float,
    use_serve: bool,
    serve_eps: float,
    switch_prior: float = 1.0,
    switches: Switches | None = None,
    facts: Facts | None = None,
) -> list[Layer]:
    """Per rally two transition layers: a possible hidden point, then the rally.
    The weights depend on the state only through where team A stands and the serve it
    implies, so each rally computes them once per such combination."""
    layers: list[Layer] = []
    for rally in rallies:
        hidden_cache: dict[Side | None, list[tuple[Outcome, float]]] = {}
        played_cache: dict[
            tuple[Side, Side, Court] | None, list[tuple[Outcome, float]]
        ] = {}

        def hidden(
            s: MaybeState,
            r: DecoderRally = rally,
            cache: dict[Side | None, list[tuple[Outcome, float]]] = hidden_cache,
        ) -> Transition:
            key = None if s is None else match.side_of_a(s)
            weights = cache.get(key)
            if weights is None:
                weights = cache[key] = _hidden(match, s, r)
            return _moves(s, weights, switch_prior, switches, facts)

        def played(
            s: MaybeState,
            r: DecoderRally = rally,
            cache: dict[
                tuple[Side, Side, Court] | None, list[tuple[Outcome, float]]
            ] = played_cache,
        ) -> Transition:
            key = None if s is None else (match.side_of_a(s), *match.serve(s))
            weights = cache.get(key)
            if weights is None:
                emissions = _emissions(match, s, r, p_none, use_serve, serve_eps)
                weights = cache[key] = list(emissions.items())
            return _moves(s, weights, switch_prior, switches, facts)

        layers += [hidden, played]
    return layers


@dataclass(frozen=True)
class Step:
    """One decoded event: the state before it, the winning team (None = not a point),
    the winner's side then, and the serve the state implies (side, court)."""

    state: MaybeState
    winner: Outcome
    side: Side | None
    serve: tuple[Side, Court] | None


@dataclass(frozen=True)
class DecodedRally(Step):
    hidden: Step | None  # a missed point decoded right before this rally


def describe(match: Match, state: MaybeState, outcome: Outcome) -> Step:
    if state is None:
        return Step(state, outcome, None, None)
    side = None if outcome is None else match.side_of(outcome, state)
    return Step(state, outcome, side, match.serve(state))


DEFAULT_START = Start()


def viterbi(
    rallies: Sequence[DecoderRally],
    start: Start = DEFAULT_START,
    p_none: float = 0.05,
    use_serve: bool = True,
    serve_eps: float = 0.2,
    switch_prior: float = 1.0,
    switches: Switches | None = None,
    facts: Facts | None = None,
) -> list[DecodedRally]:
    """Most likely sequence, one DecodedRally per rally. Kept as research's dict
    version (~0.3 s for match 5): exact ties between paths do happen (match 5), and
    they must break the same way for the results to be research's. An array version
    was 2x faster and broke one differently."""
    match = Match(start)
    scores: dict[MaybeState, float] = dict.fromkeys(match.initial_states(), 0.0)
    back: list[dict[MaybeState, tuple[MaybeState, Outcome]]] = []
    for f in _layers(
        match, rallies, p_none, use_serve, serve_eps, switch_prior, switches, facts
    ):
        new: dict[MaybeState, float] = {}
        ptr: dict[MaybeState, tuple[MaybeState, Outcome]] = {}
        for s, sc in scores.items():
            for event, w, t in f(s):
                v = sc + w
                if v > new.get(t, NEG):
                    new[t], ptr[t] = v, (s, event)
        back.append(ptr)
        scores = new
    if facts:
        scores = {
            s: v + (0.0 if end_fits(facts, s) else LOG_FACT_EPS)
            for s, v in scores.items()
        }
    state = max(scores, key=lambda s: scores[s])
    steps: list[tuple[MaybeState, Outcome]] = []
    for ptr in reversed(back):
        prev, event = ptr[state]
        steps.append((prev, event))
        state = prev
    steps.reverse()
    path = []
    for k in range(0, len(steps), 2):
        (hs, he), (rs, ro) = steps[k], steps[k + 1]
        d = describe(match, rs, ro)
        hidden = describe(match, hs, he) if he is not None else None
        path.append(DecodedRally(d.state, d.winner, d.side, d.serve, hidden))
    return path


SideProbs = dict[Side | None, float]  # P(near won), P(far won), P(not a point)


class _StateSpace:
    """Every state the rules allow, numbered, with the arrays the vectorised
    forward-backward needs: where each outcome leads (staying, and switching ends when
    it reaches an end-change point) and which weights apply (they depend only on
    where team A stands and the serve the state implies)."""

    def __init__(self, match: Match) -> None:
        states: list[MaybeState] = [None]
        for ga in (0, 1):
            for gb in (0, 1):
                for a in range(30):
                    for b in range(30):
                        if game_winner(a, b) is None:
                            for server in TEAMS:
                                states += [(ga, gb, a, b, server, 0),
                                           (ga, gb, a, b, server, 1)]  # fmt: skip
        self.states = states
        self.index: dict[MaybeState, int] = {s: i for i, s in enumerate(states)}
        n = len(states)
        # Per outcome: target when staying, target when switching, end-change point
        # reached (index into END_CHANGES + 1; 0 = none)
        self.keep: dict[Team, npt.NDArray[np.int_]] = {}
        self.flipped: dict[Team, npt.NDArray[np.int_]] = {}
        self.change: dict[Team, npt.NDArray[np.int_]] = {}
        for team in TEAMS:
            keep, flipped, change = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
            for i, s in enumerate(states):
                after = step(s, team)
                point = end_change(s, after)
                keep[i] = self.index[after]
                flipped[i] = keep[i]
                if point is not None and after is not None:
                    flipped[i] = self.index[flip(after)]
                    change[i] = END_CHANGES.index(point) + 1
            self.keep[team], self.flipped[team], self.change[team] = (
                keep,
                flipped,
                change,
            )
        # A's side (0 near, 1 far; 2 = match over), and the serve key for emissions
        self.a_far = np.zeros(n, dtype=bool)
        self.hidden_key = np.full(n, 2)
        self.played_key = np.full(n, 8)
        self.hidden_rep: dict[int, MaybeState] = {2: None}
        self.played_rep: dict[int, MaybeState] = {8: None}
        for i, s in enumerate(states):
            if s is None:
                continue
            a_side = match.side_of_a(s)
            side, court = match.serve(s)
            hk = 0 if a_side == "near" else 1
            pk = hk * 4 + (0 if side == "near" else 2) + (0 if court == "L" else 1)
            self.a_far[i] = hk == 1
            self.hidden_key[i], self.played_key[i] = hk, pk
            self.hidden_rep.setdefault(hk, s)
            self.played_rep.setdefault(pk, s)


Weights = tuple[
    npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
]


def _weights(
    rep: dict[int, MaybeState],
    keys: npt.NDArray[np.int_],
    events: Callable[[MaybeState], list[tuple[Outcome, float]]],
) -> Weights:
    """Per state: the probability of outcome A, B and None (no point)."""
    table = np.zeros((max(rep) + 1, 3))
    for key, state in rep.items():
        for event, w in events(state):
            table[key, {"A": 0, "B": 1, None: 2}[event]] = math.exp(w)
    return table[keys, 0], table[keys, 1], table[keys, 2]


def _layer_weights(
    match: Match,
    space: _StateSpace,
    rallies: Sequence[DecoderRally],
    p_none: float,
    use_serve: bool,
    serve_eps: float,
) -> list[Weights]:
    """Per rally two layers: a possible hidden point, then the rally."""
    layers: list[Weights] = []
    for rally in rallies:

        def hidden(
            s: MaybeState, r: DecoderRally = rally
        ) -> list[tuple[Outcome, float]]:
            return _hidden(match, s, r)

        def played(
            s: MaybeState, r: DecoderRally = rally
        ) -> list[tuple[Outcome, float]]:
            return list(_emissions(match, s, r, p_none, use_serve, serve_eps).items())

        layers.append(_weights(space.hidden_rep, space.hidden_key, hidden))
        layers.append(_weights(space.played_rep, space.played_key, played))
    return layers


@dataclass(frozen=True)
class Posteriors:
    rallies: list[SideProbs]  # per rally: P(near won / far won / not a point)
    hidden: list[SideProbs]  # per rally: P(a missed point before it, by side)
    # Per end-change point the match reaches: P(the players switched ends there |
    # it was reached), and P(it was reached at all)
    switched: dict[EndChange, float]
    reached: dict[EndChange, float]


def posteriors_full(
    rallies: Sequence[DecoderRally],
    start: Start = DEFAULT_START,
    p_none: float = 0.05,
    use_serve: bool = True,
    serve_eps: float = 0.2,
    switch_prior: float = 1.0,
    switches: Switches | None = None,
    facts: Facts | None = None,
) -> Posteriors:
    """Forward-backward over every state the rules allow (arrays, rescaled after
    each layer: the usual scaled forward-backward): ~0.05 s for match 5's 71 rallies
    instead of research's ~1.5 s in log space over dicts, the same numbers to ~1e-15
    (the reference test allows 1e-12)."""
    match = Match(start)
    space = _StateSpace(match)
    n_states = len(space.states)
    layers = _layer_weights(match, space, rallies, p_none, use_serve, serve_eps)
    # Switch probability per end-change point (index 0: no point reached: never)
    p_switch = np.array(
        [0.0, *(switch_probability(c, switch_prior, switches) for c in END_CHANGES)]
    )
    to_flip = {team: p_switch[space.change[team]] for team in TEAMS}
    to_keep = {team: 1 - to_flip[team] for team in TEAMS}
    if facts:  # a game ending against the facts: FACT_EPS
        for team in TEAMS:
            fits = np.array(
                [
                    1.0 if game_end_fits(facts, s, team) else FACT_EPS
                    for s in space.states
                ]
            )
            to_flip[team], to_keep[team] = to_flip[team] * fits, to_keep[team] * fits

    def forward(alpha: npt.NDArray[np.float64], w: Weights) -> npt.NDArray[np.float64]:
        out = alpha * w[2]
        for team, weight in zip(TEAMS, w[:2], strict=True):
            moved = alpha * weight
            out = out + np.bincount(
                space.keep[team], weights=moved * to_keep[team], minlength=n_states
            )
            out = out + np.bincount(
                space.flipped[team], weights=moved * to_flip[team], minlength=n_states
            )
        return out

    alpha = np.zeros(n_states)
    for s in match.initial_states():
        alpha[space.index[s]] = 1.0
    fwd = [alpha]
    for w in layers:
        nxt = forward(alpha, w)
        alpha = nxt / (nxt.max() or 1.0)
        fwd.append(alpha)
    beta = np.array(  # the path's end against the facts: FACT_EPS
        [1.0 if end_fits(facts, s) else FACT_EPS for s in space.states]
    )
    per_layer: list[SideProbs] = []
    switched = np.zeros(len(END_CHANGES) + 1)
    stayed = np.zeros(len(END_CHANGES) + 1)
    for i in range(len(layers) - 1, -1, -1):
        w = layers[i]
        alpha = fwd[i]
        via: dict[Team, npt.NDArray[np.float64]] = {}
        flip_mass: dict[Team, npt.NDArray[np.float64]] = {}
        keep_mass: dict[Team, npt.NDArray[np.float64]] = {}
        for team, weight in zip(TEAMS, w[:2], strict=True):
            keep_mass[team] = alpha * weight * to_keep[team] * beta[space.keep[team]]
            flip_mass[team] = alpha * weight * to_flip[team] * beta[space.flipped[team]]
            via[team] = keep_mass[team] + flip_mass[team]
        # A's win is the near side's when A stands near; the match-over state has no A/B
        near = float(via["A"][~space.a_far].sum() + via["B"][space.a_far].sum())
        far = float(via["A"][space.a_far].sum() + via["B"][~space.a_far].sum())
        none = float((alpha * w[2] * beta).sum())
        total = near + far + none or 1.0
        per_layer.append({"near": near / total, "far": far / total, None: none / total})
        for team in TEAMS:
            change = space.change[team]
            switched += (
                np.bincount(change, weights=flip_mass[team], minlength=4) / total
            )
            stayed += np.bincount(change, weights=keep_mass[team], minlength=4) / total
        prev = w[2] * beta
        for team, weight in zip(TEAMS, w[:2], strict=True):
            prev = prev + weight * (
                to_keep[team] * beta[space.keep[team]]
                + to_flip[team] * beta[space.flipped[team]]
            )
        beta = prev / (prev.max() or 1.0)
    per_layer.reverse()
    reached = {
        c: float(switched[k + 1] + stayed[k + 1]) for k, c in enumerate(END_CHANGES)
    }
    return Posteriors(
        rallies=per_layer[1::2],
        hidden=per_layer[0::2],
        switched={
            c: float(switched[k + 1]) / reached[c]
            for k, c in enumerate(END_CHANGES)
            if reached[c] > 1e-9
        },
        reached=reached,
    )


def posteriors(
    rallies: Sequence[DecoderRally],
    start: Start = DEFAULT_START,
    p_none: float = 0.05,
    use_serve: bool = True,
    serve_eps: float = 0.2,
    switch_prior: float = 1.0,
    switches: Switches | None = None,
    facts: Facts | None = None,
) -> tuple[list[SideProbs], list[SideProbs]]:
    """Forward-backward: per rally P(near won / far won / not a point), and per rally
    P(a hidden point right before it, won by the near / far side) (key None: none)."""
    post = posteriors_full(
        rallies, start, p_none, use_serve, serve_eps, switch_prior, switches, facts
    )
    return post.rallies, post.hidden


GameResult = tuple[int, int, int, bool]  # (game number, score A, score B, finished)


def game_results(
    states: Sequence[MaybeState], winners: Sequence[Outcome]
) -> list[GameResult]:
    """[(game number, score A, score B, finished)] from a state sequence."""
    games: list[GameResult] = []
    for i, w in enumerate(winners):
        s = states[i]
        if s is None or w is None:
            continue
        ga, gb, a, b = s[:4]
        a2, b2 = (a + 1, b) if w == "A" else (a, b + 1)
        game = ga + gb + 1
        finished = game_winner(a2, b2) is not None
        if games and games[-1][0] == game:
            games[-1] = (game, a2, b2, finished)
        else:
            games.append((game, a2, b2, finished))
    return games


def path_games(path: Sequence[DecodedRally]) -> list[GameResult]:
    """Game results of a decoded path, including any hidden (missed) points."""
    flat: list[Step] = []
    for d in path:
        if d.hidden:
            flat.append(d.hidden)
        flat.append(d)
    return game_results([d.state for d in flat], [d.winner for d in flat])


def replay(
    outcomes: Sequence[Outcome],
    start: Start = DEFAULT_START,
    first: Team = "A",
    switch: bool = True,
) -> list[MaybeState]:
    """The state before each of a sequence of team outcomes, and the final state
    (len(outcomes) + 1 states), switching ends by the rules unless switch=False. For
    tests and simulations."""
    state: MaybeState = start.state(first)
    states = [state]
    for o in outcomes:
        state = advance(state, o, switch)
        states.append(state)
    return states


def path_end_changes(path: Sequence[DecodedRally]) -> list[tuple[EndChange, int, bool]]:
    """The end-change points a decoded path passes: (point, index of the first rally
    played after it, switched). A change after the path's last point isn't reported
    (nothing after it shows where anyone stands)."""
    flat: list[tuple[int, Step]] = []
    for k, d in enumerate(path):
        if d.hidden:
            flat.append((k, d.hidden))
        flat.append((k, d))
    out: list[tuple[EndChange, int, bool]] = []
    for (_, event), (k_next, following) in zip(flat, flat[1:], strict=False):
        before, after = event.state, following.state
        change = end_change(before, step(before, event.winner))
        if change is not None and before is not None and after is not None:
            out.append((change, k_next, after[5] != before[5]))
    return out


def fits_facts(path: Sequence[DecodedRally], facts: Facts | None) -> bool:
    """Did a decoded path keep every fact (no FACT_EPS used)?"""
    if not facts or not path:
        return True
    flat: list[Step] = []
    for d in path:
        if d.hidden:
            flat.append(d.hidden)
        flat.append(d)
    if not all(game_end_fits(facts, e.state, e.winner) for e in flat):
        return False
    return end_fits(facts, step(flat[-1].state, flat[-1].winner))
