"""
The review queue: one list of everything the app wasn't sure about, in match time
order, for the app's Review flow (frontend docs/design/Review*.dc.html). No database
here: crud loads the inputs (crud.review_state) and applies answers.

Where items come from:
  maybe_rally    rallies the detector showed as "maybe" (is_maybe), and rallies the
                 score decoder asks "was this a real point?" about (P(not a point) in
                 0.2-0.8); one item when both
  missed_rally   gaps where the decoder says a point is missing (P >= 0.5 or put one
                 there), and open RallySuggestions strong enough for the queue
                 (`in_queue`: players set up for a serve at least SETUP_ROOM s before
                 the next rally); one item when a suggestion lies in such a gap
The other open suggestions (candidates the classifier hid, set-ups right before the
next rally) stay out of the queue and its count: `more` lists them, strongest
evidence first, for the app's "Show more possibilities". Measured leave-one-match-out
on the 4 labeled matches (research EXPERIMENTS.md, experiment 11): of the 7 rallies
v1.1 missed, the queue's rule catches 6 with 11 items (5 junk, 0-8 per match); all
suggestions caught 7 with 96 items (89 junk).
  winner         points the decoder is less than 80 % sure of (ScoreRally.unsure)
  end_switch     "did you switch ends?" (decoder < 95 % sure, or it contradicts the
                 match setting)
  last_point     "who won the last point?" (no next serve to tell)
  final_scores   the remembered final scores don't fit any score
Scoring items only for a scored doubles match (score_status needs_check / ready):
the thresholds are the score's quick check's (app/scoring/score.py), so GET
/score/questions is this queue's scoring items as ScoreQuestions.

Remembering: an answered item goes away because the answer changes what it's built
from (a confirmed rally, a winner set by the user, a "no" for a gap...), so undoing
the answer brings it back. An IGNORED item is hidden while its fingerprint (the
evidence it was built from: times, the decoded choice) stays the same.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.models import (
    EndChange,
    ReviewChanges,
    ReviewItem,
    ReviewKind,
    ReviewOption,
    ScoreQuestion,
    ScoreShift,
    Side,
    Team,
    TimeWindow,
)

DEFAULT_NAMES: dict[Team, str] = {"near": "Side A", "far": "Side B"}  # upload form's
SERVE_SETUP_LENGTH = 6.0  # s: a serve set-up's suggested rally (the user marks it)
# s from a serve set-up to the next rally's start for the set-up to be in the queue:
# room for a rally of its own. Closer ones are mostly the players setting up for that
# next rally (experiment 11: real ones 10.1 s or more, 43 of 46 junk 7.0 s or less;
# any value 7.5-10 gives the same result there)
SETUP_ROOM = 8.0
# Clip windows, seconds around what the item is about (the design's examples)
MAYBE_PAD = 2.0
MISSED_BEFORE, MISSED_AFTER = 5.0, 15.0
END_SEEN, END_BEFORE, END_AFTER = 4.0, 8.0, 4.0  # last seconds of a rally (winner)
SWITCH_BEFORE, SWITCH_AFTER = 5.0, 10.0
END_CHANGE_WORDS: dict[EndChange, str] = {
    "after_game_1": "after game 1",
    "after_game_2": "after game 2",
    "game_3_at_11": "at 11 in game 3",
}
# Order of items at the same time: an end change before the rally after it, "real
# point?" before "who won it?", the last point after the rest of its rally
RANK: dict[ReviewKind, int] = {
    "final_scores": 0, "end_switch": 1, "missed_rally": 2, "maybe_rally": 3,
    "winner": 4, "last_point": 5,
}  # fmt: skip


@dataclass(frozen=True)
class RallyRow:
    id: int
    number: int  # 1.. in time order
    start: float
    end: float
    is_maybe: bool = False
    confidence: float | None = None


@dataclass(frozen=True)
class SuggestionRow:
    id: int
    source: str  # detector | serve_setup
    start: float
    end: float
    reason: str
    confidence: float | None = None


@dataclass(frozen=True)
class ScoreView:
    """The stored decode (ScoreResult) of a scored match."""

    rallies: Sequence[dict[str, Any]]  # ScoreRally dicts
    games: Sequence[dict[str, Any]]
    questions: Sequence[ScoreQuestion]
    near_name: str | None = None
    far_name: str | None = None
    facts_key: str = ""  # the match facts the final_scores question is about


@dataclass(frozen=True)
class ReviewIn:
    rallies: Sequence[RallyRow]  # all the video's, in time order
    suggestions: Sequence[SuggestionRow] = ()  # open ones
    duration: float | None = None
    score: ScoreView | None = None  # None: not a scored doubles match (yet)
    # Serve set-ups are only trusted in doubles (the rule was measured there);
    # otherwise they're only in `more`
    doubles: bool = True
    ignored: frozenset[tuple[str, str]] = frozenset()  # (item id, fingerprint)


@dataclass(frozen=True)
class Item:
    public: ReviewItem
    fingerprint: str
    order: tuple[float, int]
    question: ScoreQuestion | None = None  # the score quick check's question


@dataclass(frozen=True)
class Snapshot:
    """The queue and the score at one moment (before / after an edit)."""

    items: Sequence[Item] = ()
    more: Sequence[Item] = ()  # "show more possibilities" (not in the queue)
    score_rallies: Sequence[dict[str, Any]] | None = None
    games: Sequence[dict[str, Any]] | None = None
    numbers: dict[int, int] = field(default_factory=dict)  # rally id -> number


# --- Building the queue -----------------------------------------------------------


class _Builder:
    def __init__(self, r: ReviewIn) -> None:
        self.r = r
        self.by_id = {x.id: x for x in r.rallies}
        self.end_of_video = (
            r.duration
            if r.duration is not None
            else max((x.end for x in r.rallies), default=0.0) + 30.0
        )
        score = r.score
        near = score.near_name if score is not None else None
        far = score.far_name if score is not None else None
        self.names: dict[Team, str] = {
            "near": near or DEFAULT_NAMES["near"],
            "far": far or DEFAULT_NAMES["far"],
        }

    def window(self, a: float, b: float) -> TimeWindow:
        a = min(max(0.0, a), self.end_of_video)
        return TimeWindow.model_validate(
            {"from": a, "to": max(a, min(self.end_of_video, b))}
        )

    def team_options(self, sides: dict[Team, Side] | None) -> list[ReviewOption]:
        def sub(team: Team) -> str | None:
            return None if sides is None else f"{sides[team].capitalize()} side now"

        # The team on the near side now first, like the court looks on screen
        order: list[Team] = ["near", "far"]
        if sides is not None and sides["near"] == "far":
            order.reverse()
        return [ReviewOption(value=t, label=self.names[t], sub=sub(t)) for t in order]

    def neighbours(self, t: float) -> tuple[RallyRow | None, RallyRow | None]:
        before = [x for x in self.r.rallies if x.end <= t]
        after = [x for x in self.r.rallies if x.start > t]
        return (before[-1] if before else None), (after[0] if after else None)

    # --- items

    def maybe(self, rally: RallyRow, q: ScoreQuestion | None) -> Item:
        if q is not None:
            question, reason, p = "Was this a real point?", q.reason, q.probability
        else:
            question = "Was this a real rally?"
            p = None if rally.confidence is None else round(1 - rally.confidence, 4)
            reason = (
                "The rally finder wasn't sure about it"
                if rally.confidence is None
                else f"The rally finder was only {_pct(rally.confidence)} sure "
                "it's a rally"
            )
        thing = "point" if q is not None else "rally"
        options = [ReviewOption(value="real", label=f"Real {thing}", sub="Keep it")]
        if rally.is_maybe:
            options.append(ReviewOption(
                value="not_a_rally", label=f"Not a {thing}",
                sub="Remove it (warm-up, let or practice)",
            ))  # fmt: skip
        else:  # a confirmed rally: the clip stays, it just doesn't count
            options.append(ReviewOption(
                value="not_a_point", label="Not a point",
                sub="Keep the clip, no score (warm-up, let)",
            ))  # fmt: skip
        public = ReviewItem(
            id=f"maybe_rally:{rally.id}", kind="maybe_rally", at=rally.start,
            rally_id=rally.id, rally_number=rally.number,
            start=rally.start, end=rally.end,
            clip=self.window(rally.start - MAYBE_PAD, rally.end + MAYBE_PAD),
            region=self.window(rally.start, rally.end),
            question=question, reason=reason, options=options, probability=p,
            team_sides=None if q is None else q.team_sides,
        )  # fmt: skip
        fingerprint = (
            f"{rally.start:.1f}-{rally.end:.1f}"
            f"{':maybe' if rally.is_maybe else ''}{':score' if q else ''}"
        )
        return Item(public, fingerprint, (rally.start, RANK["maybe_rally"]), q)

    def missed_options(self, scored: bool) -> list[ReviewOption]:
        options = [
            ReviewOption(value="add", label="Yes, mark it", sub="Set its start and end",
                         needs_times=True),
        ]  # fmt: skip
        if scored:
            options.append(ReviewOption(
                value="point", label="A point, no clip",
                sub="It counts, but don't add a rally",
            ))  # fmt: skip
        options.append(ReviewOption(value="no", label="No rally", sub="Just a break"))
        return options

    def missed_suggestion(self, s: SuggestionRow, q: ScoreQuestion | None) -> Item:
        prev, nxt = self.neighbours(s.start)
        serve = s.start
        public = ReviewItem(
            id=f"missed_rally:s{s.id}", kind="missed_rally", at=serve,
            rally_id=None, rally_number=None,
            previous_rally_id=prev.id if prev else None,
            next_rally_id=nxt.id if nxt else None, suggestion_id=s.id,
            start=s.start, end=s.end,
            clip=self.window(serve - MISSED_BEFORE, max(serve + MISSED_AFTER, s.end + 2)),
            region=self.window(serve - 1, serve + 1),
            question="Does a rally start in this clip?",
            reason=q.reason if q is not None else s.reason,
            options=self.missed_options(q is not None),
            probability=q.probability if q is not None else s.confidence,
            team_sides=None if q is None else q.team_sides,
        )  # fmt: skip
        fingerprint = f"s{s.id}{':score' if q else ''}"
        return Item(public, fingerprint, (serve, RANK["missed_rally"]), q)

    def missed_gap(self, q: ScoreQuestion) -> Item:
        prev = self.by_id[q.previous_rally_id] if q.previous_rally_id else None
        nxt = self.by_id[q.rally_id]
        gap_start = prev.end if prev else max(0.0, nxt.start - 30)
        at = (gap_start + nxt.start) / 2
        public = ReviewItem(
            id=f"missed_rally:gap{nxt.id}", kind="missed_rally", at=at,
            rally_id=None, rally_number=None,
            previous_rally_id=prev.id if prev else None, next_rally_id=nxt.id,
            clip=self.window(gap_start - 1, nxt.start + 1),
            region=self.window(gap_start, nxt.start),
            question="Does a rally start in this clip?", reason=q.reason,
            options=self.missed_options(True), probability=q.probability,
            team_sides=q.team_sides,
        )  # fmt: skip
        fingerprint = f"{prev.id if prev else ''}-{nxt.id}"
        return Item(public, fingerprint, (at, RANK["missed_rally"]), q)

    def winner(self, row: dict[str, Any]) -> Item:
        rally = self.by_id[row["rally_id"]]
        team: Team = row["winner"]
        other: Team = "far" if team == "near" else "near"
        side: Side = row["winner_side"]
        sides: dict[Team, Side] = {
            team: side,
            other: "far" if side == "near" else "near",
        }
        public = ReviewItem(
            id=f"winner:{rally.id}", kind="winner", at=rally.start,
            rally_id=rally.id, rally_number=rally.number,
            start=rally.start, end=rally.end,
            clip=self.window(max(rally.start - 1, rally.end - END_BEFORE),
                             rally.end + END_AFTER),
            region=self.window(max(rally.start, rally.end - END_SEEN), rally.end),
            question="Who won this point?",
            reason=f"The serve after it doesn't settle it ({_pct(row['confidence'])} "
            f"sure it was {self.names[team]})",
            options=self.team_options(sides), probability=row["confidence"],
            team_sides=sides,
        )  # fmt: skip
        return Item(public, team, (rally.start, RANK["winner"]))

    def end_switch(self, q: ScoreQuestion) -> Item:
        rally = self.by_id[q.rally_id]
        assert q.change is not None
        where = END_CHANGE_WORDS[q.change]
        public = ReviewItem(
            id=f"end_switch:{q.change}", kind="end_switch", at=rally.start,
            rally_id=rally.id, rally_number=rally.number,
            clip=self.window(rally.start - SWITCH_BEFORE, rally.start + SWITCH_AFTER),
            region=self.window(rally.start - 2, rally.start + 1),
            question=f"Did you switch ends {where}?", reason=q.reason,
            options=[
                ReviewOption(value="yes", label="Yes, we switched"),
                ReviewOption(value="no", label="No, we stayed"),
            ],
            probability=q.probability, team_sides=q.team_sides, change=q.change,
        )  # fmt: skip
        switched = q.probability is not None and q.probability >= 0.5
        fingerprint = f"{rally.id}:{'switched' if switched else 'stayed'}"
        return Item(public, fingerprint, (rally.start, RANK["end_switch"]), q)

    def last_point(self, q: ScoreQuestion) -> Item:
        rally = self.by_id[q.rally_id]
        public = ReviewItem(
            id=f"last_point:{rally.id}", kind="last_point", at=rally.end,
            rally_id=rally.id, rally_number=rally.number,
            start=rally.start, end=rally.end,
            clip=self.window(max(rally.start - 1, rally.end - END_BEFORE),
                             rally.end + END_AFTER),
            region=self.window(max(rally.start, rally.end - END_SEEN), rally.end),
            question="Who won the last point?", reason=q.reason,
            options=self.team_options(q.team_sides), team_sides=q.team_sides,
        )  # fmt: skip
        return Item(public, f"{rally.end:.1f}", (rally.end, RANK["last_point"]), q)

    def final_scores(self, q: ScoreQuestion, facts_key: str) -> Item:
        rally = self.by_id[q.rally_id]
        public = ReviewItem(
            id="final_scores", kind="final_scores", at=None,
            rally_id=rally.id, rally_number=rally.number,
            clip=self.window(max(rally.start - 1, rally.end - END_BEFORE),
                             rally.end + END_AFTER),
            region=self.window(max(rally.start, rally.end - END_SEEN), rally.end),
            question="Are the final scores you entered right?", reason=q.reason,
            options=[ReviewOption(value="clear", label="Forget them",
                                  sub="Work the score out from the serves")],
            team_sides=q.team_sides,
        )  # fmt: skip
        return Item(public, facts_key, (-math.inf, RANK["final_scores"]), q)


def covered(s: SuggestionRow, rallies: Sequence[RallyRow]) -> bool:
    """A rally covers the suggestion's start or most of it (the user added it, or a
    fix moved a rally there): not shown."""
    length = max(s.end - s.start, 1e-6)
    for x in rallies:
        overlap = min(s.end, x.end) - max(s.start, x.start)
        if x.start <= s.start < x.end or overlap > length / 2:
            return True
    return False


def room(s: SuggestionRow, rallies: Sequence[RallyRow]) -> float:
    """Seconds from the suggestion's start to the next rally's (inf: none after it)."""
    return next((x.start - s.start for x in rallies if x.start > s.start), math.inf)


def in_queue(
    s: SuggestionRow, rallies: Sequence[RallyRow], doubles: bool = True
) -> bool:
    """Strong enough for the queue on its own: players set up for a serve with room
    for a rally before the next one, in a doubles match. (A suggestion inside a gap
    the score asks about joins that question's item either way.)"""
    return doubles and s.source == "serve_setup" and room(s, rallies) >= SETUP_ROOM


def evidence(s: SuggestionRow, rallies: Sequence[RallyRow]) -> tuple[int, float]:
    """Sort key for `more`, strongest first: serve set-ups (6 of the 7 measured
    misses) by their room before the next rally, then the classifier's hidden
    candidates by its p (which barely separates them: experiment 11)."""
    if s.source == "serve_setup":
        return (0, -min(room(s, rallies), 1e9))
    return (1, -(s.confidence or 0.0))


def build(r: ReviewIn) -> list[Item]:
    """The queue, in match time order, without ignored items."""
    return build_all(r)[0]


def more(r: ReviewIn) -> list[Item]:
    """Open suggestions not in the queue, strongest evidence first, without ignored
    ones: the app's "Show more possibilities"."""
    return build_all(r)[1]


def build_all(r: ReviewIn) -> tuple[list[Item], list[Item]]:
    """(the queue, the extra possibilities): see build and more."""
    b = _Builder(r)
    questions = list(r.score.questions) if r.score is not None else []
    q_of = {(q.kind, q.rally_id): q for q in questions}
    items: list[Item] = []

    for rally in r.rallies:
        q = q_of.get(("real_rally", rally.id))
        if rally.is_maybe or q is not None:
            items.append(b.maybe(rally, q))

    open_suggestions = [s for s in r.suggestions if not covered(s, r.rallies)]
    taken: set[int] = set()
    for q in questions:
        if q.kind != "missed_point":
            continue
        prev = b.by_id.get(q.previous_rally_id) if q.previous_rally_id else None
        nxt = b.by_id[q.rally_id]
        lo = prev.end if prev else -math.inf
        inside = sorted(
            (s for s in open_suggestions
             if lo <= s.start < nxt.start and s.id not in taken),
            key=lambda s: (not in_queue(s, r.rallies, r.doubles), s.source != "serve_setup",
                           s.start),
        )  # fmt: skip
        if inside:
            taken.add(inside[0].id)
            items.append(b.missed_suggestion(inside[0], q))
        else:
            items.append(b.missed_gap(q))
    rest = [s for s in open_suggestions if s.id not in taken]
    items += [
        b.missed_suggestion(s, None) for s in rest if in_queue(s, r.rallies, r.doubles)
    ]
    weaker = sorted(
        (s for s in rest if not in_queue(s, r.rallies, r.doubles)),
        key=lambda s: (evidence(s, r.rallies), s.start),
    )
    extra = [b.missed_suggestion(s, None) for s in weaker]

    if r.score is not None:
        asked = {
            q.rally_id for q in questions if q.kind in ("real_rally", "last_point")
        }
        for row in r.score.rallies:
            played = b.by_id.get(row["rally_id"])
            if (
                played is not None
                and row.get("unsure")
                and row.get("winner") is not None
                and row.get("decided_by") == "decoder"
                and not played.is_maybe
                and played.id not in asked
            ):
                items.append(b.winner(row))
    for q in questions:
        if q.kind == "switched_ends":
            items.append(b.end_switch(q))
        elif q.kind == "last_point":
            items.append(b.last_point(q))
        elif q.kind == "final_scores":
            facts_key = r.score.facts_key if r.score is not None else ""
            items.append(b.final_scores(q, facts_key))

    items.sort(key=lambda item: item.order)

    def shown(found: list[Item]) -> list[Item]:
        return [i for i in found if (i.public.id, i.fingerprint) not in r.ignored]

    return shown(items), shown(extra)


def score_questions(items: Sequence[Item]) -> list[ScoreQuestion]:
    """The score quick check's open questions (GET /score/questions), from the queue."""
    return [i.question for i in items if i.question is not None]


# --- What an edit changed ------------------------------------------------------------


def changes(
    before: Snapshot, after: Snapshot, answered: str | None = None
) -> ReviewChanges:
    """Items that are new or whose evidence changed (not the one just answered), and
    where the score moved."""
    old = {i.public.id: i.fingerprint for i in before.items}
    items = [
        i.public
        for i in after.items
        if i.public.id != answered and old.get(i.public.id) != i.fingerprint
    ]
    shifts = score_shifts(before.score_rallies, after.score_rallies)
    summary = [_shift_text(s) for s in shifts]
    games = _games_text(before.games, after.games)
    if games:
        summary.append(games)
    summary += [_item_text(i, after.numbers) for i in items]
    return ReviewChanges(items=items, score=shifts, summary=summary)


def score_shifts(
    before: Sequence[dict[str, Any]] | None, after: Sequence[dict[str, Any]] | None
) -> list[ScoreShift]:
    """Per game: the first rally (in both decodes) whose score after it changed, and
    how many points the game's total moved by its last such rally (the effect that
    stays: an earlier rally can change hands while the total moves later)."""
    if not before or not after:
        return []
    old = {r["rally_id"]: r["score"] for r in before}
    by_game: dict[int, list[dict[str, Any]]] = {}
    for row in after:
        if row["rally_id"] in old:
            by_game.setdefault(row["score"]["game"], []).append(row)
    out: list[ScoreShift] = []
    for game, rows in by_game.items():
        first = next((r for r in rows if _key(old[r["rally_id"]]) != _key(r["score"])),
                     None)  # fmt: skip
        if first is None:
            continue
        was, now = old[rows[-1]["rally_id"]], rows[-1]["score"]
        points = (
            now["near"] + now["far"] - was["near"] - was["far"]
            if was["game"] == now["game"]
            else None
        )
        out.append(ScoreShift(game=game, rally_id=first["rally_id"],
                              rally_number=first["number"], points=points))  # fmt: skip
    return out


def _key(state: dict[str, Any]) -> tuple[int, int, int]:
    return state["game"], state["near"], state["far"]


def _shift_text(s: ScoreShift) -> str:
    if s.points is None:
        return f"Game {s.game} changed from rally {s.rally_number} on"
    if s.points == 0:
        return f"Game {s.game}: points changed hands from rally {s.rally_number} on"
    n = abs(s.points)
    return (
        f"Game {s.game} shifted by {n} point{'s' if n > 1 else ''} from rally "
        f"{s.rally_number} on"
    )


def _games_text(
    before: Sequence[dict[str, Any]] | None, after: Sequence[dict[str, Any]] | None
) -> str | None:
    if not before or not after:
        return None

    def show(games: Sequence[dict[str, Any]]) -> str:
        return ", ".join(f"{g['near']}-{g['far']}" for g in games)

    was, now = show(before), show(after)
    return None if was == now else f"Score now {now} (was {was})"


def _item_text(item: ReviewItem, numbers: dict[int, int]) -> str:
    n = item.rally_number
    match item.kind:
        case "maybe_rally":
            return f"Check whether rally {n} was a real point"
        case "missed_rally" if item.team_sides:  # the score says a point is missing
            a = numbers.get(item.previous_rally_id or -1)
            b = numbers.get(item.next_rally_id or -1)
            where = f"between rallies {a} and {b}" if a and b else "there"
            return f"The serves suggest a point was played {where}"
        case "missed_rally":
            return f"Possibly a missed rally at {_clock(item.at or 0.0)}"
        case "winner":
            return f"Check who won rally {n}"
        case "end_switch":
            return item.question.replace(
                "Did you switch", "Check whether you switched"
            ).rstrip("?")
        case "last_point":
            return "Check who won the last point"
        case _:
            return "The score doesn't add up with the final scores you entered"


def _pct(p: float) -> str:
    return f"{round(100 * p)}%"


def _clock(t: float) -> str:
    m, s = divmod(int(t), 60)
    return f"{m}:{s:02d}"
