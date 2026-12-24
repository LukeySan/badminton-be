"""app/review.py without a database: merging the detector's and the score's views of
the same rally or gap, covered suggestions, ignored items, ordering, clamping, and
the change summary."""

from typing import Any

from app import review
from app.models import ScoreQuestion
from app.review import RallyRow, ReviewIn, ScoreView, Snapshot, SuggestionRow

RALLIES = [
    RallyRow(1, 1, 10.0, 18.0),
    RallyRow(2, 2, 30.0, 38.0, is_maybe=True, confidence=0.5),
    RallyRow(3, 3, 80.0, 88.0),
    RallyRow(4, 4, 100.0, 108.0),
]
SIDES: dict[str, str] = {"near": "far", "far": "near"}  # teams changed ends


def question(kind: str, rally_id: int, **extra: Any) -> ScoreQuestion:
    return ScoreQuestion.model_validate({
        "id": f"{kind}:{rally_id}", "kind": kind, "rally_id": rally_id,
        "rally_number": rally_id, "loop_start": 0.0, "loop_end": 1.0,
        "reason": f"{kind} reason", "probability": 0.6, "team_sides": SIDES, **extra,
    })  # fmt: skip


def score(*questions: ScoreQuestion, rallies: Any = ()) -> ScoreView:
    return ScoreView(rallies=list(rallies), games=[], questions=list(questions),
                     near_name="Britney & Mai")  # fmt: skip


def ids(items: list[review.Item]) -> list[str]:
    return [i.public.id for i in items]


def test_a_maybe_the_score_also_asks_about_is_one_item() -> None:
    items = review.build(ReviewIn(RALLIES, score=score(question("real_rally", 2))))
    (item,) = items
    assert item.public.id == "maybe_rally:2"
    assert item.public.question == "Was this a real point?"
    assert item.public.reason == "real_rally reason"
    # Still a maybe: "no" deletes it
    assert [o.value for o in item.public.options] == ["real", "not_a_rally"]
    assert item.question is not None and item.question.id == "real_rally:2"
    assert review.score_questions(items) == [item.question]


def test_a_suggestion_in_the_scores_missed_gap_is_one_item() -> None:
    """Two suggestions in the gap: the serve set-up takes the score's question (it
    says where the serve was); the other, a hidden candidate, waits in `more`."""
    suggestions = [
        SuggestionRow(7, "detector", 45.0, 48.0, "Shuttle in play"),
        SuggestionRow(8, "serve_setup", 60.0, 66.0, "Players set up for a serve here"),
    ]
    missed = question("missed_point", 3, previous_rally_id=2)
    items, extra = review.build_all(
        ReviewIn(RALLIES, suggestions, 200.0, score(missed))
    )
    assert ids(items) == ["maybe_rally:2", "missed_rally:s8"]
    assert ids(extra) == ["missed_rally:s7"]
    s7, s8 = extra[0].public, items[1].public
    assert (s7.reason, s7.team_sides, [o.value for o in s7.options]) == (
        "Shuttle in play", None, ["add", "no"],
    )  # fmt: skip
    assert (s8.reason, s8.probability, [o.value for o in s8.options]) == (
        "missed_point reason", 0.6, ["add", "point", "no"],
    )  # fmt: skip
    assert (s8.previous_rally_id, s8.next_rally_id) == (2, 3)
    assert items[1].question == missed


def test_covered_suggestions_and_ignored_items_are_left_out() -> None:
    suggestions = [
        SuggestionRow(1, "detector", 11.0, 14.0, "inside rally 1"),
        SuggestionRow(2, "detector", 77.0, 85.0, "mostly rally 3"),
        SuggestionRow(3, "detector", 90.0, 92.0, "free"),
    ]
    items, extra = review.build_all(ReviewIn(RALLIES, suggestions, 200.0))
    assert (ids(items), ids(extra)) == (["maybe_rally:2"], ["missed_rally:s3"])
    ignored = frozenset({(i.public.id, i.fingerprint) for i in [*items, *extra]})
    assert review.build_all(ReviewIn(RALLIES, suggestions, 200.0, ignored=ignored)) == (
        [], [],
    )  # fmt: skip
    # Different evidence: a maybe with new times isn't the ignored one
    moved = [RALLIES[0], RallyRow(2, 2, 31.0, 38.0, is_maybe=True), *RALLIES[2:]]
    assert ids(review.build(ReviewIn(moved, ignored=ignored))) == ["maybe_rally:2"]


def test_order_names_and_sides() -> None:
    """At the same rally: the end switch, then "real point?", then "who won?"; the
    team standing near now is listed first; a missing name is the upload form's."""
    rallies = [RallyRow(1, 1, 3.0, 9.0), RallyRow(2, 2, 20.0, 28.0)]
    rows = [
        {"rally_id": 1, "number": 1, "winner": "far", "winner_side": "near",
         "unsure": True, "decided_by": "decoder", "confidence": 0.61},
        {"rally_id": 2, "number": 2, "winner": "near", "winner_side": "far",
         "unsure": True, "decided_by": "user", "confidence": 1.0},
    ]  # fmt: skip
    view = score(
        question("switched_ends", 1, change="after_game_1", probability=0.3),
        question("last_point", 2),
        question("final_scores", 2),
        rallies=rows,
    )
    items = review.build(ReviewIn(rallies, duration=30.0, score=view))
    assert ids(items) == [
        "final_scores", "end_switch:after_game_1", "winner:1", "last_point:2",
    ]  # fmt: skip
    switch, winner, last = (i.public for i in items[1:])
    assert switch.clip.from_ == 0.0  # clamped to the video
    assert items[1].fingerprint == "1:stayed"
    assert (
        winner.reason == "The serve after it doesn't settle it (61% sure it was Side B)"
    )
    assert [(o.label, o.sub) for o in winner.options] == [
        ("Side B", "Near side now"), ("Britney & Mai", "Far side now"),
    ]  # fmt: skip
    assert last.clip.to == 30.0
    assert [o.label for o in last.options] == ["Side B", "Britney & Mai"]


def test_change_summary() -> None:
    def row(rally_id: int, game: int, near: int, far: int) -> dict[str, Any]:
        return {"rally_id": rally_id, "number": rally_id,
                "score": {"game": game, "near": near, "far": far}}  # fmt: skip

    before = [row(1, 1, 21, 19), row(2, 2, 1, 0), row(3, 2, 2, 0), row(4, 2, 2, 1)]
    after = [row(1, 1, 20, 21), row(2, 1, 21, 21), row(3, 2, 1, 0), row(4, 2, 1, 1)]
    shifts = review.score_shifts(before, after)
    assert [(s.game, s.rally_id, s.points) for s in shifts] == [
        (1, 1, None),  # rally 2 is still in game 1 now: the game boundary moved
        (2, 3, -1),
    ]
    games = [{"near": 21, "far": 19}, {"near": 2, "far": 1}]
    changed = review.changes(
        Snapshot(score_rallies=before, games=games),
        Snapshot(score_rallies=after, games=[{"near": 22, "far": 20}]),
    )
    assert changed.summary == [
        "Game 1 changed from rally 1 on",
        "Game 2 shifted by 1 point from rally 3 on",
        "Score now 22-20 (was 21-19, 2-1)",
    ]
    assert review.score_shifts(None, after) == []


def test_change_notice_lines_per_kind() -> None:
    suggestions = [SuggestionRow(5, "serve_setup", 125.0, 131.0, "Set up")]
    view = score(
        question("missed_point", 3, previous_rally_id=2),
        question("switched_ends", 4, change="game_3_at_11"),
        question("last_point", 4),
        question("final_scores", 4),
        rallies=[{"rally_id": 1, "number": 1, "winner": "near", "winner_side": "near",
                  "unsure": True, "decided_by": "decoder", "confidence": 0.7}],
    )  # fmt: skip
    after = review.build(ReviewIn(RALLIES, suggestions, 200.0, view))
    numbers = {r.id: r.number for r in RALLIES}
    changed = review.changes(Snapshot(), Snapshot(items=after, numbers=numbers))
    assert changed.summary == [
        "The score doesn't add up with the final scores you entered",
        "Check who won rally 1",
        "Check whether rally 2 was a real point",
        "The serves suggest a point was played between rallies 2 and 3",
        "Check whether you switched ends at 11 in game 3",
        "Check who won the last point",
        "Possibly a missed rally at 2:05",
    ]
    # The item just answered isn't news
    again = review.changes(Snapshot(), Snapshot(items=after), answered="final_scores")
    assert "final_scores" not in [i.id for i in again.items]


def test_which_suggestions_are_in_the_queue_and_the_order_of_the_rest() -> None:
    """Set-ups at least SETUP_ROOM s before the next rally (or after the last) are in
    the queue; the rest are ranked: set-ups by their room, then hidden candidates by
    the classifier's p."""
    rallies = [RallyRow(1, 1, 10.0, 18.0), RallyRow(2, 2, 40.0, 48.0)]
    suggestions = [
        SuggestionRow(1, "serve_setup", 32.0, 38.0, "set up", None),  # exactly 8 s
        SuggestionRow(2, "serve_setup", 33.0, 39.0, "set up", None),  # 7 s
        SuggestionRow(3, "serve_setup", 35.0, 39.0, "set up", None),  # 5 s
        SuggestionRow(4, "detector", 20.0, 22.0, "hidden", 0.01),
        SuggestionRow(5, "detector", 25.0, 27.0, "hidden", 0.15),
        SuggestionRow(6, "serve_setup", 60.0, 66.0, "set up", None),  # after the last
        SuggestionRow(7, "detector", 70.0, 72.0, "hidden", None),
    ]
    assert [review.in_queue(s, rallies) for s in suggestions] == [
        True, False, False, False, False, True, False,
    ]  # fmt: skip
    items, extra = review.build_all(ReviewIn(rallies, suggestions, 100.0))
    assert ids(items) == ["missed_rally:s1", "missed_rally:s6"]
    assert ids(extra) == [f"missed_rally:s{k}" for k in (2, 3, 5, 4, 7)]
    assert review.more(ReviewIn(rallies, suggestions, 100.0)) == extra
