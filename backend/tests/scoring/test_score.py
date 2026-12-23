"""score.compute: decoded points, score after each, questions, answers, evidence."""

import dataclasses

from app.models import Team
from app.scoring.score import (
    EvidenceIn,
    GapIn,
    MatchIn,
    RallyIn,
    compute,
    needs_evidence,
    usable_evidence,
)
from tests.scoring.builder import build

W: list[Team | None] = ["near", "near", "far", "near", "far", "far", "near", "near"]


def match(
    rallies: list[RallyIn], evidence: dict[int, EvidenceIn], **kwargs: object
) -> MatchIn:
    args: dict[str, object] = {
        "rallies": rallies,
        "start_id": rallies[0].id,
        "end_id": rallies[-1].id,
        "evidence": evidence,
        "duration": 600.0,
    }
    args.update(kwargs)
    return MatchIn(**args)  # type: ignore[arg-type]


def test_clear_serves_give_every_winner_and_the_score_after_each() -> None:
    rallies, evidence = build(W)
    c = compute(match(rallies, evidence))
    assert [r.winner for r in c.rallies] == W
    assert [(r.score.near, r.score.far, r.score.server) for r in c.rallies] == [
        (1, 0, "near"), (2, 0, "near"), (2, 1, "far"), (3, 1, "near"),
        (3, 2, "far"), (3, 3, "far"), (4, 3, "near"), (5, 3, "near"),
    ]  # fmt: skip
    assert c.first_server == "near"
    assert [(g.game, g.near, g.far, g.finished) for g in c.games] == [(1, 5, 3, False)]
    assert all(not r.unsure for r in c.rallies[:-1])
    assert c.missed_points == [] and c.evidence_missing == 0
    # The last point has no next serve: the one question
    assert [(q.kind, q.rally_id) for q in c.questions] == [("last_point", 8)]
    last = c.questions[0]
    assert last.reason == "No next serve to show who won it"
    assert last.loop_end == rallies[-1].end + 2
    assert last.team_sides == {"near": "near", "far": "far"}


def test_last_point_answer_closes_the_question() -> None:
    rallies, evidence = build(W)
    rallies[-1] = dataclasses.replace(rallies[-1], winner="far")
    c = compute(match(rallies, evidence))
    assert c.questions == []
    assert c.rallies[-1].winner == "far" and c.rallies[-1].decided_by == "user"
    assert (c.rallies[-1].score.near, c.rallies[-1].score.far) == (4, 4)


def test_a_missed_point_is_found_from_the_serves_and_asked_about() -> None:
    rallies, evidence = build(W, hidden=[4])  # the 5th point has no chapter
    c = compute(match(rallies, evidence))
    assert [(m.before_rally_id, m.winner, m.confirmed) for m in c.missed_points] == [
        (5, "far", False)
    ]
    assert (c.missed_points[0].score.near, c.missed_points[0].score.far) == (3, 2)
    assert c.rallies[-1].score.far == 3  # the missed point counts
    q = c.questions[0]
    assert (q.kind, q.rally_id, q.previous_rally_id) == ("missed_point", 5, 4)
    assert q.reason == "32-second gap with two serve set-ups"
    assert (q.loop_start, q.loop_end) == (rallies[3].end, rallies[4].start)
    assert q.probability is not None and q.probability >= 0.5

    # "Yes" (in the middle of that gap): confirmed, no question
    t = (rallies[3].end + rallies[4].start) / 2
    c = compute(match(rallies, evidence, gaps=[GapIn(t, True, "far")]))
    assert [(m.winner, m.confirmed) for m in c.missed_points] == [("far", True)]
    assert [q.kind for q in c.questions] == ["last_point"]
    # "No": no point there, whatever the serves say
    c = compute(match(rallies, evidence, gaps=[GapIn(t, False)]))
    assert c.missed_points == []
    assert "missed_point:5" not in {q.id for q in c.questions}


def test_a_gap_answer_inside_a_rally_is_ignored() -> None:
    rallies, evidence = build(W, hidden=[4])
    inside = (rallies[3].start + rallies[3].end) / 2
    c = compute(match(rallies, evidence, gaps=[GapIn(inside, False)]))
    assert [m.before_rally_id for m in c.missed_points] == [5]


def fake_between(
    rallies: list[RallyIn], evidence: dict[int, EvidenceIn], k: int
) -> list[RallyIn]:
    """A short chapter with nobody set for a serve, right after rallies[k]."""
    fake = RallyIn(
        id=99, start=rallies[k].end + 4, end=rallies[k].end + 5.2, confidence=0.6
    )
    after = evidence[rallies[k + 1].id]
    evidence[99] = dataclasses.replace(
        after, start=fake.start, end=fake.end, prev_end=rallies[k].end, setup_windows=0
    )
    return [*rallies[: k + 1], fake, *rallies[k + 1 :]]


def test_a_doubtful_rally_is_asked_about_in_time_order() -> None:
    rallies, evidence = build(W)
    with_fake = fake_between(rallies, evidence, 2)
    c = compute(match(with_fake, evidence))
    assert [q.id for q in c.questions] == ["real_rally:99", "last_point:8"]
    q = c.questions[0]
    assert q.reason == "Only 1.2 seconds long, and nobody seemed set for a serve"
    assert q.probability is not None and 0.2 <= q.probability < 0.8
    assert (q.loop_start, q.loop_end) == (with_fake[3].start - 1, with_fake[3].end + 1)
    assert q.rally_number == 4  # its number in the video's list

    # "Not a point": the chapter stays, it doesn't count, the question is gone
    with_fake[3] = dataclasses.replace(with_fake[3], counts=False)
    c = compute(match(with_fake, evidence))
    fake = c.rallies[3]
    assert (fake.counts, fake.winner, fake.decided_by) == (False, None, "user")
    assert (fake.score.near, fake.score.far) == (2, 1)  # unchanged by it
    assert [q.kind for q in c.questions] == ["last_point"]
    assert [r.winner for r in c.rallies if r.rally_id != 99] == W


def test_a_flipped_point_moves_every_score_after_it() -> None:
    rallies, evidence = build(W)
    before = compute(match(rallies, evidence))
    rallies[2] = dataclasses.replace(rallies[2], winner="near")  # was far's
    after = compute(match(rallies, evidence))
    assert after.rallies[2].winner == "near" and after.rallies[2].decided_by == "user"
    assert [r.winner for r in after.rallies[:2]] == W[:2]  # before it: unchanged
    assert (after.rallies[2].score.near, after.rallies[2].score.far) == (3, 0)
    assert after.rallies[-1].score.near == before.rallies[-1].score.near + 1


def test_only_the_match_counts_and_numbers_stay_the_videos() -> None:
    rallies, evidence = build(W)
    c = compute(match(rallies, evidence, start_id=3, end_id=6))
    assert [r.rally_id for r in c.rallies] == [3, 4, 5, 6]
    assert [r.number for r in c.rallies] == [3, 4, 5, 6]
    assert (c.rallies[0].score.near, c.rallies[0].score.far) in ((1, 0), (0, 1))


def test_first_server_given_by_the_user() -> None:
    rallies, _ = build(W)
    c = compute(match(rallies, {}, first_server="far"))
    assert c.first_server == "far"
    assert c.evidence_missing == len(rallies)


def test_evidence_for_other_times_is_partly_or_not_used() -> None:
    rallies, evidence = build(W)
    assert needs_evidence(rallies, evidence) == []
    moved = dataclasses.replace(rallies[2], start=rallies[2].start + 1)
    changed = [*rallies[:2], moved, *rallies[3:]]
    assert needs_evidence(changed, evidence) == [3]
    usable = usable_evidence(changed, 2, evidence[3])
    assert usable is not None and usable.p_near_serves is None  # serve window moved
    assert usable.q_near_landing == 0.5  # same end: the landing still holds
    # The rally before ends later: the gap scan is out of date, the serve isn't
    longer = dataclasses.replace(rallies[1], end=rallies[1].end + 1)
    changed = [rallies[0], longer, *rallies[2:]]
    assert needs_evidence(changed, evidence) == [2, 3]
    usable = usable_evidence(changed, 2, evidence[3])
    assert usable is not None and usable.p_near_serves is not None
    assert usable.gap_setups is None
    assert usable_evidence(rallies, 0, None) is None
    assert needs_evidence(rallies, {}) == [r.id for r in rallies]
