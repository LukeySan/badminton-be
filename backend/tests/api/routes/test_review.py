"""The review queue through the API: what's in it and in which order, answering each
kind through the existing paths (with their training labels), adding a marked missed
rally, change notices after edits (deleting a real rally), ignoring, and a video
without scoring getting only rally items."""

import uuid
from typing import Any

from fastapi.testclient import TestClient
from sqlmodel import Session, col, select

from app import crud
from app.core.config import settings
from app.models import (
    Correction,
    Rally,
    RallyEvidence,
    RallySuggestion,
    ReviewMark,
    ScoreAnswer,
    ScoreGap,
    Video,
)
from tests.api.routes.test_score import GAMES, W, make_video, patch, set_bounds

API = settings.API_V1_STR
SHUTTLE = "Shuttle in play, but we weren't sure"


def review_url(video_id: uuid.UUID, path: str = "") -> str:
    return f"{API}/videos/{video_id}/review{path}"


def queue(client: TestClient, h: dict[str, str], video_id: uuid.UUID) -> Any:
    r = client.get(review_url(video_id), headers=h)
    assert r.status_code == 200, r.text
    return r.json()


def answer(
    client: TestClient,
    h: dict[str, str],
    video_id: uuid.UUID,
    item_id: str,
    **body: Any,
) -> Any:
    return client.post(review_url(video_id, f"/{item_id}/answer"), headers=h, json=body)


def more(client: TestClient, h: dict[str, str], video_id: uuid.UUID) -> Any:
    r = client.get(review_url(video_id, "/more"), headers=h)
    assert r.status_code == 200, r.text
    return r.json()


def item(data: Any, item_id: str) -> Any:
    return next(i for i in data["data"] if i["id"] == item_id)


def rows(db: Session, video_id: uuid.UUID) -> dict[int, Rally]:
    db.expire_all()
    return {
        r.id: r
        for r in db.exec(select(Rally).where(col(Rally.video_id) == video_id))
        if r.id is not None
    }


def suggest(
    db: Session, video_id: uuid.UUID, start: float, end: float, source: str = "detector"
) -> int:
    s = RallySuggestion(
        video_id=video_id, source=source, start=start, end=end, confidence=0.1,
        reason=SHUTTLE if source == "detector" else crud.SERVE_SETUP_REASON,
    )  # fmt: skip
    db.add(s)
    db.commit()
    assert s.id is not None
    return s.id


def make_maybe(db: Session, rally_id: int, confidence: float = 0.6) -> None:
    rally = db.get(Rally, rally_id)
    assert rally
    rally.is_maybe, rally.confidence = True, confidence
    db.add(rally)
    db.commit()


def make_short(db: Session, video_id: uuid.UUID, ids: list[int], k: int) -> None:
    """Rally k cut to 1 s with nobody set for a serve: a "real point?" question."""
    rally = db.get(Rally, ids[k])
    assert rally
    rally.end = rally.start + 1.0
    evidence = {
        e.rally_id: e
        for e in db.exec(
            select(RallyEvidence).where(col(RallyEvidence.video_id) == video_id)
        )
    }
    evidence[ids[k]].end, evidence[ids[k]].setup_windows = rally.end, 0
    evidence[ids[k + 1]].prev_end = rally.end
    db.add_all([rally, evidence[ids[k]], evidence[ids[k + 1]]])
    db.commit()


def make_blind(db: Session, rally_id: int) -> None:
    """Rally's serve not seen: the point before it becomes unsure."""
    evidence = db.get(RallyEvidence, rally_id)
    assert evidence
    evidence.p_near_serves = evidence.p_far_court_right = None
    db.add(evidence)
    db.commit()


def long_video(db: Session, video_id: uuid.UUID) -> None:
    video = db.get(Video, video_id)
    assert video
    video.duration = 1200.0
    db.add(video)
    db.commit()


# --- What's in the queue ---------------------------------------------------------------


def test_queue_of_a_scored_match_in_match_time_order(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """Two games, players stayed put after game 1, a missed point, a hidden serve,
    a maybe rally and a serve set-up with room for a rally: every kind, in match time
    order. A weaker suggestion (a candidate the classifier hid) waits in /more."""
    h = normal_user_token_headers
    video_id, ids = make_video(db, GAMES, hidden=(5,), stays=("after_game_1",))
    long_video(db, video_id)
    make_blind(db, ids[9])
    make_maybe(db, ids[19])
    prev_end = rows(db, video_id)[ids[29]].end
    gap_middle = (prev_end + rows(db, video_id)[ids[30]].start) / 2
    suggestion = suggest(db, video_id, prev_end + 1, prev_end + 7, "serve_setup")
    hidden = suggest(db, video_id, gap_middle, gap_middle + 2)
    set_bounds(client, h, video_id, ids)

    data = queue(client, h, video_id)
    got = [i["id"] for i in data["data"]]
    assert got == [
        f"winner:{ids[4]}",  # next to the missed point
        f"missed_rally:gap{ids[5]}",
        f"winner:{ids[8]}",  # rally 10's serve wasn't seen
        f"maybe_rally:{ids[19]}",
        f"missed_rally:s{suggestion}",
        f"winner:{ids[30]}", f"winner:{ids[32]}",  # unsure around the end change
        "end_switch:after_game_1",
        f"winner:{ids[36]}",
        f"last_point:{ids[-1]}",
    ]  # fmt: skip
    assert (data["count"], data["more_count"]) == (len(got), 1)
    times = [i["at"] for i in data["data"]]
    assert times == sorted(times)

    maybe = item(data, f"maybe_rally:{ids[19]}")
    assert (maybe["kind"], maybe["rally_number"], maybe["start"], maybe["end"]) == (
        "maybe_rally", 20, 410.0, 418.0,
    )  # fmt: skip
    assert (maybe["clip"], maybe["region"]) == (
        {"from": 408.0, "to": 420.0},  # the whole rally, 2 s each side
        {"from": 410.0, "to": 418.0},
    )
    assert maybe["question"] == "Was this a real rally?"
    assert maybe["reason"] == "The rally finder was only 60% sure it's a rally"
    assert [o["value"] for o in maybe["options"]] == ["real", "not_a_rally"]

    gap = item(data, f"missed_rally:gap{ids[5]}")
    assert (gap["previous_rally_id"], gap["next_rally_id"], gap["start"]) == (
        ids[4], ids[5], None,
    )  # fmt: skip
    assert gap["region"] == {"from": 98.0, "to": 130.0}  # the gap
    assert gap["reason"] == "32-second gap with two serve set-ups"
    assert [(o["value"], o["needs_times"]) for o in gap["options"]] == [
        ("add", True), ("point", False), ("no", False),
    ]  # fmt: skip

    sugg = item(data, f"missed_rally:s{suggestion}")
    serve = prev_end + 1
    assert sugg["suggestion_id"] == suggestion
    assert sugg["region"] == {"from": serve - 1, "to": serve + 1}
    assert sugg["clip"] == {"from": serve - 5, "to": serve + 15}
    assert sugg["reason"] == crud.SERVE_SETUP_REASON
    assert [o["value"] for o in sugg["options"]] == ["add", "no"]  # no score here

    extra = more(client, h, video_id)
    assert (extra["count"], [i["id"] for i in extra["data"]]) == (
        1, [f"missed_rally:s{hidden}"],
    )  # fmt: skip
    (weak,) = extra["data"]
    assert (weak["reason"], weak["probability"], weak["start"]) == (
        SHUTTLE, 0.1, gap_middle,
    )  # fmt: skip

    winner = item(data, f"winner:{ids[8]}")
    assert winner["question"] == "Who won this point?"
    assert winner["region"] == {"from": 194.0, "to": 198.0}  # its last 4 seconds
    assert winner["reason"].startswith("The serve after it doesn't settle it (")
    assert [(o["value"], o["label"], o["sub"]) for o in winner["options"]] == [
        ("near", "Britney & Mai", "Near side now"),
        ("far", "Ken & Joe", "Far side now"),
    ]

    switch = item(data, "end_switch:after_game_1")
    start = rows(db, video_id)[ids[35]].start  # game 2's first (a point is hidden)
    assert (switch["rally_id"], switch["change"]) == (ids[35], "after_game_1")
    assert switch["question"] == "Did you switch ends after game 1?"
    assert switch["region"] == {"from": start - 2, "to": start + 1}  # first serve
    assert [o["value"] for o in switch["options"]] == ["yes", "no"]

    last = item(data, f"last_point:{ids[-1]}")
    assert last["question"] == "Who won the last point?"
    assert last["at"] == rows(db, video_id)[ids[-1]].end

    # The quick check is the queue's scoring items
    questions = client.get(f"{API}/videos/{video_id}/score/questions", headers=h)
    assert [q["id"] for q in questions.json()["data"]] == [
        f"missed_point:{ids[5]}", "switched_ends:after_game_1", f"last_point:{ids[-1]}",
    ]  # fmt: skip


def test_real_point_question_and_final_scores_items(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    h = normal_user_token_headers
    video_id, ids = make_video(db, W)
    make_short(db, video_id, ids, 1)
    set_bounds(client, h, video_id, ids)
    data = queue(client, h, video_id)
    assert [i["id"] for i in data["data"]] == [
        f"maybe_rally:{ids[1]}", f"last_point:{ids[-1]}",
    ]  # fmt: skip
    real = data["data"][0]
    assert real["question"] == "Was this a real point?"
    assert real["reason"] == "Only 1.0 seconds long, and nobody seemed set for a serve"
    # A confirmed rally: "not a point" keeps the clip
    assert [o["value"] for o in real["options"]] == ["real", "not_a_point"]

    # Final scores that no score fits: asked first
    r = patch(
        client, h, video_id, games_played=1, final_scores=[{"near": 21, "far": 3}]
    )
    assert r.status_code == 200
    assert [i["id"] for i in r.json()["review_changes"]["items"]] == ["final_scores"]
    data = queue(client, h, video_id)
    first = data["data"][0]
    assert (first["id"], first["at"], first["rally_id"]) == (
        "final_scores",
        None,
        ids[-1],
    )
    assert [o["value"] for o in first["options"]] == ["clear"]


def test_a_video_without_scoring_gets_only_rally_items(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """The same match with a missed point, but score tracking off: maybes and
    suggestions only (no serve set-ups without scoring: the classifier's hidden
    candidates wait in /more). Turning it on brings the scoring items, as a change."""
    h = normal_user_token_headers
    video_id, ids = make_video(db, W, hidden=(4,), track_score=False)
    make_maybe(db, ids[2], 0.4)
    suggestion = suggest(db, video_id, 159.0, 163.0)
    data = queue(client, h, video_id)
    assert [i["id"] for i in data["data"]] == [f"maybe_rally:{ids[2]}"]
    assert data["more_count"] == 1
    extra = more(client, h, video_id)["data"]
    assert [i["id"] for i in extra] == [f"missed_rally:s{suggestion}"]
    assert {i["team_sides"] for i in [*data["data"], *extra]} == {None}

    r = patch(client, h, video_id, track_score=True)
    assert r.status_code == 200
    assert r.json()["review_changes"] == {"items": [], "score": [], "summary": []}
    # Scoring needs the match's first and last rally first
    assert [i["kind"] for i in queue(client, h, video_id)["data"]] == ["maybe_rally"]
    r = patch(client, h, video_id, match_start_rally_id=ids[0],
              match_end_rally_id=ids[-1])  # fmt: skip
    new = {i["kind"] for i in r.json()["review_changes"]["items"]}
    assert {"last_point", "missed_rally"} <= new
    assert len(queue(client, h, video_id)["data"]) > 2


def test_review_needs_a_video_that_isnt_processing(
    client: TestClient,
    normal_user_token_headers: dict[str, str],
    superuser_token_headers: dict[str, str],
    db: Session,
) -> None:
    video_id, _ = make_video(db, status="processing")
    r = client.get(review_url(video_id), headers=normal_user_token_headers)
    assert r.status_code == 409
    r = client.get(review_url(video_id, "/more"), headers=normal_user_token_headers)
    assert r.status_code == 409
    r = client.get(review_url(uuid.uuid4(), "/more"), headers=normal_user_token_headers)
    assert r.status_code == 404
    r = client.get(review_url(uuid.uuid4()), headers=normal_user_token_headers)
    assert r.status_code == 404
    other, _ = make_video(db, owner_email=settings.FIRST_SUPERUSER)
    r = client.get(review_url(other), headers=normal_user_token_headers)
    assert r.status_code == 404
    assert (
        client.get(review_url(other), headers=superuser_token_headers).status_code
        == 200
    )


def test_weaker_possibilities_wait_in_more_strongest_first(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """Serve set-ups with room for a rally before the next one are in the queue;
    set-ups right before the next rally (that rally's own serve, mostly) and the
    classifier's hidden candidates are in /more: set-ups first (further from the next
    rally first), then candidates by the classifier's p. A rally fix that makes room
    moves one into the queue, as a change. Answering and ignoring work from /more."""
    h = normal_user_token_headers
    video_id, ids = make_video(db, W, track_score=False)  # rally 3: 50-58, 4: 70-78
    queued = suggest(db, video_id, 60.0, 66.0, "serve_setup")  # 10 s before 70
    close = suggest(db, video_id, 63.0, 69.0, "serve_setup")  # 7 s
    closer = suggest(db, video_id, 65.0, 69.0, "serve_setup")  # 5 s
    weak = suggest(db, video_id, 40.0, 43.0)  # confidence 0.1
    strong = suggest(db, video_id, 100.0, 103.0)
    row = db.get(RallySuggestion, strong)
    assert row
    row.confidence = 0.15
    db.add(row)
    db.commit()

    data = queue(client, h, video_id)
    assert [i["id"] for i in data["data"]] == [f"missed_rally:s{queued}"]
    assert data["more_count"] == 4
    assert [i["suggestion_id"] for i in more(client, h, video_id)["data"]] == [
        close, closer, strong, weak,
    ]  # fmt: skip

    # Rally 4 now starts later: 63's set-up has room, and comes up as a change
    r = client.put(f"{API}/videos/{video_id}/rallies/{ids[3]}", headers=h,
                   json={"start": 72.0, "end": 78.0})  # fmt: skip
    assert [i["id"] for i in r.json()["review_changes"]["items"]] == [
        f"missed_rally:s{close}"
    ]

    # /more items take answers and ignores like queue items
    r = answer(client, h, video_id, f"missed_rally:s{weak}", answer="add", start=39.0,
               end=45.0)  # fmt: skip
    assert r.status_code == 200, r.text
    assert r.json()["more_count"] == 2
    r = client.post(review_url(video_id, "/ignore"), headers=h,
                    json={"item_ids": [f"missed_rally:s{strong}"]})  # fmt: skip
    assert r.status_code == 200 and r.json()["more_count"] == 1
    assert [i["suggestion_id"] for i in more(client, h, video_id)["data"]] == [closer]


# --- Answers ------------------------------------------------------------------------


def test_answering_maybe_rallies(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    h = normal_user_token_headers
    video_id, ids = make_video(db, W, track_score=False)
    make_maybe(db, ids[2])
    make_maybe(db, ids[5])
    r = answer(client, h, video_id, f"maybe_rally:{ids[2]}", answer="real")
    assert r.status_code == 200, r.text
    assert [i["id"] for i in r.json()["data"]] == [f"maybe_rally:{ids[5]}"]
    assert r.json()["changes"] == {"items": [], "score": [], "summary": []}
    r = answer(client, h, video_id, f"maybe_rally:{ids[5]}", answer="not_a_rally")
    assert r.status_code == 200 and r.json()["count"] == 0
    rallies = rows(db, video_id)
    assert rallies[ids[2]].is_maybe is False and ids[5] not in rallies
    logs = db.exec(
        select(Correction)
        .where(col(Correction.video_id) == video_id)
        .order_by(col(Correction.id))
    ).all()
    assert [(c.action, c.rally_id) for c in logs] == [
        ("confirm", ids[2]), ("delete", ids[5]),
    ]  # fmt: skip

    # Answers are checked against the item's options, and the item must be open
    make_maybe(db, ids[0])
    r = answer(client, h, video_id, f"maybe_rally:{ids[0]}", answer="near")
    assert r.status_code == 422 and "real, not_a_rally" in r.json()["detail"]
    r = answer(client, h, video_id, f"maybe_rally:{ids[2]}", answer="real")
    assert r.status_code == 404 and r.json()["code"] == "review_item_missing"
    r = answer(client, h, video_id, f"maybe_rally:{ids[0]}", answer="real", start=1,
               end=2)  # fmt: skip
    assert r.status_code == 422  # times only go with "add"


def test_real_point_answers_reach_the_score(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    h = normal_user_token_headers
    video_id, ids = make_video(db, W)
    make_short(db, video_id, ids, 1)
    set_bounds(client, h, video_id, ids)
    r = answer(client, h, video_id, f"maybe_rally:{ids[1]}", answer="not_a_point")
    assert r.status_code == 200, r.text
    assert f"maybe_rally:{ids[1]}" not in {i["id"] for i in r.json()["data"]}
    assert rows(db, video_id)[ids[1]].counts_for_score is False  # the clip stays
    (log,) = db.exec(select(ScoreAnswer).where(col(ScoreAnswer.video_id) == video_id))
    assert (log.kind, log.answer, log.rally_id) == ("real_rally", "not_a_point", ids[1])
    assert log.decoder and log.decoder["question"]["id"] == f"real_rally:{ids[1]}"


def test_adding_a_marked_missed_rally(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """The user marks the rally where they see it: here longer than the suggested
    window and the clip (they tapped "5s more"). It becomes a real rally through the
    add-rally fix; the suggestion keeps the answer as a training label."""
    h = normal_user_token_headers
    video_id, ids = make_video(db, W, track_score=False)
    # Players set up at 40; rally 2 ends 38, 3 starts at 50
    suggestion = suggest(db, video_id, 40.0, 42.0, "serve_setup")
    data = queue(client, h, video_id)
    clip = item(data, f"missed_rally:s{suggestion}")["clip"]
    assert clip == {"from": 35.0, "to": 55.0}
    # Overlapping the next rally: refused, nothing changes
    r = answer(client, h, video_id, f"missed_rally:s{suggestion}", answer="add",
               start=39.0, end=52.0)  # fmt: skip
    assert r.status_code == 409 and "Overlaps rally 3" in r.json()["detail"]
    r = answer(client, h, video_id, f"missed_rally:s{suggestion}", answer="add")
    assert r.status_code == 422  # add needs the marked times
    r = answer(client, h, video_id, f"missed_rally:s{suggestion}", answer="add",
               start=38.5, end=49.5)  # fmt: skip
    assert r.status_code == 200, r.text
    assert r.json()["count"] == 0
    added = [x for x in rows(db, video_id).values() if x.source == "user"]
    assert [(x.start, x.end) for x in added] == [(38.5, 49.5)]
    assert 49.5 > clip["to"] - 6  # well past the suggested 40-42
    db.expire_all()
    s = db.get(RallySuggestion, suggestion)
    assert s is not None
    assert (s.status, s.rally_id, s.marked_start, s.marked_end) == (
        "added", added[0].id, 38.5, 49.5,
    )  # fmt: skip
    (log,) = db.exec(select(Correction).where(col(Correction.video_id) == video_id))
    assert (log.action, log.edited_start, log.edited_end) == ("add", 38.5, 49.5)
    # Deleting the added rally doesn't bring the suggestion back: it's answered
    client.delete(f"{API}/videos/{video_id}/rallies/{added[0].id}", headers=h)
    assert queue(client, h, video_id)["count"] == 0


def test_dismissed_suggestions_are_remembered(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """ "No rally" is a "not a rally" label (here on a /more item); re-analysis
    finding the same candidate doesn't ask again, a new one does."""
    h = normal_user_token_headers
    video_id, ids = make_video(db, W, track_score=False)
    suggestion = suggest(db, video_id, 40.0, 42.0)
    r = answer(client, h, video_id, f"missed_rally:s{suggestion}", answer="no")
    assert r.status_code == 200 and r.json()["count"] == 0
    db.expire_all()
    s = db.get(RallySuggestion, suggestion)
    assert s and (s.status, s.user_id is not None, s.answered_at is not None) == (
        "dismissed", True, True,
    )  # fmt: skip

    # Re-analysis with the same candidate (within 1 s) and a new one
    video = db.get(Video, video_id)
    assert video
    claim = uuid.uuid4()
    video.status, video.claim_id = "processing", claim
    db.add(video)
    db.commit()
    assert crud.finish_video(
        session=db, video_id=video_id, claim_id=claim,
        rallies=[crud.DetectedRally(10.0, 18.0), crud.DetectedRally(60.0, 68.0)],
        suggestions=[crud.DetectedRally(40.4, 42.3, 0.05),
                     crud.DetectedRally(80.0, 83.0, 0.12)],
    )  # fmt: skip
    assert queue(client, h, video_id)["count"] == 0
    data = more(client, h, video_id)
    assert [(i["kind"], i["start"], i["probability"]) for i in data["data"]] == [
        ("missed_rally", 80.0, 0.12),
    ]
    sources = db.exec(
        select(RallySuggestion.status).where(col(RallySuggestion.video_id) == video_id)
    ).all()
    assert sorted(sources) == ["dismissed", "open"]  # the answer stays as a label


def test_answering_scoring_items(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """winner, a missed point (a point with no clip), end switch, last point: each
    through the score's paths, logged as score answers."""
    h = normal_user_token_headers
    video_id, ids = make_video(db, GAMES, hidden=(5,), stays=("after_game_1",))
    long_video(db, video_id)
    make_blind(db, ids[9])
    set_bounds(client, h, video_id, ids)

    r = answer(client, h, video_id, f"winner:{ids[8]}", answer="far")
    assert r.status_code == 200, r.text
    assert f"winner:{ids[8]}" not in {i["id"] for i in r.json()["data"]}
    assert rows(db, video_id)[ids[8]].score_winner == "far"

    r = answer(client, h, video_id, f"missed_rally:gap{ids[5]}", answer="point",
               winner="far")  # fmt: skip
    assert r.status_code == 200, r.text
    (gap,) = db.exec(select(ScoreGap).where(col(ScoreGap.video_id) == video_id))
    assert (gap.missed_point, gap.winner, gap.source) == (True, "far", "answer")

    r = answer(client, h, video_id, "end_switch:after_game_1", answer="no")
    assert r.status_code == 200, r.text
    db.expire_all()
    video = db.get(Video, video_id)
    assert video and video.switched_ends == {"after_game_1": False}

    r = answer(client, h, video_id, f"last_point:{ids[-1]}", answer="near")
    assert r.status_code == 200, r.text
    remaining = {i["kind"] for i in r.json()["data"]}
    assert not remaining & {"end_switch", "last_point"}
    assert rows(db, video_id)[ids[-1]].score_winner == "near"

    logs = db.exec(
        select(ScoreAnswer)
        .where(col(ScoreAnswer.video_id) == video_id)
        .order_by(col(ScoreAnswer.id))
    ).all()
    assert [(a.kind, a.answer) for a in logs] == [
        ("winner", "far"), ("missed_point", "yes"), ("switched_ends", "no"),
        ("last_point", "near"),
    ]  # fmt: skip
    score = client.get(f"{API}/videos/{video_id}/score", headers=h).json()
    assert score["missed_points"][0]["confirmed"] is True


def test_answering_final_scores_and_a_missed_point_no(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    h = normal_user_token_headers
    video_id, ids = make_video(db, W, hidden=(4,))
    set_bounds(client, h, video_id, ids)
    patch(client, h, video_id, games_played=1, final_scores=[{"near": 21, "far": 3}])
    r = answer(client, h, video_id, "final_scores", answer="clear")
    assert r.status_code == 200, r.text
    db.expire_all()
    video = db.get(Video, video_id)
    assert video and (video.games_played, video.final_scores) == (None, None)
    gap_item = f"missed_rally:gap{ids[4]}"
    assert gap_item in {i["id"] for i in r.json()["data"]}
    r = answer(client, h, video_id, gap_item, answer="no")
    assert r.status_code == 200
    assert gap_item not in {i["id"] for i in r.json()["data"]}
    (gap,) = db.exec(select(ScoreGap).where(col(ScoreGap.video_id) == video_id))
    assert gap.missed_point is False


# --- Change detection ---------------------------------------------------------------


def test_deleting_a_real_rally_shifts_the_score_and_flags_the_next_serve(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """Rally 4 was a real point. Deleting it says "no point here", so the score
    moves; the serve after it says the deleted rally's winner served, so the gap
    becomes a "missed rally?" item. Both come back in the delete's response."""
    h = normal_user_token_headers
    video_id, ids = make_video(db, W)
    set_bounds(client, h, video_id, ids)
    before = client.get(f"{API}/videos/{video_id}/score", headers=h).json()
    assert [g["near"] for g in before["games"]] == [5]

    r = client.delete(f"{API}/videos/{video_id}/rallies/{ids[3]}", headers=h)
    assert r.status_code == 200, r.text
    moved = r.json()["review_changes"]
    assert moved["score"] == [
        {"game": 1, "rally_id": ids[1], "rally_number": 2, "points": -1}
    ]
    assert moved["summary"][:2] == [
        "Game 1 shifted by 1 point from rally 2 on",
        "Score now 4-3 (was 5-3)",
    ]
    flagged = next(i for i in moved["items"] if i["kind"] == "missed_rally")
    assert flagged["id"] == f"missed_rally:gap{ids[4]}"
    assert (flagged["previous_rally_id"], flagged["next_rally_id"]) == (ids[2], ids[4])
    assert flagged["reason"] == (
        "A rally was removed here, but the serve after it says a point was played"
    )
    assert flagged["probability"] >= 0.5
    assert (
        "The serves suggest a point was played between rallies 3 and 4"
        in (moved["summary"])
    )
    # The deleted rally is the gap's "no point" for the score
    (gap,) = db.exec(select(ScoreGap).where(col(ScoreGap.video_id) == video_id))
    assert (gap.source, gap.missed_point) == ("deleted", False)

    # "It was a point" (no clip): the score is back where it was
    r = answer(client, h, video_id, flagged["id"], answer="point")
    assert r.status_code == 200, r.text
    assert r.json()["changes"]["summary"][:2] == [
        "Game 1 shifted by 1 point from rally 2 on",
        "Score now 5-3 (was 4-3)",
    ]
    assert flagged["id"] not in {i["id"] for i in r.json()["data"]}


def test_deleting_a_rally_the_serves_agree_with(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """Rally 2: the serves don't say a point was there; the score just moves."""
    h = normal_user_token_headers
    video_id, ids = make_video(db, W)
    set_bounds(client, h, video_id, ids)
    r = client.delete(f"{API}/videos/{video_id}/rallies/{ids[1]}", headers=h)
    moved = r.json()["review_changes"]
    assert moved["summary"] == [
        "Game 1 shifted by 1 point from rally 2 on",
        "Score now 4-3 (was 5-3)",
    ]
    assert moved["items"] == []


def test_flipping_a_point_reports_the_change(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """Rally 1 to the far team, against the serves (the near team served rally 2):
    the decoder can only make rallies 2-3 not points, so the notice asks about them."""
    h = normal_user_token_headers
    video_id, ids = make_video(db, W)
    set_bounds(client, h, video_id, ids)
    r = client.put(f"{API}/videos/{video_id}/score/rallies/{ids[0]}", headers=h,
                   json={"winner": "far"})  # fmt: skip
    assert r.status_code == 200, r.text
    moved = r.json()["review_changes"]
    assert moved["score"] == [
        {"game": 1, "rally_id": ids[0], "rally_number": 1, "points": -2},
    ]
    assert moved["summary"][:4] == [
        "Game 1 shifted by 2 points from rally 1 on",
        "Score now 3-3 (was 5-3)",
        "Check whether rally 2 was a real point",
        "Check whether rally 3 was a real point",
    ]
    assert [i["id"] for i in moved["items"]][:2] == [
        f"maybe_rally:{ids[1]}", f"maybe_rally:{ids[2]}",
    ]  # fmt: skip
    # A plain GET has no change info
    assert (
        client.get(f"{API}/videos/{video_id}/score", headers=h).json()["review_changes"]
        is None
    )


# --- Ignore -------------------------------------------------------------------------


def test_ignoring_a_change_notice(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """Ignore hides the notice's items; they stay hidden after other edits while
    their evidence is the same, here and in the score's quick check."""
    h = normal_user_token_headers
    video_id, ids = make_video(db, W)
    set_bounds(client, h, video_id, ids)
    r = client.delete(f"{API}/videos/{video_id}/rallies/{ids[3]}", headers=h)
    notice = [i["id"] for i in r.json()["review_changes"]["items"]]
    assert f"missed_rally:gap{ids[4]}" in notice

    r = client.post(review_url(video_id, "/ignore"), headers=h,
                    json={"item_ids": [*notice, "winner:999999"]})  # fmt: skip
    assert r.status_code == 200, r.text
    assert not set(notice) & {i["id"] for i in r.json()["data"]}
    assert len(db.exec(select(ReviewMark).where(
        col(ReviewMark.video_id) == video_id)).all()) == len(notice)  # fmt: skip
    questions = client.get(f"{API}/videos/{video_id}/score/questions", headers=h)
    assert f"missed_point:{ids[4]}" not in {q["id"] for q in questions.json()["data"]}

    # An unrelated edit (the last rally's end): still hidden, not in its notice
    last = rows(db, video_id)[ids[-1]]
    r = client.put(f"{API}/videos/{video_id}/rallies/{ids[-1]}", headers=h,
                   json={"start": last.start, "end": last.end + 0.1})  # fmt: skip
    assert not set(notice) & {i["id"] for i in r.json()["review_changes"]["items"]}
    assert not set(notice) & {i["id"] for i in queue(client, h, video_id)["data"]}

    # Ignoring twice is fine; an empty list isn't
    r = client.post(
        review_url(video_id, "/ignore"), headers=h, json={"item_ids": notice}
    )
    assert r.status_code == 200
    r = client.post(review_url(video_id, "/ignore"), headers=h, json={"item_ids": []})
    assert r.status_code == 422


def test_an_ignored_item_comes_back_with_new_evidence(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    h = normal_user_token_headers
    video_id, ids = make_video(db, W, track_score=False)
    make_maybe(db, ids[2])
    item_id = f"maybe_rally:{ids[2]}"
    r = client.post(
        review_url(video_id, "/ignore"), headers=h, json={"item_ids": [item_id]}
    )
    assert r.json()["count"] == 0
    # Confirm + un-confirm: the same rally, the same times: still ignored
    client.post(f"{API}/videos/{video_id}/rallies/{ids[2]}/confirm", headers=h)
    r = client.delete(f"{API}/videos/{video_id}/rallies/{ids[2]}/confirm", headers=h)
    assert r.json()["review_changes"]["items"] == []
    # New times, a maybe again: new evidence, so it's back (and in the notice)
    client.put(f"{API}/videos/{video_id}/rallies/{ids[2]}", headers=h,
               json={"start": 50.5, "end": 57.0})  # fmt: skip
    r = client.delete(f"{API}/videos/{video_id}/rallies/{ids[2]}/confirm", headers=h)
    assert [i["id"] for i in r.json()["review_changes"]["items"]] == [item_id]
    assert [i["id"] for i in queue(client, h, video_id)["data"]] == [item_id]


def test_ignoring_every_question_makes_the_score_ready(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    h = normal_user_token_headers
    video_id, ids = make_video(db, W)
    video = set_bounds(client, h, video_id, ids)
    assert video["score_status"] == "needs_check"
    r = client.post(review_url(video_id, "/ignore"), headers=h,
                    json={"item_ids": [f"last_point:{ids[-1]}"]})  # fmt: skip
    assert r.status_code == 200
    video = client.get(f"{API}/videos/{video_id}", headers=h).json()
    assert video["score_status"] == "ready"
    score = client.get(f"{API}/videos/{video_id}/score", headers=h).json()
    assert score["questions"] == 0
