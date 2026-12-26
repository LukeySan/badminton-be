"""Automatic scoring through the API: match settings (doubles only), match bounds,
questions, answers, flipped points, and re-decoding after rally fixes."""

import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, col, select

from app import crud
from app.core.config import settings
from app.models import (
    EvidenceJob,
    Rally,
    RallyEvidence,
    ScoreAnswer,
    ScoreGap,
    ScoreResult,
    Team,
    Video,
)
from tests.api.routes.test_videos import sample_video, upload  # noqa: F401
from tests.scoring.builder import build

API = settings.API_V1_STR
W: list[Team | None] = ["near", "near", "far", "near", "far", "far", "near", "near"]


def make_video(
    db: Session,
    winners: list[Team | None] = W,
    hidden: tuple[int, ...] = (),
    stays: tuple[str, ...] = (),
    *,
    match_type: str = "doubles",
    track_score: bool = True,
    evidence: bool = True,
    status: str = "done",
    owner_email: str = settings.EMAIL_TEST_USER,
) -> tuple[uuid.UUID, list[int]]:
    """An analyzed video (the normal user's by default) with rallies, and their serve
    evidence, for a match with these winners: (video id, rally ids in time order)."""
    owner = crud.get_user_by_email(session=db, email=owner_email)
    assert owner
    video = Video(
        owner_id=owner.id, filename="doubles.mp4", storage_path="x/original.mp4",
        status=status, duration=600.0, fps=30.0, match_type=match_type,
        track_score=track_score, near_name="Britney & Mai", far_name="Ken & Joe",
        court_corners=[[0.4, 0.3], [0.7, 0.3], [0.9, 0.9], [0.1, 0.9]],
    )  # fmt: skip
    db.add(video)
    db.commit()
    spec, ev = build(winners, hidden=hidden, stays=stays)  # type: ignore[arg-type]
    rallies = [
        Rally(video_id=video.id, start=r.start, end=r.end, source="model",
              confidence=r.confidence, detected_start=r.start, detected_end=r.end)
        for r in spec
    ]  # fmt: skip
    db.add_all(rallies)
    db.commit()
    ids = [r.id for r in rallies if r.id is not None]
    if evidence:
        for r, s in zip(rallies, spec, strict=True):
            e = ev[s.id]
            assert r.id is not None
            db.add(
                RallyEvidence(
                    rally_id=r.id, video_id=video.id, version="test", start=e.start,
                    end=e.end, prev_end=e.prev_end, p_near_serves=e.p_near_serves,
                    p_far_court_right=e.p_far_court_right,
                    setup_windows=e.setup_windows, gap_setups=e.gap_setups,
                    q_near_landing=e.q_near_landing, landing="clear",
                )
            )  # fmt: skip
        db.commit()
    return video.id, ids


def patch(
    client: TestClient, headers: dict[str, str], video_id: uuid.UUID, **body: Any
) -> Any:
    return client.patch(f"{API}/videos/{video_id}", headers=headers, json=body)


def score_url(video_id: uuid.UUID, path: str = "") -> str:
    return f"{API}/videos/{video_id}/score{path}"


def set_bounds(
    client: TestClient, headers: dict[str, str], video_id: uuid.UUID, ids: list[int]
) -> dict[str, Any]:
    r = patch(client, headers, video_id, match_start_rally_id=ids[0],
              match_end_rally_id=ids[-1])  # fmt: skip
    assert r.status_code == 200, r.text
    data: dict[str, Any] = r.json()
    return data


def evidence_jobs(db: Session, video_id: uuid.UUID) -> list[EvidenceJob]:
    db.expire_all()
    return list(
        db.exec(select(EvidenceJob).where(col(EvidenceJob.video_id) == video_id)).all()
    )


def answers(db: Session, video_id: uuid.UUID) -> list[ScoreAnswer]:
    db.expire_all()
    return list(
        db.exec(
            select(ScoreAnswer)
            .where(col(ScoreAnswer.video_id) == video_id)
            .order_by(col(ScoreAnswer.id))
        ).all()
    )


# --- match settings ---------------------------------------------------------------


def test_scoring_is_for_doubles_only(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, _ = make_video(db, match_type="singles", track_score=False)
    h = normal_user_token_headers
    r = patch(client, h, video_id, track_score=True)
    assert r.status_code == 422
    assert r.json()["code"] == "not_doubles"
    assert "doubles" in r.json()["detail"]
    r = patch(client, h, video_id, match_type="unknown", track_score=True)
    assert r.status_code == 422 and r.json()["code"] == "not_doubles"
    r = client.get(score_url(video_id), headers=h)
    assert r.status_code == 422 and r.json()["code"] == "not_doubles"
    # Doubles + tracking on: the next step is confirming the match's rallies
    r = patch(client, h, video_id, match_type="doubles", track_score=True)
    assert r.status_code == 200
    assert (r.json()["track_score"], r.json()["score_status"]) == (True, "needs_bounds")
    # ...and it can't leave doubles while tracking
    r = patch(client, h, video_id, match_type="singles")
    assert r.status_code == 422 and r.json()["code"] == "not_doubles"


def test_match_settings_are_saved(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, _ = make_video(db, track_score=False)
    r = patch(client, normal_user_token_headers, video_id, near_name="  Ann & Bo ",
              far_name="", first_server="far")  # fmt: skip
    assert r.status_code == 200
    data = r.json()
    assert (data["near_name"], data["far_name"], data["first_server"]) == (
        "Ann & Bo",
        None,
        "far",
    )
    assert data["match_type"] == "doubles" and data["score_status"] == "off"
    r = patch(client, normal_user_token_headers, video_id, first_server=None)
    assert r.status_code == 422
    r = patch(client, normal_user_token_headers, video_id, near_name="x" * 61)
    assert r.status_code == 422


def test_other_users_video_is_not_found(
    client: TestClient, superuser_token_headers: dict[str, str], db: Session
) -> None:
    owner = crud.get_user_by_email(session=db, email=settings.FIRST_SUPERUSER)
    assert owner
    video = Video(owner_id=owner.id, filename="a.mp4", storage_path="x/a.mp4")
    db.add(video)
    db.commit()
    r = patch(client, superuser_token_headers, uuid.uuid4(), near_name="x")
    assert r.status_code == 404


def test_upload_with_the_match(
    client: TestClient,
    normal_user_token_headers: dict[str, str],
    sample_video: Path,  # noqa: F811
) -> None:
    h = normal_user_token_headers
    with open(sample_video, "rb") as f:
        r = client.post(
            f"{API}/videos/",
            headers=h,
            files={"file": ("m.mp4", f, "video/mp4")},
            data={"match_type": "doubles", "near_name": "Ann & Bo", "far_name": "Cy",
                  "first_server": "near", "track_score": "true"},
        )  # fmt: skip
    assert r.status_code == 201, r.text
    data = r.json()
    assert (data["match_type"], data["near_name"], data["first_server"]) == (
        "doubles",
        "Ann & Bo",
        "near",
    )
    assert (data["track_score"], data["score_status"]) == (True, "needs_bounds")
    with open(sample_video, "rb") as f:
        r = client.post(
            f"{API}/videos/", headers=h, files={"file": ("m.mp4", f, "video/mp4")},
            data={"match_type": "singles", "track_score": "true"},
        )  # fmt: skip
    assert r.status_code == 422 and r.json()["code"] == "not_doubles"
    # Without the fields: as before
    r = upload(client, h, sample_video)
    assert (r.json()["match_type"], r.json()["track_score"]) == ("unknown", False)


# --- bounds, questions, answers ------------------------------------------------------


def test_score_needs_the_matchs_first_and_last_rally(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, ids = make_video(db, track_score=False)
    h = normal_user_token_headers
    r = client.get(score_url(video_id), headers=h)
    assert r.status_code == 409 and r.json()["code"] == "score_off"
    patch(client, h, video_id, track_score=True)
    r = client.get(score_url(video_id, "/questions"), headers=h)
    assert r.status_code == 409 and r.json()["code"] == "score_needs_bounds"
    # Invalid bounds
    other_id, other_ids = make_video(db)
    r = patch(client, h, video_id, match_start_rally_id=other_ids[0])
    assert r.status_code == 422 and "isn't one of this video's" in r.json()["detail"]
    r = patch(
        client, h, video_id, match_start_rally_id=ids[3], match_end_rally_id=ids[1]
    )
    assert r.status_code == 422 and "before its last" in r.json()["detail"]
    # Only the first: still waiting for the last
    r = patch(client, h, video_id, match_start_rally_id=ids[0])
    assert r.json()["score_status"] == "needs_bounds"
    r = patch(client, h, video_id, match_end_rally_id=ids[-1])
    assert r.json()["score_status"] == "needs_check"
    assert (r.json()["match_start_rally_id"], r.json()["match_end_rally_id"]) == (
        ids[0],
        ids[-1],
    )


def test_score_and_the_last_point_question(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, ids = make_video(db)
    h = normal_user_token_headers
    set_bounds(client, h, video_id, ids)
    r = client.get(score_url(video_id), headers=h)
    assert r.status_code == 200
    score = r.json()
    assert (score["status"], score["near_name"], score["far_name"]) == (
        "needs_check",
        "Britney & Mai",
        "Ken & Joe",
    )
    assert [x["winner"] for x in score["rallies"]] == W
    assert [x["number"] for x in score["rallies"]] == list(range(1, 9))
    assert score["rallies"][3]["score"] == {
        "game": 1, "near": 3, "far": 1, "games_near": 0, "games_far": 0,
        "server": "near", "game_end": False, "match_end": False,
    }  # fmt: skip
    assert score["games"] == [
        {"game": 1, "near": 5, "far": 3, "finished": False, "winner": None}
    ]
    assert (score["questions"], score["evidence"], score["evidence_missing"]) == (
        1,
        "ready",
        0,
    )
    questions = client.get(score_url(video_id, "/questions"), headers=h).json()
    assert questions["count"] == 1
    q = questions["data"][0]
    assert (q["id"], q["kind"], q["rally_id"], q["rally_number"]) == (
        f"last_point:{ids[-1]}",
        "last_point",
        ids[-1],
        8,
    )
    assert q["reason"] == "No next serve to show who won it"
    assert q["team_sides"] == {"near": "near", "far": "far"}

    r = client.post(
        score_url(video_id, "/answers"),
        headers=h,
        json={
            "answers": [{"kind": "last_point", "rally_id": ids[-1], "answer": "far"}]
        },
    )
    assert r.status_code == 200, r.text
    assert (r.json()["data"], r.json()["count"]) == ([], 0)
    # The decoder had given it to the near team: the answer moved that point
    assert r.json()["review_changes"]["summary"] == [
        "Game 1: points changed hands from rally 8 on",
        "Score now 4-4 (was 5-3)",
    ]
    score = client.get(score_url(video_id), headers=h).json()
    assert score["status"] == "ready"
    last = score["rallies"][-1]
    assert (last["winner"], last["decided_by"], last["score"]["far"]) == (
        "far",
        "user",
        4,
    )
    video = client.get(f"{API}/videos/{video_id}", headers=h).json()
    assert video["score_status"] == "ready"
    # Logged as a training label, with what the decoder thought
    (log,) = answers(db, video_id)
    assert (log.kind, log.rally_id, log.answer) == ("last_point", ids[-1], "far")
    assert log.decoder is not None and log.decoder["question"]["id"] == q["id"]
    assert log.decoder["decoded"]["winner"] == "near"


def test_real_rally_and_missed_point_answers(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, ids = make_video(db, hidden=(4,))  # the 5th point has no chapter
    h = normal_user_token_headers
    set_bounds(client, h, video_id, ids)
    data = client.get(score_url(video_id, "/questions"), headers=h).json()["data"]
    assert [q["id"] for q in data] == [
        f"missed_point:{ids[4]}",
        f"last_point:{ids[-1]}",
    ]
    assert data[0]["reason"] == "32-second gap with two serve set-ups"
    assert data[0]["previous_rally_id"] == ids[3]
    score = client.get(score_url(video_id), headers=h).json()
    assert [(m["before_rally_id"], m["winner"], m["confirmed"])
            for m in score["missed_points"]] == [(ids[4], "far", False)]  # fmt: skip

    r = client.post(
        score_url(video_id, "/answers"),
        headers=h,
        json={"answers": [
            {"kind": "missed_point", "rally_id": ids[4], "answer": "yes", "winner": "far"},
            {"kind": "real_rally", "rally_id": ids[1], "answer": "not_a_point"},
        ]},
    )  # fmt: skip
    assert r.status_code == 200, r.text
    assert [q["kind"] for q in r.json()["data"]] == ["last_point"]
    db.expire_all()
    (gap,) = db.exec(select(ScoreGap).where(col(ScoreGap.video_id) == video_id)).all()
    rallies = {
        r.id: r for r in db.exec(select(Rally).where(col(Rally.video_id) == video_id))
    }
    assert (gap.missed_point, gap.winner, gap.gap_end) == (
        True,
        "far",
        rallies[ids[4]].start,
    )
    assert rallies[ids[1]].counts_for_score is False
    score = client.get(score_url(video_id), headers=h).json()
    assert score["missed_points"][0]["confirmed"] is True
    second = score["rallies"][1]
    assert (second["counts"], second["winner"], second["decided_by"]) == (
        False,
        None,
        "user",
    )
    logs = answers(db, video_id)
    assert [(a.kind, a.answer) for a in logs] == [
        ("missed_point", "yes"),
        ("real_rally", "not_a_point"),
    ]
    assert (logs[0].gap_start, logs[0].gap_end) == (
        rallies[ids[3]].end,
        rallies[ids[4]].start,
    )
    # Changing the answer replaces it
    r = client.post(score_url(video_id, "/answers"), headers=h, json={"answers": [
        {"kind": "missed_point", "rally_id": ids[4], "answer": "no"}]})  # fmt: skip
    assert r.status_code == 200
    db.expire_all()
    (gap,) = db.exec(select(ScoreGap).where(col(ScoreGap.video_id) == video_id)).all()
    assert gap.missed_point is False
    assert client.get(score_url(video_id), headers=h).json()["missed_points"] == []


def test_answer_validation(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, ids = make_video(db)
    h = normal_user_token_headers
    set_bounds(client, h, video_id, ids)

    def post(*items: dict[str, Any]) -> Any:
        return client.post(score_url(video_id, "/answers"), headers=h,
                           json={"answers": list(items)})  # fmt: skip

    assert (
        post({"kind": "real_rally", "rally_id": ids[0], "answer": "yes"}).status_code
        == 422
    )
    assert (
        post({"kind": "last_point", "rally_id": ids[0], "answer": "real"}).status_code
        == 422
    )
    r = post(
        {"kind": "real_rally", "rally_id": ids[0], "answer": "real", "winner": "near"}
    )
    assert r.status_code == 422
    assert post().status_code == 422
    r = post({"kind": "real_rally", "rally_id": 10**9, "answer": "real"})
    assert r.status_code == 404
    assert answers(db, video_id) == []  # nothing saved from a refused batch


def test_flipping_a_point_redecodes_what_follows(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, ids = make_video(db)
    h = normal_user_token_headers
    set_bounds(client, h, video_id, ids[:-1] + [ids[-1]])
    before = client.get(score_url(video_id), headers=h).json()
    r = client.put(score_url(video_id, f"/rallies/{ids[2]}"), headers=h,
                   json={"winner": "near"})  # fmt: skip
    assert r.status_code == 200, r.text
    after = r.json()
    assert after["rallies"][2]["winner"] == "near"
    assert after["rallies"][2]["decided_by"] == "user"
    assert [x["winner"] for x in after["rallies"][:2]] == W[:2]
    assert after["rallies"][2]["score"]["near"] == 3
    assert (
        after["rallies"][-1]["score"]["near"]
        == before["rallies"][-1]["score"]["near"] + 1
    )
    # Back to the decoder
    r = client.put(
        score_url(video_id, f"/rallies/{ids[2]}"), headers=h, json={"winner": None}
    )
    assert r.json()["rallies"][2]["winner"] == "far"
    assert [(a.kind, a.answer) for a in answers(db, video_id)] == [
        ("winner", "near"),
        ("winner", "none"),
    ]
    # Only rallies of the match have points
    patch(client, h, video_id, match_start_rally_id=ids[1])
    r = client.put(
        score_url(video_id, f"/rallies/{ids[0]}"), headers=h, json={"winner": "far"}
    )
    assert r.status_code == 422 and "isn't part of the match" in r.json()["detail"]
    r = client.put(
        score_url(video_id, "/rallies/999999999"), headers=h, json={"winner": "far"}
    )
    assert r.status_code == 404


def test_no_answers_while_reprocessing(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, ids = make_video(db)
    h = normal_user_token_headers
    set_bounds(client, h, video_id, ids)
    video = db.get(Video, video_id)
    assert video
    video.status = "queued"
    db.add(video)
    db.commit()
    r = client.put(
        score_url(video_id, f"/rallies/{ids[2]}"), headers=h, json={"winner": "near"}
    )
    assert r.status_code == 409
    r = patch(client, h, video_id, match_end_rally_id=ids[3])
    assert r.status_code == 409
    r = patch(client, h, video_id, near_name="Still OK")
    assert r.status_code == 200


# --- re-decoding after rally fixes ---------------------------------------------------


def stored_result(db: Session, video_id: uuid.UUID) -> ScoreResult:
    db.expire_all()
    result = db.get(ScoreResult, video_id)
    assert result is not None
    return result


def test_a_rally_fix_redecodes_and_queues_evidence(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, ids = make_video(db)
    h = normal_user_token_headers
    set_bounds(client, h, video_id, ids)
    assert evidence_jobs(db, video_id) == []  # every rally has its evidence
    # Delete rally 3: the score no longer has it, and rally 4's gap changed
    r = client.delete(f"{API}/videos/{video_id}/rallies/{ids[2]}", headers=h)
    assert r.status_code == 200
    rows = stored_result(db, video_id).data["rallies"]
    assert [x["rally_id"] for x in rows] == ids[:2] + ids[3:]
    (job,) = evidence_jobs(db, video_id)
    assert job.status == "queued"
    # A new rally before the match: not in the score; still one queued job
    r = client.post(f"{API}/videos/{video_id}/rallies", headers=h,
                    json={"start": 0.5, "end": 3.0})  # fmt: skip
    assert r.status_code == 201
    new_id = r.json()["added"][0]["id"]
    data = client.get(score_url(video_id), headers=h).json()
    assert new_id not in [x["rally_id"] for x in data["rallies"]]
    # Rally 4's serve read still holds (only its gap changed): nothing missing
    assert (data["evidence"], data["evidence_missing"]) == ("pending", 0)
    assert len(evidence_jobs(db, video_id)) == 1


def test_confirming_a_maybe_redecodes(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, ids = make_video(db)
    h = normal_user_token_headers
    rally = db.get(Rally, ids[3])
    assert rally
    rally.confidence, rally.is_maybe = 0.3, True
    db.add(rally)
    db.commit()
    set_bounds(client, h, video_id, ids)
    before = stored_result(db, video_id).data["rallies"][3]["confidence"]
    r = client.post(f"{API}/videos/{video_id}/rallies/{ids[3]}/confirm", headers=h)
    assert r.status_code == 200
    after = stored_result(db, video_id).data["rallies"][3]["confidence"]
    assert after > before  # kept by the user: surely a rally now


def test_bounds_follow_deletes_merges_and_splits(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, ids = make_video(db)
    h = normal_user_token_headers
    set_bounds(client, h, video_id, [ids[1], ids[6]])
    rallies = f"{API}/videos/{video_id}/rallies"

    def bounds() -> tuple[int | None, int | None]:
        v = client.get(f"{API}/videos/{video_id}", headers=h).json()
        return v["match_start_rally_id"], v["match_end_rally_id"]

    client.delete(f"{rallies}/{ids[1]}", headers=h)  # the first: next one starts it
    assert bounds() == (ids[2], ids[6])
    client.delete(f"{rallies}/{ids[6]}", headers=h)  # the last: previous one ends it
    assert bounds() == (ids[2], ids[5])
    r = client.post(f"{rallies}/merge", headers=h, json={"rally_ids": [ids[2], ids[3]]})
    merged = r.json()["added"][0]["id"]
    assert bounds() == (merged, ids[5])
    r = client.post(f"{rallies}/{ids[5]}/split", headers=h, json={"at": 113.0})
    assert r.status_code == 200, r.text
    second = r.json()["added"][0]["id"]
    assert bounds() == (merged, second)
    assert (
        client.get(score_url(video_id), headers=h).json()["rallies"][-1]["rally_id"]
        == second
    )


def test_reprocessing_asks_for_the_bounds_again(db: Session) -> None:
    video_id, ids = make_video(db)
    video = db.get(Video, video_id)
    assert video
    video.match_start_rally_id, video.match_end_rally_id = ids[0], ids[-1]
    video.status = "processing"
    video.claim_id = claim = uuid.uuid4()
    db.add(video)
    db.commit()
    assert crud.finish_video(
        session=db, video_id=video_id, claim_id=claim,
        rallies=[crud.DetectedRally(10.0, 18.0, 0.99), crud.DetectedRally(30.0, 38.0, 0.99)],
        detector_version="v1.1-2026-11", source="model",
    )  # fmt: skip
    db.expire_all()
    video = db.get(Video, video_id)
    assert video
    assert (video.match_start_rally_id, video.score_status) == (None, "needs_bounds")
    (job,) = evidence_jobs(db, video_id)  # serves of the new rallies
    assert job.status == "queued"


def test_turning_scoring_off_and_on(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, ids = make_video(db, evidence=False)
    h = normal_user_token_headers
    set_bounds(client, h, video_id, ids)
    assert len(evidence_jobs(db, video_id)) == 1
    r = patch(client, h, video_id, track_score=False)
    assert r.json()["score_status"] == "off"
    db.expire_all()
    assert db.get(ScoreResult, video_id) is None
    r = patch(client, h, video_id, track_score=True)
    assert r.json()["score_status"] == "needs_check"  # bounds were kept
    data = client.get(score_url(video_id), headers=h).json()
    assert (data["evidence"], data["evidence_missing"]) == ("pending", len(ids))


@pytest.mark.parametrize("missing", [True, False])
def test_score_result_is_rebuilt_when_missing(
    client: TestClient,
    normal_user_token_headers: dict[str, str],
    db: Session,
    missing: bool,
) -> None:
    video_id, ids = make_video(db)
    set_bounds(client, normal_user_token_headers, video_id, ids)
    if missing:
        result = db.get(ScoreResult, video_id)
        db.delete(result)
        db.commit()
    r = client.get(score_url(video_id), headers=normal_user_token_headers)
    assert r.status_code == 200 and len(r.json()["rallies"]) == len(ids)


# --- end changes -------------------------------------------------------------------


def two_games(winner: Team, loser_points: int) -> list[Team | None]:
    loser: Team = "far" if winner == "near" else "near"
    return [winner, loser] * loser_points + [winner] * (21 - loser_points)


# Game 1 to the near team 21-15, then 8 points of game 2
GAMES: list[Team | None] = two_games("near", 15) + [
    "far", "far", "near", "far", "near", "near", "far", "near",
]  # fmt: skip


def test_players_who_stayed_put_after_game_1(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """Nobody changed ends after game 1. The serves don't settle it: the quick check
    asks; "No" decides it, and the names stay with the teams."""
    video_id, ids = make_video(db, GAMES, stays=("after_game_1",))
    h = normal_user_token_headers
    set_bounds(client, h, video_id, ids)
    score = client.get(score_url(video_id), headers=h).json()
    (change,) = score["end_changes"]
    assert (change["change"], change["at_rally_id"], change["decided_by"]) == (
        "after_game_1",
        ids[36],
        "decoder",
    )
    assert change["confidence"] < 0.95
    questions = client.get(score_url(video_id, "/questions"), headers=h).json()["data"]
    q = next(q for q in questions if q["kind"] == "switched_ends")
    assert (q["id"], q["change"], q["rally_id"], q["previous_rally_id"]) == (
        "switched_ends:after_game_1",
        "after_game_1",
        ids[36],
        ids[35],
    )
    assert (
        q["reason"]
        == "Players often stay put after game 1, and the serves don't settle it"
    )
    assert [x["kind"] for x in questions] == ["switched_ends", "last_point"]

    r = client.post(score_url(video_id, "/answers"), headers=h, json={"answers": [
        {"kind": "switched_ends", "rally_id": ids[36], "answer": "no",
         "change": "after_game_1"},
    ]})  # fmt: skip
    assert r.status_code == 200, r.text
    assert [x["kind"] for x in r.json()["data"]] == ["last_point"]
    score = client.get(score_url(video_id), headers=h).json()
    assert score["end_changes"] == [{
        "change": "after_game_1", "at_rally_id": ids[36], "switched": False,
        "confidence": 1.0, "decided_by": "user",
    }]  # fmt: skip
    assert [r["winner"] for r in score["rallies"][:-1]] == GAMES[:-1]
    # The near team (game 1's) stayed near: its game-2 points are on the near side
    game_2 = score["rallies"][36:-1]
    assert {r["winner_side"] for r in game_2 if r["winner"] == "near"} == {"near"}
    assert score["games"][0] == {"game": 1, "near": 21, "far": 15, "finished": True,
                                 "winner": "near"}  # fmt: skip
    q = client.get(score_url(video_id, "/questions"), headers=h).json()["data"][0]
    assert q["team_sides"] == {"near": "near", "far": "far"}
    db.expire_all()
    video = db.get(Video, video_id)
    assert video and video.switched_ends == {"after_game_1": False}
    (log,) = answers(db, video_id)
    assert (log.kind, log.answer, log.rally_id) == ("switched_ends", "no", ids[36])
    assert log.decoder is not None and log.decoder["change"] == "after_game_1"


def test_players_who_switched_after_game_1(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """By the rules: the game-1 near team plays game 2 from the far side; the last
    point's question shows each team where it stands now."""
    video_id, ids = make_video(db, GAMES)
    h = normal_user_token_headers
    set_bounds(client, h, video_id, ids)
    score = client.get(score_url(video_id), headers=h).json()
    assert [r["winner"] for r in score["rallies"][:-1]] == GAMES[:-1]
    assert score["end_changes"][0]["switched"] is True
    game_2 = score["rallies"][36:-1]
    assert {r["winner_side"] for r in game_2 if r["winner"] == "near"} == {"far"}
    questions = client.get(score_url(video_id, "/questions"), headers=h).json()["data"]
    last = next(q for q in questions if q["kind"] == "last_point")
    assert last["team_sides"] == {"near": "far", "far": "near"}
    r = client.post(score_url(video_id, "/answers"), headers=h, json={"answers": [
        {"kind": "switched_ends", "rally_id": ids[36], "answer": "yes",
         "change": "after_game_1"},
    ]})  # fmt: skip
    assert r.status_code == 200
    assert (
        client.get(score_url(video_id), headers=h).json()["end_changes"][0][
            "decided_by"
        ]
        == "user"
    )


@pytest.mark.parametrize(
    "item",
    [
        {"kind": "switched_ends", "rally_id": 1, "answer": "yes"},  # no change
        {
            "kind": "switched_ends",
            "rally_id": 1,
            "answer": "near",
            "change": "after_game_1",
        },
        {
            "kind": "real_rally",
            "rally_id": 1,
            "answer": "real",
            "change": "after_game_1",
        },
        {"kind": "switched_ends", "rally_id": 1, "answer": "yes", "change": "game_4"},
    ],
)
def test_switched_ends_answer_validation(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session,
    item: dict[str, Any],
) -> None:  # fmt: skip
    video_id, ids = make_video(db)
    set_bounds(client, normal_user_token_headers, video_id, ids)
    r = client.post(score_url(video_id, "/answers"), headers=normal_user_token_headers,
                    json={"answers": [item]})  # fmt: skip
    assert r.status_code == 422


# --- match facts and the switch setting --------------------------------------------


def test_match_facts_are_saved_and_checked(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, ids = make_video(db)
    h = normal_user_token_headers
    set_bounds(client, h, video_id, ids)
    r = patch(client, h, video_id, players_switch_ends="yes", games_played=2,
              final_scores=[{"near": 21, "far": 17}, {"finished": False}])  # fmt: skip
    assert r.status_code == 200, r.text
    data = r.json()
    assert (data["players_switch_ends"], data["games_played"]) == ("yes", 2)
    assert data["final_scores"] == [
        {"finished": True, "near": 21, "far": 17},
        {"finished": False, "near": None, "far": None},
    ]
    # Not sure about the number of games, a game not remembered
    r = patch(
        client,
        h,
        video_id,
        games_played=None,
        final_scores=[None, {"near": 30, "far": 29}],
    )
    assert r.status_code == 200 and r.json()["final_scores"][0] is None


@pytest.mark.parametrize(
    ("body", "where"),
    [
        ({"final_scores": [{"near": 21, "far": 20}]}, "body"),  # not a final score
        ({"final_scores": [{"near": 25, "far": 21}]}, "body"),  # beyond 21: by 2
        ({"final_scores": [{"near": 21}]}, "body"),
        ({"final_scores": [{"finished": False, "near": 3, "far": 1}]}, "body"),
        ({"final_scores": [{"finished": False}, {"near": 21, "far": 3}]}, "body"),
        ({"final_scores": [None] * 4}, "body"),
        ({"games_played": 4}, "body"),
        ({"games_played": 0}, "body"),
        ({"players_switch_ends": "sometimes"}, "body"),
        ({"games_played": 1, "final_scores": [None, None]}, "detail"),  # 2 for 1 game
        ({"games_played": 2, "final_scores": [{"finished": False}]}, "detail"),
    ],
)
def test_invalid_match_facts(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session,
    body: dict[str, Any], where: str,
) -> None:  # fmt: skip
    video_id, _ = make_video(db)
    r = patch(client, normal_user_token_headers, video_id, **body)
    assert r.status_code == 422, r.text
    if where == "detail":
        assert isinstance(r.json()["detail"], str)


def test_facts_that_dont_fit_are_asked_about_and_can_be_cleared(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    video_id, ids = make_video(db)  # one unfinished game, 5-3 after 8 rallies
    h = normal_user_token_headers
    set_bounds(client, h, video_id, ids)
    assert client.get(score_url(video_id), headers=h).json()["facts"] == "none"
    patch(client, h, video_id, games_played=1, final_scores=[{"finished": False}])
    assert client.get(score_url(video_id), headers=h).json()["facts"] == "used"
    patch(client, h, video_id, final_scores=[{"near": 21, "far": 3}])  # can't be
    score = client.get(score_url(video_id), headers=h).json()
    assert score["facts"] == "ignored"
    assert [x["winner"] for x in score["rallies"][:-1]] == W[:-1]  # as without them
    questions = client.get(score_url(video_id, "/questions"), headers=h).json()["data"]
    assert (
        questions[0]["id"] == "final_scores" and questions[0]["kind"] == "final_scores"
    )
    r = client.post(score_url(video_id, "/answers"), headers=h, json={"answers": [
        {"kind": "final_scores", "rally_id": questions[0]["rally_id"], "answer": "clear"},
    ]})  # fmt: skip
    assert r.status_code == 200, r.text
    assert "final_scores" not in {q["kind"] for q in r.json()["data"]}
    video = client.get(f"{API}/videos/{video_id}", headers=h).json()
    assert (video["games_played"], video["final_scores"]) == (None, None)
    assert client.get(score_url(video_id), headers=h).json()["facts"] == "none"
    log = answers(db, video_id)[-1]
    assert (log.kind, log.answer) == ("final_scores", "clear")
    assert log.decoder == {
        "games_played": 1,
        "final_scores": [{"finished": True, "near": 21, "far": 3}],
    }
    r = client.post(score_url(video_id, "/answers"), headers=h, json={"answers": [
        {"kind": "final_scores", "rally_id": ids[0], "answer": "yes"},
    ]})  # fmt: skip
    assert r.status_code == 422


def test_the_switch_setting_reaches_the_score(
    client: TestClient, normal_user_token_headers: dict[str, str], db: Session
) -> None:
    """Players who stayed put; the user says they don't switch: decided by the
    setting, nothing to ask about ends."""
    video_id, ids = make_video(db, GAMES, stays=("after_game_1",))
    h = normal_user_token_headers
    set_bounds(client, h, video_id, ids)
    patch(client, h, video_id, players_switch_ends="no")
    score = client.get(score_url(video_id), headers=h).json()
    assert [
        (c["change"], c["switched"], c["decided_by"]) for c in score["end_changes"]
    ] == [("after_game_1", False, "setting")]
    assert [r["winner"] for r in score["rallies"][:-1]] == GAMES[:-1]
    kinds = {
        q["kind"]
        for q in client.get(score_url(video_id, "/questions"), headers=h).json()["data"]
    }
    assert "switched_ends" not in kinds
