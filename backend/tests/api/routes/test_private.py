import subprocess
import uuid

from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app import crud
from app.core.config import settings
from app.models import User, Video


def test_create_user(client: TestClient, db: Session) -> None:
    r = client.post(
        f"{settings.API_V1_STR}/private/users/",
        json={
            "email": "pollo@listo.com",
            "password": "password123",
            "full_name": "Pollo Listo",
        },
    )

    assert r.status_code == 200

    data = r.json()

    user = db.exec(select(User).where(User.id == data["id"])).first()

    assert user
    assert user.email == "pollo@listo.com"
    assert user.full_name == "Pollo Listo"


def test_set_analysis_finishes_video_like_a_worker(
    client: TestClient, superuser_token_headers: dict[str, str], db: Session
) -> None:
    owner = crud.get_user_by_email(session=db, email=settings.FIRST_SUPERUSER)
    assert owner
    video = Video(
        owner_id=owner.id,
        filename="seeded.mp4",
        storage_path="x/original.mp4",
        status="uploaded",
        duration=12.0,
        fps=10.0,
    )
    db.add(video)
    db.commit()
    r = client.post(
        f"{settings.API_V1_STR}/private/videos/{video.id}/analysis",
        json={
            "rallies": [[2.0, 3.5], [8.0, 9.0]],
            "trajectory": {
                "fps": 10,
                "visible": [0, 1, 1],
                "x": [None, 0.5, 0.6],
                "y": [None, 0.4, 0.3],
            },
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "done"
    assert data["rally_count"] == 2
    assert data["play_seconds"] == 2.5
    assert data["detector_version"] == "test-fixture"

    rallies = client.get(
        f"{settings.API_V1_STR}/videos/{video.id}/rallies",
        headers=superuser_token_headers,
    ).json()
    assert [(x["start"], x["end"]) for x in rallies["data"]] == [(2.0, 3.5), (8.0, 9.0)]

    points = client.get(
        f"{settings.API_V1_STR}/videos/{video.id}/trajectory",
        params={"start": 0, "end": 1},
        headers=superuser_token_headers,
    ).json()["points"]
    assert [(p["visible"], p["x"]) for p in points] == [
        (False, None),
        (True, 0.5),
        (True, 0.6),
    ]


def test_set_analysis_with_maybe_rallies_and_a_detector_version(
    client: TestClient, superuser_token_headers: dict[str, str], db: Session
) -> None:
    owner = crud.get_user_by_email(session=db, email=settings.FIRST_SUPERUSER)
    assert owner
    video = Video(
        owner_id=owner.id,
        filename="seeded.mp4",
        storage_path="x/original.mp4",
        status="uploaded",
        duration=30.0,
    )
    db.add(video)
    db.commit()
    r = client.post(
        f"{settings.API_V1_STR}/private/videos/{video.id}/analysis",
        json={
            "rallies": [
                [2.0, 3.5],
                {"start": 8.0, "end": 12.0, "confidence": 0.55, "is_maybe": True},
            ],
            "detector_version": "v1.1-2026-11",
        },
    )
    assert r.status_code == 200
    assert r.json()["detector_version"] == "v1.1-2026-11"
    assert r.json()["detector_outdated"] is False
    rallies = client.get(
        f"{settings.API_V1_STR}/videos/{video.id}/rallies",
        headers=superuser_token_headers,
    ).json()["data"]
    assert [(x["start"], x["is_maybe"], x["confidence"]) for x in rallies] == [
        (2.0, False, None),
        (8.0, True, 0.55),
    ]


def test_set_analysis_makes_thumbnails(
    client: TestClient, superuser_token_headers: dict[str, str], db: Session
) -> None:
    owner = crud.get_user_by_email(session=db, email=settings.FIRST_SUPERUSER)
    assert owner
    video = Video(
        owner_id=owner.id,
        filename="thumbs.mp4",
        storage_path="pending",
        status="uploaded",
        duration=3.0,
        fps=30.0,
    )
    db.add(video)
    db.commit()
    folder = settings.STORAGE_DIR / str(video.id)
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=duration=3:size=320x180:rate=30", "-pix_fmt", "yuv420p",
         str(folder / "original.mp4")],
        check=True,
    )  # fmt: skip
    video.storage_path = f"{video.id}/original.mp4"
    db.add(video)
    db.commit()

    r = client.post(
        f"{settings.API_V1_STR}/private/videos/{video.id}/analysis",
        json={"rallies": [[0.5, 2.0]], "thumbnails": True},
    )
    assert r.status_code == 200
    urls = client.get(
        f"{settings.API_V1_STR}/videos/{video.id}/thumbnails-url",
        headers=superuser_token_headers,
    ).json()
    index = client.get(urls["index_url"]).json()
    assert index["count"] == 3
    assert client.get(urls["sheet_urls"][0]).status_code == 200


def test_set_analysis_unknown_video(client: TestClient) -> None:
    r = client.post(
        f"{settings.API_V1_STR}/private/videos/{uuid.uuid4()}/analysis",
        json={"rallies": []},
    )
    assert r.status_code == 404


def _export_for_fixture_tests(
    client: TestClient, db: Session, headers: dict[str, str]
) -> str:
    """The superuser's 3 s test-pattern video with a reel of one 0.5-2 s piece,
    exported (queued)."""
    owner = crud.get_user_by_email(session=db, email=settings.FIRST_SUPERUSER)
    assert owner
    video = Video(
        owner_id=owner.id,
        filename="export.mp4",
        storage_path="pending",
        status="uploaded",
        duration=3.0,
        fps=30.0,
        width=320,
        height=180,
    )
    db.add(video)
    db.commit()
    folder = settings.STORAGE_DIR / str(video.id)
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=duration=3:size=320x180:rate=30", "-pix_fmt", "yuv420p",
         str(folder / "original.mp4")],
        check=True,
    )  # fmt: skip
    video.storage_path = f"{video.id}/original.mp4"
    db.add(video)
    db.commit()
    api = settings.API_V1_STR
    client.post(
        f"{api}/private/videos/{video.id}/analysis", json={"rallies": [[0.5, 2.0]]}
    )
    rally = client.get(f"{api}/videos/{video.id}/rallies", headers=headers).json()
    edit = {
        "segments": [
            {"id": "a", "start": 0.5, "end": 2.0, "rally_id": rally["data"][0]["id"]}
        ],
    }
    r = client.put(
        f"{api}/videos/{video.id}/reel",
        headers=headers,
        json={"title": "Fixture", "edit": edit, "updated_at": None},
    )
    assert r.status_code == 201, r.text
    r = client.post(f"{api}/videos/{video.id}/reel/exports", headers=headers, json={})
    assert r.status_code == 201, r.text
    return str(r.json()["id"])


def test_export_state_fixture(
    client: TestClient, superuser_token_headers: dict[str, str], db: Session
) -> None:
    export_id = _export_for_fixture_tests(client, db, superuser_token_headers)
    url = f"{settings.API_V1_STR}/private/exports/{export_id}/state"
    r = client.post(url, json={"status": "processing", "progress": 0.42})
    assert (r.json()["status"], r.json()["progress"]) == ("processing", 0.42)
    r = client.post(
        url, json={"status": "failed", "failure_reason": "The export kept stopping"}
    )
    assert (r.json()["status"], r.json()["failure_reason"]) == (
        "failed",
        "The export kept stopping",
    )
    missing = f"{settings.API_V1_STR}/private/exports/{uuid.uuid4()}/state"
    assert client.post(missing, json={"status": "failed"}).status_code == 404


def test_export_render_fixture_makes_a_real_mp4(
    client: TestClient, superuser_token_headers: dict[str, str], db: Session
) -> None:
    export_id = _export_for_fixture_tests(client, db, superuser_token_headers)
    api = settings.API_V1_STR
    r = client.post(f"{api}/private/exports/{export_id}/render")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "done"
    assert body["size_bytes"] > 0
    assert abs(body["duration"] - 1.5) < 0.2
    link = client.get(
        f"{api}/exports/{export_id}/download", headers=superuser_token_headers
    ).json()
    file = client.get(link["url"])
    assert file.status_code == 200
    assert file.headers["content-type"] == "video/mp4"


def test_score_match_fixture_gives_a_decoded_match(
    client: TestClient, superuser_token_headers: dict[str, str], db: Session
) -> None:
    owner = crud.get_user_by_email(session=db, email=settings.FIRST_SUPERUSER)
    assert owner
    video = Video(
        owner_id=owner.id, filename="doubles.mp4", storage_path="x/original.mp4",
        status="queued", duration=300.0, match_type="doubles", track_score=True,
        score_status="needs_bounds",
    )  # fmt: skip
    db.add(video)
    db.commit()
    api = settings.API_V1_STR
    winners = ["near", "near", "far", "near", None, "far", "near", "far", "near"]
    r = client.post(
        f"{api}/private/videos/{video.id}/score-match",
        json={"winners": winners, "hidden": [3], "blind": [6], "short": [8]},
    )
    assert r.status_code == 200, r.text
    assert (r.json()["status"], r.json()["score_status"]) == ("done", "needs_bounds")
    rallies = client.get(
        f"{api}/videos/{video.id}/rallies", headers=superuser_token_headers
    ).json()["data"]
    # One rally hidden (no chapter); every 20 s, 8 s long, the 8th cut to 1 s
    assert len(rallies) == 8
    assert (rallies[0]["start"], rallies[0]["end"]) == (10.0, 18.0)
    assert rallies[7]["end"] - rallies[7]["start"] == 1.0
    r = client.patch(
        f"{api}/videos/{video.id}",
        headers=superuser_token_headers,
        json={
            "match_start_rally_id": rallies[0]["id"],
            "match_end_rally_id": rallies[-1]["id"],
        },
    )
    assert r.status_code == 200, r.text
    score = client.get(
        f"{api}/videos/{video.id}/score", headers=superuser_token_headers
    ).json()
    # Decoded from the fixture's evidence alone: nothing left to read
    assert (score["evidence"], score["evidence_missing"]) == ("ready", 0)
    assert [m["before_rally_id"] for m in score["missed_points"]] == [rallies[3]["id"]]
    kinds = {
        q["kind"]
        for q in client.get(
            f"{api}/videos/{video.id}/score/questions",
            headers=superuser_token_headers,
        ).json()["data"]
    }
    assert kinds == {"missed_point", "real_rally", "last_point"}
    assert any(r["unsure"] for r in score["rallies"])


def test_export_scoreboard_fixture_resolves_like_the_worker(
    client: TestClient, superuser_token_headers: dict[str, str], db: Session
) -> None:
    """A reel of rally 2 then rally 1 (reordered) under one scoreboard: the pieces
    follow the source time of the clip underneath."""
    owner = crud.get_user_by_email(session=db, email=settings.FIRST_SUPERUSER)
    assert owner
    video = Video(
        owner_id=owner.id, filename="doubles.mp4", storage_path="x/original.mp4",
        status="queued", duration=300.0, match_type="doubles", track_score=True,
        score_status="needs_bounds", near_name="Britney & Mai",
    )  # fmt: skip
    db.add(video)
    db.commit()
    api, h = settings.API_V1_STR, superuser_token_headers
    r = client.post(
        f"{api}/private/videos/{video.id}/score-match",
        json={"winners": ["near", "far", "near"]},
    )
    assert r.status_code == 200, r.text
    ids = [
        x["id"]
        for x in client.get(f"{api}/videos/{video.id}/rallies", headers=h).json()[
            "data"
        ]
    ]
    client.patch(
        f"{api}/videos/{video.id}",
        headers=h,
        json={"match_start_rally_id": ids[0], "match_end_rally_id": ids[-1]},
    )
    # Rally 2 (30-38 s) with 2 s around it, then rally 1 (10-18 s)
    edit = {
        "segments": [
            {"id": "b", "start": 28.0, "end": 40.0},
            {"id": "a", "start": 8.0, "end": 20.0},
        ],
        "overlays": [
            {
                "id": "s",
                "type": "score",
                "start": 0,
                "end": 24,
                "x": 0,
                "y": 0,
                "size": 0.04,
            },
        ],  # fmt: skip
    }
    r = client.put(
        f"{api}/videos/{video.id}/reel",
        headers=h,
        json={"title": "Score", "edit": edit, "updated_at": None},
    )
    assert r.status_code == 201, r.text
    export_id = client.post(
        f"{api}/videos/{video.id}/reel/exports", headers=h, json={}
    ).json()["id"]
    pieces = client.get(f"{api}/private/exports/{export_id}/scoreboard").json()
    shown = [
        (p["start"], p["end"], p["board"]["near"], p["board"]["far"]) for p in pieces
    ]
    # Rally 2's clip: 1-0 going into it and during it, 1-1 after its end (output 10);
    # rally 1's clip (output 12 on): before the match nothing, during it 0-0, then 1-0
    assert shown == [
        (0.0, 10.0, 1, 0),
        (10.0, 12.0, 1, 1),
        (14.0, 22.0, 0, 0),
        (22.0, 24.0, 1, 0),
    ]
    assert pieces[0]["board"]["near_name"] == "Britney & Mai"
    assert pieces[0]["board"]["far_name"] == "Side B"
