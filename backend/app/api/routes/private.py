import dataclasses
import gzip
import importlib
import importlib.util
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlmodel import col, delete

from app import crud, thumbnails, trajectory
from app.api.deps import SessionDep
from app.core.config import settings
from app.core.security import get_password_hash
from app.models import (
    EXPORT_SIZES,
    EndChange,
    EvidenceJob,
    Export,
    ExportFailureReason,
    ExportPublic,
    RallyEvidence,
    Team,
    User,
    UserPublic,
    Video,
    VideoPublic,
    get_datetime_utc,
)
from app.scoring import scoreboard

router = APIRouter(tags=["private"], prefix="/private")


class PrivateUserCreate(BaseModel):
    email: str
    password: str
    full_name: str
    is_verified: bool = False


@router.post("/users/", response_model=UserPublic)
def create_user(user_in: PrivateUserCreate, session: SessionDep) -> Any:
    """
    Create a new user.
    """

    user = User(
        email=user_in.email,
        full_name=user_in.full_name,
        hashed_password=get_password_hash(user_in.password),
    )

    session.add(user)
    session.commit()

    return user


class PrivateTrajectory(BaseModel):
    """The worker's trajectory file contents (see app/trajectory.py)."""

    fps: float = Field(gt=0)
    visible: list[int]
    x: list[float | None]
    y: list[float | None]


class PrivateRally(BaseModel):
    start: float
    end: float
    confidence: float | None = None
    is_maybe: bool = False


class PrivateAnalysis(BaseModel):
    rallies: list[tuple[float, float] | PrivateRally] = Field(
        description="[start, end] pairs, or objects with confidence / is_maybe"
    )
    suggestions: list[PrivateRally] = Field(
        default=[],
        description="Candidates the detector hid (start, end, confidence): stored as "
        '"possibly missed" rally suggestions for the review queue',
    )
    detector_version: str | None = "test-fixture"
    trajectory: PrivateTrajectory | None = None
    thumbnails: bool = Field(
        default=False,
        description="Make the thumbnail strip from the uploaded file (needs ffmpeg)",
    )


def _make_thumbnails(video: Video) -> None:
    """The worker's thumbnail strip, from the uploaded file. Loaded from worker/ by
    path: the API doesn't depend on the worker package (dev-only fixture)."""
    source = Path(__file__).resolve().parents[4] / "worker" / "thumbnail_strip.py"
    spec = importlib.util.spec_from_file_location("thumbnail_strip", source)
    assert spec and spec.loader
    strip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(strip)
    out = thumbnails.thumbnails_dir(video.id)
    out.parent.mkdir(parents=True, exist_ok=True)
    strip.generate_thumbnails(str(settings.STORAGE_DIR / video.storage_path), str(out))


@router.post("/videos/{id}/analysis", response_model=VideoPublic)
def set_analysis(id: uuid.UUID, body: PrivateAnalysis, session: SessionDep) -> Any:
    """
    Test fixture: finish a video as the worker would, with these rallies (and
    optionally a shuttle trajectory and the thumbnail strip), without running the ML
    pipeline. Goes through crud.finish_video like a real worker.
    """
    video = session.get(Video, id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")
    # Pretend a worker claimed it: finish_video only writes to a claimed video.
    claim_id = uuid.uuid4()
    video.status = "processing"
    video.claim_id = claim_id
    session.add(video)
    session.commit()
    if body.trajectory is not None:
        path = trajectory.trajectory_path(id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as fh:
            json.dump({"version": 1, **body.trajectory.model_dump()}, fh)
        os.replace(tmp, path)
    if body.thumbnails:
        _make_thumbnails(video)
    rallies = [
        crud.DetectedRally(r.start, r.end, r.confidence, r.is_maybe)
        if isinstance(r, PrivateRally)
        else crud.DetectedRally(*r)
        for r in body.rallies
    ]
    crud.finish_video(
        session=session,
        video_id=id,
        claim_id=claim_id,
        rallies=rallies,
        detector_version=body.detector_version,
        suggestions=[
            crud.DetectedRally(r.start, r.end, r.confidence) for r in body.suggestions
        ],
    )
    session.refresh(video)
    return crud.get_video_public(session=session, video=video)


# --- Reel exports (tests drive an export without a running worker) ----------------

WORKER_DIR = Path(__file__).resolve().parents[4] / "worker"


class PrivateExportState(BaseModel):
    status: Literal["queued", "processing", "failed"]
    progress: float = Field(default=0.0, ge=0, le=1)
    failure_reason: ExportFailureReason = ExportFailureReason.UNKNOWN


def _private_export(session: SessionDep, id: uuid.UUID) -> Export:
    export = session.get(Export, id)
    if export is None or export.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Export not found")
    return export


@router.post("/exports/{id}/state", response_model=ExportPublic)
def set_export_state(
    id: uuid.UUID, body: PrivateExportState, session: SessionDep
) -> Any:
    """
    Test fixture: put an export where a worker would (rendering at some progress,
    or failed with a reason), without rendering. Takes a new claim, so a real
    worker that has it stops writing to it (its writes check the claim).
    """
    export = _private_export(session, id)
    export.status = body.status
    export.progress = body.progress if body.status == "processing" else 0.0
    export.claim_id = uuid.uuid4() if body.status == "processing" else None
    export.failure_reason = (
        body.failure_reason.value if body.status == "failed" else None
    )
    export.error = "test fixture" if body.status == "failed" else None
    export.updated_at = get_datetime_utc()
    session.add(export)
    session.commit()
    session.refresh(export)
    return crud.export_public(export)


def _reel_export_module() -> Any:
    """The worker's renderer, loaded from worker/ (the API doesn't depend on the
    worker package; dev-only fixture). Its own imports are top-level worker modules."""
    if str(WORKER_DIR) not in sys.path:
        sys.path.append(str(WORKER_DIR))
    return importlib.import_module("reel_export")


def _resolved_snapshot(session: SessionDep, export: Export) -> dict[str, Any]:
    steps = crud.scoreboard_steps(session=session, video_id=export.video_id)
    return scoreboard.resolve_score_overlays(export.snapshot, steps)


@router.get("/exports/{id}/scoreboard")
def read_export_scoreboard(id: uuid.UUID, session: SessionDep) -> list[dict[str, Any]]:
    """
    Test fixture: the export's scoreboard pieces with the numbers the worker would
    draw now ({start, end, x, y, size, board} in output seconds; see
    app/scoring/scoreboard.py), so a test can compare them with the app's preview.
    """
    export = _private_export(session, id)
    return [
        o
        for o in _resolved_snapshot(session, export)["overlays"]
        if o.get("type") == "scoreboard"
    ]


@router.post("/exports/{id}/render", response_model=ExportPublic)
def render_export_now(id: uuid.UUID, session: SessionDep) -> Any:
    """
    Test fixture: render the export now, inside this request, with the worker's
    renderer (ffmpeg; a few seconds for a short clip), and finish it like a worker:
    a real MP4 behind GET /exports/{id}/download.
    """
    export = _private_export(session, id)
    video = session.get(Video, export.video_id)
    assert video is not None
    claim_id = uuid.uuid4()
    export.status = "processing"
    export.claim_id = claim_id
    export.failure_reason = None
    export.error = None
    session.add(export)
    session.commit()
    width, height = EXPORT_SIZES[(export.format, export.quality)]
    # Its own file name: a worker that took this export first (e.g. after a retry
    # queued it) renders to {export.id}.mp4(.part) and, losing the claim, deletes its
    # partial file; sharing the name, it deleted this one too (a 500 in the e2e tests)
    relative = f"{video.id}/exports/{export.id}-{claim_id.hex[:8]}.mp4"
    result = _reel_export_module().render_export(
        str(settings.STORAGE_DIR / video.storage_path),
        # Score overlays get their numbers as the worker gives them (run_worker)
        _resolved_snapshot(session, export),
        width,
        height,
        str(settings.STORAGE_DIR / relative),
        log=lambda _line: None,
    )
    crud.finish_export(
        session=session,
        export_id=export.id,
        claim_id=claim_id,
        output_path=relative,
        size_bytes=int(result["size_bytes"]),
        duration=float(result["duration"]),
    )
    session.refresh(export)
    return crud.export_public(export)


# --- Scoring (tests get a scored match without the pose model) ---------------------

BACKEND_DIR = Path(__file__).resolve().parents[3]


class PrivateScoreMatch(BaseModel):
    winners: list[Team | None] = Field(
        description="Each rally's winner in order (null: not a point)"
    )
    hidden: list[int] = Field(
        default=[],
        description="Indexes of points that were played but get no chapter (a missed "
        "point: a 30 s gap with two serve set-ups before the next rally)",
    )
    blind: list[int] = Field(
        default=[],
        description="Rally numbers (1..) whose serve wasn't seen: the point before "
        "them becomes unsure",
    )
    short: list[int] = Field(
        default=[],
        description="Rally numbers (1..) cut to 1 s with no serve set-up: a 'real "
        "rally?' question",
    )
    stays: list[EndChange] = Field(
        default=[],
        description="End changes where the players didn't switch (they do by the "
        "rules otherwise): a 'did they switch ends?' question",
    )


def _score_builder() -> Any:
    """tests/scoring/builder.py, loaded by path (dev-only fixture)."""
    source = BACKEND_DIR / "tests" / "scoring" / "builder.py"
    spec = importlib.util.spec_from_file_location("score_builder", source)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@router.post("/videos/{id}/score-match", response_model=VideoPublic)
def set_score_match(id: uuid.UUID, body: PrivateScoreMatch, session: SessionDep) -> Any:
    """
    Test fixture: finish a video as the worker would with the rallies of a doubles
    match with these winners (one every 20 s from 10 s, 8 s long: the backend's
    scoring test builder), and the serve evidence a perfect read would give, as the
    evidence job would store it. No evidence job is left queued, so the score is
    decoded from this evidence only. The video's match settings (doubles, scoring,
    names, first rally) are the caller's: upload form fields or PATCH.
    """
    builder = _score_builder()
    spec, evidence = builder.build(body.winners, hidden=body.hidden, stays=body.stays)
    for number in body.short:
        r = spec[number - 1]
        spec[number - 1] = dataclasses.replace(r, end=r.start + 1.0)
        evidence[r.id] = dataclasses.replace(
            evidence[r.id], end=r.start + 1.0, setup_windows=0
        )
        if r.id + 1 in evidence:
            evidence[r.id + 1] = dataclasses.replace(
                evidence[r.id + 1], prev_end=r.start + 1.0
            )
    for number in body.blind:
        rally_id = spec[number - 1].id
        evidence[rally_id] = dataclasses.replace(
            evidence[rally_id], p_near_serves=None, p_far_court_right=None
        )
    set_analysis(id, PrivateAnalysis(rallies=[(r.start, r.end) for r in spec]), session)
    video = session.get(Video, id)
    assert video is not None
    rallies = crud._ordered_rallies(session, id)
    for rally, built in zip(rallies, spec, strict=True):
        e = evidence[built.id]
        assert rally.id is not None
        session.add(
            RallyEvidence(
                rally_id=rally.id, video_id=id, version="test-fixture", start=e.start,
                end=e.end, prev_end=e.prev_end, p_near_serves=e.p_near_serves,
                p_far_court_right=e.p_far_court_right,
                setup_windows=e.setup_windows, gap_setups=e.gap_setups,
                q_near_landing=e.q_near_landing, landing="clear",
            )
        )  # fmt: skip
    # The evidence is in: no job to read it (a running worker would replace it)
    session.exec(delete(EvidenceJob).where(col(EvidenceJob.video_id) == id))
    crud.redecode_score(session=session, video=video)
    session.commit()
    session.refresh(video)
    return crud.get_video_public(session=session, video=video)
