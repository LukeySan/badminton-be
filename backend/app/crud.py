import json
import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any, Literal, NamedTuple

from sqlalchemy import and_, extract, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlmodel import Session, col, delete, func, select

from app import review
from app.core.config import settings
from app.core.security import get_password_hash, verify_password
from app.models import (
    EXPORT_SIZES,
    MIN_RALLY_SECONDS,
    TRIM_TOLERANCE,
    Correction,
    CorrectionAction,
    ErrorCode,
    EvidenceFailureReason,
    EvidenceJob,
    Export,
    ExportFailureReason,
    ExportPublic,
    ExportSnapshot,
    FailureReason,
    FirstServer,
    Rally,
    RallyChange,
    RallyEvidence,
    RallyPublic,
    RallySuggestion,
    Reel,
    ReelEdit,
    ReelPublic,
    ReviewAnswerIn,
    ReviewChanges,
    ReviewMark,
    ReviewMore,
    ReviewQueue,
    ScoreAnswer,
    ScoreAnswerIn,
    ScoreGap,
    ScorePublic,
    ScoreQuestion,
    ScoreQuestions,
    ScoreResult,
    SwitchEnds,
    Team,
    User,
    UserCreate,
    UserUpdate,
    Video,
    VideoPublic,
    VideoUpdate,
    export_filename,
    get_datetime_utc,
)
from app.scoring import decoder, score, scoreboard


def create_user(*, session: Session, user_create: UserCreate) -> User:
    db_obj = User.model_validate(
        user_create, update={"hashed_password": get_password_hash(user_create.password)}
    )
    session.add(db_obj)
    session.commit()
    session.refresh(db_obj)
    return db_obj


def update_user(*, session: Session, db_user: User, user_in: UserUpdate) -> Any:
    user_data = user_in.model_dump(exclude_unset=True)
    extra_data = {}
    if "password" in user_data:
        password = user_data["password"]
        hashed_password = get_password_hash(password)
        extra_data["hashed_password"] = hashed_password
    db_user.sqlmodel_update(user_data, update=extra_data)
    session.add(db_user)
    session.commit()
    session.refresh(db_user)
    return db_user


def get_user_by_email(*, session: Session, email: str) -> User | None:
    statement = select(User).where(User.email == email)
    session_user = session.exec(statement).first()
    return session_user


# Dummy hash to use for timing attack prevention when user is not found
# This is an Argon2 hash of a random password, used to ensure constant-time comparison
DUMMY_HASH = "$argon2id$v=19$m=65536,t=3,p=4$MjQyZWE1MzBjYjJlZTI0Yw$YTU4NGM5ZTZmYjE2NzZlZjY0ZWY3ZGRkY2U2OWFjNjk"


def authenticate(*, session: Session, email: str, password: str) -> User | None:
    db_user = get_user_by_email(session=session, email=email)
    if not db_user:
        # Prevent timing attacks by running password verification even when user doesn't exist
        # This ensures the response time is similar whether or not the email exists
        verify_password(password, DUMMY_HASH)
        return None
    verified, updated_password_hash = verify_password(password, db_user.hashed_password)
    if not verified:
        return None
    if updated_password_hash:
        db_user.hashed_password = updated_password_hash
        session.add(db_user)
        session.commit()
        session.refresh(db_user)
    return db_user


# Video status changes are single conditional UPDATEs (update(...).where(status in
# ...)), not "load the row, check it in Python, save it": that leaves a gap between
# check and write where two clicks on "process", or two workers claiming a job,
# could both succeed.

# done/failed can be queued again: retry, or reprocess after fixing the court
CAN_QUEUE_FROM = ("uploaded", "done", "failed")
CAN_EDIT_COURT_IN = ("uploaded", "done", "failed")


def set_video_court(
    *, session: Session, video_id: uuid.UUID, corners: list[list[float]]
) -> bool:
    """Returns False if the video is queued/processing (or doesn't exist)."""
    result = session.exec(
        update(Video)
        .where(
            col(Video.id) == video_id,
            col(Video.status).in_(CAN_EDIT_COURT_IN),
        )
        .values(court_corners=corners, updated_at=get_datetime_utc())
    )
    session.commit()
    return result.rowcount == 1


ACTIVE_STATUSES = ("queued", "processing")
QueueResult = Literal["queued", "not_allowed", "limit_reached"]


def queue_video(
    *, session: Session, video_id: uuid.UUID, max_active: int | None = None
) -> QueueResult:
    """Queue a video for processing.

    "not_allowed": wrong status, no court yet, or no such video.
    "limit_reached": the owner already has max_active videos queued or processing.
    The owner's user row is locked while counting, so two "process" clicks at the
    same moment (two tabs, two videos) can't both see a count below the limit.
    """
    can_queue = (
        col(Video.id) == video_id,
        col(Video.status).in_(CAN_QUEUE_FROM),
        col(Video.court_corners).is_not(None),
    )
    if max_active is not None:
        owner_id = session.exec(
            select(Video.owner_id).where(col(Video.id) == video_id)
        ).first()
        if owner_id is None:
            return "not_allowed"
        session.exec(
            select(User.id).where(col(User.id) == owner_id).with_for_update()
        ).one()
        active = session.exec(
            select(func.count())
            .select_from(Video)
            .where(
                col(Video.owner_id) == owner_id,
                col(Video.status).in_(ACTIVE_STATUSES),
            )
        ).one()
        if active >= max_active:
            # "Already queued" is the more useful answer when both apply
            queueable = session.exec(select(Video.id).where(*can_queue)).first()
            session.rollback()  # releases the lock
            return "limit_reached" if queueable else "not_allowed"
    result = session.exec(
        update(Video)
        .where(*can_queue)
        .values(
            status="queued",
            progress=0.0,
            failure_reason=None,
            error=None,
            attempts=0,
            updated_at=get_datetime_utc(),
        )
    )
    session.commit()
    return "queued" if result.rowcount == 1 else "not_allowed"


def delete_video(*, session: Session, video_id: uuid.UUID) -> bool:
    """Delete the video unless a worker is processing it. Its rallies and corrections
    go with it (database cascade); the caller removes the files.

    One conditional DELETE: if a worker claims the video at the same moment, the row
    lock decides who goes first, so a video is never deleted mid-processing.
    Returns False if nothing was deleted (processing, or already gone)."""
    result = session.exec(
        delete(Video).where(
            col(Video.id) == video_id, col(Video.status) != "processing"
        )
    )
    session.commit()
    return result.rowcount == 1


# --- Video lists with rally stats ---------------------------------------------
# rally_count / play_seconds come from one GROUP BY over the rallies, joined onto
# the video query, so a list of N videos is still one query, not N + 1.


def _rally_stats() -> Any:
    return (
        select(
            col(Rally.video_id).label("video_id"),
            func.count().label("rally_count"),
            func.sum(col(Rally.end) - col(Rally.start)).label("play_seconds"),
        )
        .group_by(col(Rally.video_id))
        .subquery()
    )


def _to_public(
    video: Video, rally_count: int | None, play_seconds: float | None
) -> VideoPublic:
    return VideoPublic.model_validate(
        video,
        update={
            "rally_count": rally_count or 0,
            "play_seconds": round(play_seconds or 0.0, 2),
        },
    )


def list_videos(
    *, session: Session, owner_id: uuid.UUID | None, skip: int = 0, limit: int = 100
) -> tuple[list[VideoPublic], int]:
    """Videos newest first, with rally stats, and the total count.
    owner_id=None means everyone's videos."""
    stats = _rally_stats()
    statement = select(Video, stats.c.rally_count, stats.c.play_seconds).outerjoin(
        stats, col(Video.id) == stats.c.video_id
    )
    count_statement = select(func.count()).select_from(Video)
    if owner_id is not None:
        statement = statement.where(col(Video.owner_id) == owner_id)
        count_statement = count_statement.where(col(Video.owner_id) == owner_id)
    rows = session.exec(
        statement.order_by(col(Video.created_at).desc(), col(Video.id))
        .offset(skip)
        .limit(limit)
    ).all()
    count = session.exec(count_statement).one()
    return [_to_public(video, n, s) for video, n, s in rows], count


def get_video_public(*, session: Session, video: Video) -> VideoPublic:
    """One video as the API returns it, with its rally stats."""
    rally_count, play_seconds = session.exec(
        select(
            func.count(col(Rally.id)),
            func.sum(col(Rally.end) - col(Rally.start)),
        ).where(col(Rally.video_id) == video.id)
    ).one()
    return _to_public(video, rally_count, play_seconds)


# --- Worker jobs ------------------------------------------------------------
# Workers may run on several machines at once (Mac, 2070 PC, laptop). Heartbeat
# times use the database's clock (func.now()), not each machine's, so clock
# differences between machines can't make a healthy job look stale.

MAX_ATTEMPTS = 3
MAX_ERROR_LENGTH = 2000

# Three kinds of jobs share this machinery: videos (rally analysis), exports (reel
# renders) and evidence jobs (serve reads for scoring). Same columns (status,
# progress, claim_id, claimed_by, attempts, updated_at, failure_reason, error), so
# one generic implementation each; exports also have a soft delete, and a deleted
# export is no longer a job.


def _live_job[J: (Video, Export, EvidenceJob)](model: type[J]) -> tuple[Any, ...]:
    return (col(Export.deleted_at).is_(None),) if model is Export else ()


def _claimed_job[J: (Video, Export, EvidenceJob)](
    model: type[J], job_id: uuid.UUID, claim_id: uuid.UUID
) -> tuple[Any, ...]:
    """WHERE clause for "this worker still owns this job"."""
    return (
        col(model.id) == job_id,
        col(model.status) == "processing",
        col(model.claim_id) == claim_id,
        *_live_job(model),
    )


def _claimed(video_id: uuid.UUID, claim_id: uuid.UUID) -> tuple[Any, ...]:
    return _claimed_job(Video, video_id, claim_id)


def _claim_next[J: (Video, Export, EvidenceJob)](
    session: Session, model: type[J], claimed_by: str
) -> J | None:
    """Take the oldest queued job and mark it processing, or return None.

    FOR UPDATE locks the selected row until commit; SKIP LOCKED makes another
    worker claiming at the same moment skip that row and take the next job,
    instead of waiting for the lock and then finding nothing.
    """
    job_id = session.exec(
        select(model.id)
        .where(col(model.status) == "queued", *_live_job(model))
        # updated_at = when it was queued: nothing else changes a queued job
        .order_by(col(model.updated_at), col(model.created_at))
        .limit(1)
        .with_for_update(skip_locked=True)
    ).first()
    if job_id is None:
        session.rollback()  # end the transaction
        return None
    session.exec(
        update(model)
        .where(col(model.id) == job_id)
        .values(
            status="processing",
            progress=0.0,
            failure_reason=None,
            error=None,
            claim_id=uuid.uuid4(),
            claimed_by=claimed_by[:255],
            attempts=col(model.attempts) + 1,
            updated_at=func.now(),
        )
    )
    session.commit()
    return session.get(model, job_id)


def _heartbeat[J: (Video, Export, EvidenceJob)](
    session: Session,
    model: type[J],
    job_id: uuid.UUID,
    claim_id: uuid.UUID,
    progress: float,
) -> bool:
    result = session.exec(
        update(model)
        .where(*_claimed_job(model, job_id, claim_id))
        .values(progress=min(max(progress, 0.0), 1.0), updated_at=func.now())
    )
    session.commit()
    return result.rowcount == 1


def _fail[J: (Video, Export, EvidenceJob)](
    session: Session,
    model: type[J],
    job_id: uuid.UUID,
    claim_id: uuid.UUID,
    reason: str,
    error: str,
) -> bool:
    result = session.exec(
        update(model)
        .where(*_claimed_job(model, job_id, claim_id))
        .values(
            status="failed",
            failure_reason=reason,
            error=error[:MAX_ERROR_LENGTH],
            claim_id=None,
            updated_at=func.now(),
        )
    )
    session.commit()
    return result.rowcount == 1


def _release[J: (Video, Export, EvidenceJob)](
    session: Session, model: type[J], job_id: uuid.UUID, claim_id: uuid.UUID
) -> bool:
    result = session.exec(
        update(model)
        .where(*_claimed_job(model, job_id, claim_id))
        .values(
            status="queued",
            progress=0.0,
            claim_id=None,
            attempts=col(model.attempts) - 1,
            updated_at=func.now(),
        )
    )
    session.commit()
    return result.rowcount == 1


def _requeue_stale[J: (Video, Export, EvidenceJob)](
    session: Session,
    model: type[J],
    stale_after: timedelta,
    max_attempts: int,
    gave_up_reason: str,
) -> tuple[int, int]:
    stale = (
        col(model.status) == "processing",
        col(model.updated_at) < func.now() - stale_after,
        *_live_job(model),
    )
    failed = session.exec(
        update(model)
        .where(*stale, col(model.attempts) >= max_attempts)
        .values(
            status="failed",
            failure_reason=gave_up_reason,
            error=(
                f"Processing stopped responding {max_attempts} times "
                "(the worker crashed or lost its connection)."
            ),
            claim_id=None,
            updated_at=func.now(),
        )
    )
    requeued = session.exec(
        update(model)
        .where(*stale, col(model.attempts) < max_attempts)
        .values(status="queued", progress=0.0, claim_id=None, updated_at=func.now())
    )
    session.commit()
    return requeued.rowcount, failed.rowcount


def claim_next_video(*, session: Session, claimed_by: str) -> Video | None:
    """Take the oldest queued video and mark it processing, or return None."""
    return _claim_next(session, Video, claimed_by)


def heartbeat_video(
    *, session: Session, video_id: uuid.UUID, claim_id: uuid.UUID, progress: float
) -> bool:
    """Refresh the heartbeat and progress. False = the job is no longer ours."""
    return _heartbeat(session, Video, video_id, claim_id, progress)


class DetectedRally(NamedTuple):
    """One rally as the worker's detector returns it (seconds)."""

    start: float
    end: float
    confidence: float | None = None
    is_maybe: bool = False


def finish_video(
    *,
    session: Session,
    video_id: uuid.UUID,
    claim_id: uuid.UUID,
    rallies: Sequence[DetectedRally],
    detector_version: str | None = None,
    source: str = "rules",
    suggestions: Sequence[DetectedRally] = (),
) -> bool:
    """Replace the video's rallies and mark it done, in one transaction, so the app
    never sees "done" with old or half-written rallies. False = no longer ours.
    detector_version is recorded on the video (which detector made these rallies).
    suggestions: candidates the detector hid (v1.1: classifier < 0.2), stored as
    "missed rally" suggestions for the review queue."""
    result = session.exec(
        update(Video)
        .where(*_claimed(video_id, claim_id))
        .values(
            status="done",
            progress=1.0,
            claim_id=None,
            detector_version=detector_version,
            # New rallies, new ids: the match's first/last rally must be confirmed again
            match_start_rally_id=None,
            match_end_rally_id=None,
            updated_at=func.now(),
        )
    )
    if result.rowcount != 1:
        session.rollback()
        return False
    session.exec(delete(Rally).where(col(Rally.video_id) == video_id))
    # The detector's bounds are kept separately, for when the user corrects them
    new_rallies = [
        Rally(video_id=video_id, start=r.start, end=r.end, source=source,
              detected_start=r.start, detected_end=r.end,
              confidence=r.confidence, is_maybe=r.is_maybe)
        for r in rallies
    ]  # fmt: skip
    session.add_all(new_rallies)
    replace_detector_suggestions(session=session, video_id=video_id, found=suggestions)
    # Ignored review items and deleted rallies were about the old rallies: start
    # afresh (the user's own scoring answers stay: they're anchored by time)
    session.exec(delete(ReviewMark).where(col(ReviewMark.video_id) == video_id))
    session.exec(
        delete(ScoreGap).where(
            col(ScoreGap.video_id) == video_id, col(ScoreGap.source) == "deleted"
        )
    )
    # Reels aren't touched: their segments are times. Labels of the old rallies now
    # read as null (ReelEdit.with_known_rallies).
    session.flush()
    # Scoring: back to "confirm the match's rallies", and evidence for the new ones
    video = session.exec(
        select(Video)
        .where(col(Video.id) == video_id)
        .execution_options(populate_existing=True)
    ).one()
    redecode_score(session=session, video=video)
    session.commit()
    return True


def fail_video(
    *,
    session: Session,
    video_id: uuid.UUID,
    claim_id: uuid.UUID,
    reason: FailureReason,
    error: str,
) -> bool:
    """Mark the video failed: `reason` is shown to the user, `error` (technical
    details) stays internal. False = no longer ours."""
    return _fail(session, Video, video_id, claim_id, reason, error)


def release_video(
    *, session: Session, video_id: uuid.UUID, claim_id: uuid.UUID
) -> bool:
    """Put a job back in the queue, e.g. when the worker is stopped with Ctrl+C.
    Doesn't count as an attempt."""
    return _release(session, Video, video_id, claim_id)


def requeue_stale_videos(
    *, session: Session, stale_after: timedelta, max_attempts: int = MAX_ATTEMPTS
) -> tuple[int, int]:
    """Rescue jobs whose worker stopped sending heartbeats (crashed, lost its
    connection, machine went to sleep). Re-queues them, or fails them once they have
    used up max_attempts, so a video that crashes the worker every time doesn't
    loop forever. Returns (requeued, failed)."""
    return _requeue_stale(
        session, Video, stale_after, max_attempts, FailureReason.KEPT_STOPPING
    )


def queue_stats(*, session: Session) -> tuple[int, int, float | None]:
    """(queued, processing, seconds the oldest queued video has waited) in one
    query. Uses the database clock, like the heartbeats."""
    queued = col(Video.status) == "queued"
    n_queued, n_processing, oldest = session.exec(
        select(
            func.count().filter(queued),
            func.count().filter(col(Video.status) == "processing"),
            extract(
                "epoch", func.now() - func.min(col(Video.updated_at)).filter(queued)
            ),
        )
    ).one()
    return n_queued, n_processing, None if oldest is None else float(oldest)


# --- Reels --------------------------------------------------------------------
# Soft delete: deleted_at is set and the reel disappears from the API, but the row
# stays (undo, support, and what people delete is useful to know later).


def _live_reel(reel_id: uuid.UUID) -> tuple[Any, ...]:
    return (col(Reel.id) == reel_id, col(Reel.deleted_at).is_(None))


def lock_video_for_reel_save(*, session: Session, video_id: uuid.UUID) -> None:
    """FOR SHARE on the video row until the caller's commit: rally corrections and
    re-analysis (which lock or update that row) wait until the reel is saved, so its
    rally labels are checked against the rallies as they are when it's written."""
    session.exec(
        select(Video.id).where(col(Video.id) == video_id).with_for_update(read=True)
    ).one()


def video_rally_bounds(
    *, session: Session, video_id: uuid.UUID
) -> dict[int, tuple[float, float]]:
    rows = session.exec(
        select(Rally.id, Rally.start, Rally.end).where(col(Rally.video_id) == video_id)
    ).all()
    return {i: (start, end) for i, start, end in rows if i is not None}


def reel_public(*, session: Session, reel: Reel) -> ReelPublic:
    """The reel as the API returns it. A segment's rally_id is a label: one of a
    rally deleted since (a correction, re-analysis) reads as null; the stored reel
    isn't changed, so an editor that has it open isn't disturbed."""
    known = set(video_rally_bounds(session=session, video_id=reel.video_id))
    edit = ReelEdit.model_validate(reel.edit).with_known_rallies(known)
    return ReelPublic.model_validate(reel, update={"edit": edit})


def list_reels(
    *, session: Session, video_id: uuid.UUID, skip: int = 0, limit: int = 100
) -> tuple[Sequence[Reel], int]:
    """A video's reels (not deleted), most recently saved first, and the total."""
    live = (col(Reel.video_id) == video_id, col(Reel.deleted_at).is_(None))
    reels = session.exec(
        select(Reel)
        .where(*live)
        .order_by(col(Reel.updated_at).desc(), col(Reel.id))
        .offset(skip)
        .limit(limit)
    ).all()
    count = session.exec(select(func.count()).select_from(Reel).where(*live)).one()
    return reels, count


def create_reel(
    *, session: Session, video: Video, title: str, edit: ReelEdit
) -> Reel | None:
    """Create the video's reel; None if it already has one (one per video).
    INSERT ... ON CONFLICT DO NOTHING on the partial unique index: of two creates at
    the same moment exactly one inserts, the other gets None (no error, no retry)."""
    now = get_datetime_utc()
    reel_id = session.exec(
        pg_insert(Reel)
        .values(
            id=uuid.uuid4(),
            video_id=video.id,
            owner_id=video.owner_id,
            title=title,
            edit=edit.model_dump(mode="json"),
            created_at=now,
            updated_at=now,
        )
        .on_conflict_do_nothing(
            index_elements=[col(Reel.video_id)],
            index_where=col(Reel.deleted_at).is_(None),
        )
        .returning(col(Reel.id))
    ).first()
    session.commit()
    return None if reel_id is None else session.get(Reel, reel_id[0])


def get_video_reel(*, session: Session, video_id: uuid.UUID) -> Reel | None:
    """The video's reel (not deleted), or None."""
    return session.exec(
        select(Reel).where(
            col(Reel.video_id) == video_id, col(Reel.deleted_at).is_(None)
        )
    ).first()


def save_video_reel(
    *,
    session: Session,
    video: Video,
    title: str,
    edit: ReelEdit,
    expected_updated_at: datetime | None,
) -> tuple[Reel | None, bool]:
    """Create (expected_updated_at None) or update the video's reel, only if it is
    as the caller last saw it: none yet, or unchanged since it was loaded.
    Returns (reel, created); reel None = it changed meanwhile (stale save)."""
    if expected_updated_at is None:
        return create_reel(session=session, video=video, title=title, edit=edit), True
    reel = get_video_reel(session=session, video_id=video.id)
    if reel is None or not update_reel(
        session=session,
        reel_id=reel.id,
        title=title,
        edit=edit,
        expected_updated_at=expected_updated_at,
    ):
        return None, False
    session.refresh(reel)
    return reel, False


def get_reel(*, session: Session, reel_id: uuid.UUID) -> Reel | None:
    """The reel, or None if it doesn't exist or was deleted."""
    return session.exec(select(Reel).where(*_live_reel(reel_id))).first()


def update_reel(
    *,
    session: Session,
    reel_id: uuid.UUID,
    title: str,
    edit: ReelEdit,
    expected_updated_at: datetime,
) -> bool:
    """Replace the title and edit list, only if the reel is unchanged since the
    caller loaded it (updated_at still matches; optimistic locking). One
    conditional UPDATE, so two saves at once can't both pass the check.
    False = changed since, or deleted."""
    result = session.exec(
        update(Reel)
        .where(*_live_reel(reel_id), col(Reel.updated_at) == expected_updated_at)
        .values(
            title=title,
            edit=edit.model_dump(mode="json"),
            updated_at=get_datetime_utc(),
        )
    )
    session.commit()
    return result.rowcount == 1


def soft_delete_reel(*, session: Session, reel_id: uuid.UUID) -> bool:
    """False if the reel doesn't exist or was already deleted."""
    result = session.exec(
        update(Reel).where(*_live_reel(reel_id)).values(deleted_at=get_datetime_utc())
    )
    session.commit()
    return result.rowcount == 1


# --- Rally corrections ----------------------------------------------------------
# Each correction is one transaction: lock the video row (so it can't be queued or
# re-analyzed meanwhile, and reel saves wait), change the rallies, log the change in
# `correction`, commit. Reels aren't touched (their segments are times; a deleted
# rally's label reads as null). Refusals raise CorrectionRefused.


class CorrectionRefused(Exception):
    def __init__(
        self, status_code: int, detail: str, code: ErrorCode | None = None
    ) -> None:
        super().__init__(detail)
        self.status_code, self.detail, self.code = status_code, detail, code


def numbered_rallies(*, session: Session, video_id: uuid.UUID) -> list[RallyPublic]:
    rallies = session.exec(
        select(Rally)
        .where(col(Rally.video_id) == video_id)
        .order_by(col(Rally.start), col(Rally.id))
    ).all()
    return [
        RallyPublic(
            id=r.id,
            number=n,
            start=r.start,
            end=r.end,
            confidence=r.confidence,
            is_maybe=r.is_maybe,
        )
        for n, r in enumerate(rallies, 1)
        if r.id is not None
    ]


class _Correction:
    """One correction in progress (see the functions below); also a review answer
    or ignore (one transaction, video locked). Takes the review queue + score before
    the change, so finish() can say what the change moved (review_changes)."""

    def __init__(self, session: Session, video_id: uuid.UUID, user_id: uuid.UUID):
        self.session, self.video_id, self.user_id = session, video_id, user_id
        self.operation_id = uuid.uuid4()
        video = session.exec(
            select(Video).where(col(Video.id) == video_id).with_for_update()
        ).first()
        if video is None:  # deleted by another request meanwhile
            session.rollback()
            raise CorrectionRefused(404, "Video not found")
        if video.status in ACTIVE_STATUSES:
            session.rollback()
            raise CorrectionRefused(
                409, f"Can't change rallies while the video is {video.status}"
            )
        self.video = video
        self.duration = video.duration
        self.rallies = list(
            session.exec(
                select(Rally)
                .where(col(Rally.video_id) == video_id)
                .order_by(col(Rally.start), col(Rally.id))
            ).all()
        )
        self.before = review_snapshot(session=session, video=video)
        self.after = self.before
        self.answered: str | None = None  # the review item being answered
        self.changes: ReviewChanges | None = None

    def refuse(
        self, status_code: int, detail: str, code: ErrorCode | None = None
    ) -> CorrectionRefused:
        self.session.rollback()
        return CorrectionRefused(status_code, detail, code)

    def number(self, rally: Rally) -> int:
        return self.rallies.index(rally) + 1

    def get(self, rally_id: int) -> Rally:
        for rally in self.rallies:
            if rally.id == rally_id:
                return rally
        raise self.refuse(404, "Rally not found")

    def check_times(
        self, start: float, end: float, ignore: Sequence[Rally] = ()
    ) -> None:
        if self.duration is not None and end > self.duration + TRIM_TOLERANCE:
            raise self.refuse(
                422, f"end must be within the video (0-{self.duration:.2f} s)"
            )
        for other in self.rallies:
            if other not in ignore and start < other.end and other.start < end:
                raise self.refuse(
                    409, f"Overlaps rally {self.number(other)} "
                    f"({other.start:.2f}-{other.end:.2f} s)",
                )  # fmt: skip

    def log(
        self,
        action: CorrectionAction,
        before: Rally | None,
        after: Rally | None,
        detected: tuple[float | None, float | None],
    ) -> None:
        self.session.add(
            Correction(
                video_id=self.video_id,
                operation_id=self.operation_id,
                user_id=self.user_id,
                action=action,
                rally_id=before.id if before else None,
                result_rally_id=after.id if after else None,
                original_start=detected[0],
                original_end=detected[1],
                edited_start=after.start if after else None,
                edited_end=after.end if after else None,
            )
        )

    def finish(
        self,
        *,
        added: Sequence[Rally] = (),
        updated: Sequence[Rally] = (),
        deleted: Sequence[int] = (),
    ) -> RallyChange:
        # A rally fix can move the score: re-decode in the same transaction
        redecode_score(session=self.session, video=self.video)
        self.after = review_snapshot(session=self.session, video=self.video)
        self.changes = review.changes(self.before, self.after, self.answered)
        self.session.commit()
        rallies = numbered_rallies(session=self.session, video_id=self.video_id)
        by_id = {r.id: r for r in rallies}
        return RallyChange(
            added=[by_id[r.id] for r in added if r.id in by_id],
            updated=[by_id[r.id] for r in updated if r.id in by_id],
            deleted=list(deleted),
            rallies=rallies,
            review_changes=self.changes,
        )


def _detected(rally: Rally) -> tuple[float | None, float | None]:
    return rally.detected_start, rally.detected_end


def add_rally(
    *,
    session: Session,
    video_id: uuid.UUID,
    user_id: uuid.UUID,
    start: float,
    end: float,
) -> RallyChange:
    c = _Correction(session, video_id, user_id)
    rally = _add(c, start, end)
    return c.finish(added=[rally])  # no reel points at a new rally


def _add(c: _Correction, start: float, end: float) -> Rally:
    c.check_times(start, end)
    rally = Rally(video_id=c.video_id, start=start, end=end, source="user")
    c.session.add(rally)
    c.session.flush()
    c.log("add", None, rally, (None, None))
    return rally


def edit_rally(
    *,
    session: Session,
    video_id: uuid.UUID,
    user_id: uuid.UUID,
    rally_id: int,
    start: float,
    end: float,
) -> RallyChange:
    c = _Correction(session, video_id, user_id)
    rally = c.get(rally_id)
    c.check_times(start, end, ignore=[rally])
    if (rally.start, rally.end) == (start, end):
        return c.finish()
    rally.start, rally.end = start, end
    rally.is_maybe = False  # the user reshaped it, so it's a rally to them
    session.add(rally)
    c.log("edit", rally, rally, _detected(rally))
    return c.finish(updated=[rally])


def confirm_rally(
    *, session: Session, video_id: uuid.UUID, user_id: uuid.UUID, rally_id: int
) -> RallyChange:
    """The user's answer "yes, that's a rally" to a "maybe". Logged like the other
    corrections: every answer is a training label for the detector."""
    c = _Correction(session, video_id, user_id)
    rally = c.get(rally_id)
    if not rally.is_maybe:
        return c.finish()
    _confirm(c, rally)
    return c.finish(updated=[rally])


def _confirm(c: _Correction, rally: Rally) -> None:
    rally.is_maybe = False
    c.session.add(rally)
    c.log("confirm", rally, rally, _detected(rally))


def unconfirm_rally(
    *, session: Session, video_id: uuid.UUID, user_id: uuid.UUID, rally_id: int
) -> RallyChange:
    """Take back a "yes": the rally is a "maybe" again (the app's undo of confirming
    a maybe, or of deleting one). Logged too, so the later answer wins."""
    c = _Correction(session, video_id, user_id)
    rally = c.get(rally_id)
    if rally.is_maybe:
        return c.finish()
    rally.is_maybe = True
    session.add(rally)
    c.log("unconfirm", rally, rally, _detected(rally))
    return c.finish(updated=[rally])


def delete_rally(
    *, session: Session, video_id: uuid.UUID, user_id: uuid.UUID, rally_id: int
) -> RallyChange:
    c = _Correction(session, video_id, user_id)
    rally = c.get(rally_id)
    _delete(c, rally)
    return c.finish(deleted=[rally_id])


def _delete(c: _Correction, rally: Rally) -> None:
    assert rally.id is not None
    rally_id = rally.id
    c.log("delete", rally, None, _detected(rally))
    # The match's first/last rally moves to its neighbour inside the match
    video, k = c.video, c.rallies.index(rally)
    first, last = video.match_start_rally_id, video.match_end_rally_id
    if first == rally_id:
        nxt = (
            c.rallies[k + 1].id if k + 1 < len(c.rallies) and last != rally_id else None
        )
        move_match_bounds(video, rally_id, nxt)
    if last == rally_id:
        prev = c.rallies[k - 1].id if k > 0 and first != rally_id else None
        move_match_bounds(video, rally_id, prev)
    # For the score: no point here (the user says it wasn't a rally), unless the
    # serves clearly disagree (then a "missed point?" question; score.compute)
    c.session.add(
        ScoreGap(video_id=c.video_id, t=(rally.start + rally.end) / 2,
                 gap_start=rally.start, gap_end=rally.end, missed_point=False,
                 source="deleted")
    )  # fmt: skip
    c.session.delete(rally)


def split_rally(
    *,
    session: Session,
    video_id: uuid.UUID,
    user_id: uuid.UUID,
    rally_id: int,
    at: float,
) -> RallyChange:
    """The first part keeps the rally's id, the second part is a new rally. Both
    remember the detector's bounds of the rally they came from."""
    c = _Correction(session, video_id, user_id)
    rally = c.get(rally_id)
    if not (rally.start + MIN_RALLY_SECONDS <= at <= rally.end - MIN_RALLY_SECONDS):
        raise c.refuse(
            422, f"Split point must be inside rally {c.number(rally)} "
            f"({rally.start:.2f}-{rally.end:.2f} s)",
        )  # fmt: skip
    second = Rally(
        video_id=video_id,
        start=at,
        end=rally.end,
        source=rally.source,
        detected_start=rally.detected_start,
        detected_end=rally.detected_end,
        confidence=rally.confidence,
    )
    rally.end = at
    rally.is_maybe = False
    session.add_all([rally, second])
    session.flush()
    assert second.id is not None
    if c.video.match_end_rally_id == rally_id:  # the match now ends with the 2nd part
        c.video.match_end_rally_id = second.id
    c.log("split", rally, rally, _detected(rally))
    c.log("split", rally, second, _detected(rally))
    return c.finish(added=[second], updated=[rally])


def merge_rallies(
    *,
    session: Session,
    video_id: uuid.UUID,
    user_id: uuid.UUID,
    rally_ids: Sequence[int],
) -> RallyChange:
    """Two neighbouring rallies become one new rally from the first's start to the
    second's end (a new id: neither old rally survives as it was)."""
    c = _Correction(session, video_id, user_id)
    if len(set(rally_ids)) != 2:
        raise c.refuse(422, "Give two different rallies")
    first, second = sorted((c.get(i) for i in rally_ids), key=c.number)
    if c.number(second) != c.number(first) + 1:
        raise c.refuse(
            409, f"Rallies {c.number(first)} and {c.number(second)} aren't next to "
            "each other; only neighbouring rallies can be merged",
        )  # fmt: skip
    merged = Rally(
        video_id=video_id,
        start=first.start,
        end=second.end,
        source=first.source,
        # The span of the detector's rallies it came from (one side may be the user's)
        detected_start=first.detected_start if first.detected_start is not None
        else second.detected_start,
        detected_end=second.detected_end if second.detected_end is not None
        else first.detected_end,
        confidence=max((r.confidence for r in (first, second)
                        if r.confidence is not None), default=None),
    )  # fmt: skip
    session.add(merged)
    session.flush()
    assert merged.id is not None and first.id is not None and second.id is not None
    c.log("merge", first, merged, _detected(first))
    c.log("merge", second, merged, _detected(second))
    old_ids = {first.id, second.id}
    for old in old_ids:
        move_match_bounds(c.video, old, merged.id)
    session.delete(first)
    session.delete(second)
    return c.finish(added=[merged], deleted=sorted(old_ids))


# --- Exports --------------------------------------------------------------------
# A queued export is a job like a video (claimed with the generic functions above).
# Soft delete: deleted_at hides it from the API; a worker rendering it notices on
# its next heartbeat (the claim no longer matches) and stops.

CreateExportResult = Literal["created", "already_active", "limit_reached"]
_ACTIVE_EXPORT = (
    col(Export.status).in_(ACTIVE_STATUSES),
    col(Export.deleted_at).is_(None),
)


def create_export(
    *,
    session: Session,
    video: Video,
    reel: Reel,
    snapshot: ExportSnapshot,
    quality: str,
    max_active: int,
) -> tuple[Export | None, CreateExportResult]:
    """Queue an export of the reel, unless one of it is already queued/processing,
    or the owner already has max_active exports queued/processing.

    Race-safe like queue_video and create_reel: the owner's user row is locked while
    counting, and the insert is ON CONFLICT DO NOTHING on the partial unique index
    "one active export per reel", so two clicks queue exactly one."""
    session.exec(
        select(User.id).where(col(User.id) == video.owner_id).with_for_update()
    ).one()
    active_for_reel = session.exec(
        select(Export.id).where(col(Export.reel_id) == reel.id, *_ACTIVE_EXPORT)
    ).first()
    if active_for_reel is not None:
        session.rollback()  # "already exporting" is the more useful answer
        return None, "already_active"
    active = session.exec(
        select(func.count())
        .select_from(Export)
        .where(col(Export.owner_id) == video.owner_id, *_ACTIVE_EXPORT)
    ).one()
    if active >= max_active:
        session.rollback()
        return None, "limit_reached"
    now = get_datetime_utc()
    export_id = session.exec(
        pg_insert(Export)
        .values(
            id=uuid.uuid4(),
            video_id=video.id,
            reel_id=reel.id,
            owner_id=video.owner_id,
            title=reel.title,
            status="queued",
            progress=0.0,
            format=snapshot.format,
            quality=quality,
            snapshot=snapshot.model_dump(mode="json"),
            attempts=0,
            created_at=now,
            updated_at=now,
        )
        .on_conflict_do_nothing(
            index_elements=[col(Export.reel_id)],
            index_where=and_(*_ACTIVE_EXPORT),
        )
        .returning(col(Export.id))
    ).first()
    session.commit()
    if export_id is None:
        return None, "already_active"  # queued by another request a moment ago
    export = session.get(Export, export_id[0])
    assert export is not None
    return export, "created"


RetryExportResult = Literal[
    "queued", "not_failed", "expired", "already_active", "limit_reached"
]


def retry_export(
    *, session: Session, export_id: uuid.UUID, max_active: int
) -> RetryExportResult:
    """Queue a failed export again, with the snapshot it was made with (edits made
    since don't change it). Keeps created_at: the edit it shows, and when its file
    expires, stay the same; an expired one can't be retried (export again instead).
    Same rules as create_export, under the same lock on the owner's user row: one
    active export per reel, max_active per owner."""
    export = session.get(Export, export_id)
    if export is None or export.deleted_at is not None:
        return "not_failed"
    session.exec(
        select(User.id).where(col(User.id) == export.owner_id).with_for_update()
    ).one()
    session.refresh(export)  # the status may have changed while we waited
    if export.status != "failed" or export.deleted_at is not None:
        session.rollback()
        return "not_failed"
    if export_expires_at(export) <= get_datetime_utc():
        session.rollback()
        return "expired"
    active_for_reel = session.exec(
        select(Export.id).where(col(Export.reel_id) == export.reel_id, *_ACTIVE_EXPORT)
    ).first()
    if active_for_reel is not None:
        session.rollback()
        return "already_active"
    active = session.exec(
        select(func.count())
        .select_from(Export)
        .where(col(Export.owner_id) == export.owner_id, *_ACTIVE_EXPORT)
    ).one()
    if active >= max_active:
        session.rollback()
        return "limit_reached"
    export.status = "queued"
    export.progress = 0.0
    export.failure_reason = None
    export.error = None
    export.attempts = 0
    export.claim_id = None
    export.claimed_by = None
    export.updated_at = get_datetime_utc()
    session.add(export)
    session.commit()
    return "queued"


def export_public(export: Export) -> ExportPublic:
    width, height = EXPORT_SIZES[(export.format, export.quality)]
    snapshot = ExportSnapshot.model_validate(export.snapshot)
    return ExportPublic.model_validate(
        export,
        update={
            "width": width,
            "height": height,
            "duration": export.duration
            if export.duration is not None
            else snapshot.duration,
            "filename": export_filename(export.title),
            "expires_at": export_expires_at(export),
        },
    )


def export_expires_at(export: Export) -> datetime:
    return export.created_at + timedelta(days=settings.EXPORT_RETENTION_DAYS)


def get_export(*, session: Session, export_id: uuid.UUID) -> Export | None:
    """The export, or None if it doesn't exist or was deleted."""
    return session.exec(
        select(Export).where(
            col(Export.id) == export_id, col(Export.deleted_at).is_(None)
        )
    ).first()


def list_video_exports(
    *, session: Session, video_id: uuid.UUID
) -> tuple[Sequence[Export], int]:
    """A video's exports (not deleted), newest first. All of its reels' exports: a
    finished file stays downloadable even if the reel was deleted and made again."""
    live = (col(Export.video_id) == video_id, col(Export.deleted_at).is_(None))
    exports = session.exec(
        select(Export).where(*live).order_by(col(Export.created_at).desc())
    ).all()
    return exports, len(exports)


def soft_delete_export(*, session: Session, export_id: uuid.UUID) -> str | None:
    """Mark the export deleted. Returns its file's path (relative to STORAGE_DIR)
    for the caller to remove after the commit, "" if it has no file, None if it
    didn't exist or was already deleted. The row is locked first (an UPDATE's
    RETURNING would give the path after clearing it)."""
    row = session.exec(
        select(Export.id, Export.output_path)
        .where(col(Export.id) == export_id, col(Export.deleted_at).is_(None))
        .with_for_update()
    ).first()
    if row is None:
        session.rollback()
        return None
    session.exec(
        update(Export)
        .where(col(Export.id) == export_id)
        .values(deleted_at=get_datetime_utc(), output_path=None)
    )
    session.commit()
    return row[1] or ""


def claim_next_export(*, session: Session, claimed_by: str) -> Export | None:
    """Take the oldest queued export (not deleted) and mark it processing."""
    return _claim_next(session, Export, claimed_by)


def heartbeat_export(
    *, session: Session, export_id: uuid.UUID, claim_id: uuid.UUID, progress: float
) -> bool:
    """False = no longer ours (re-queued as stale, deleted, or its video deleted)."""
    return _heartbeat(session, Export, export_id, claim_id, progress)


def finish_export(
    *,
    session: Session,
    export_id: uuid.UUID,
    claim_id: uuid.UUID,
    output_path: str,
    size_bytes: int,
    duration: float,
) -> bool:
    """Mark the export done with its file. False = no longer ours (the caller then
    removes the file)."""
    result = session.exec(
        update(Export)
        .where(*_claimed_job(Export, export_id, claim_id))
        .values(
            status="done",
            progress=1.0,
            output_path=output_path,
            size_bytes=size_bytes,
            duration=duration,
            claim_id=None,
            updated_at=func.now(),
        )
    )
    session.commit()
    return result.rowcount == 1


def fail_export(
    *,
    session: Session,
    export_id: uuid.UUID,
    claim_id: uuid.UUID,
    reason: ExportFailureReason,
    error: str,
) -> bool:
    return _fail(session, Export, export_id, claim_id, reason, error)


def release_export(
    *, session: Session, export_id: uuid.UUID, claim_id: uuid.UUID
) -> bool:
    return _release(session, Export, export_id, claim_id)


def requeue_stale_exports(
    *, session: Session, stale_after: timedelta, max_attempts: int = MAX_ATTEMPTS
) -> tuple[int, int]:
    return _requeue_stale(
        session, Export, stale_after, max_attempts, ExportFailureReason.KEPT_STOPPING
    )


def purge_exports(*, session: Session, older_than: timedelta) -> tuple[int, list[str]]:
    """Soft-delete exports requested more than `older_than` ago (except ones being
    rendered right now), and collect the files of all deleted exports that still
    have one. Returns (exports deleted now, files to remove). The paths are cleared
    in the same transaction, so a second run finds nothing left to do; remove the
    files after this returns (a crash in between leaves orphan files, never a row
    pointing at a missing file)."""
    expired = session.exec(
        update(Export)
        .where(
            col(Export.deleted_at).is_(None),
            col(Export.status) != "processing",
            col(Export.created_at) < func.now() - older_than,
        )
        .values(deleted_at=func.now())
    ).rowcount
    with_files = session.exec(
        select(Export.id, Export.output_path)
        .where(
            col(Export.deleted_at).is_not(None), col(Export.output_path).is_not(None)
        )
        .with_for_update()
    ).all()
    session.exec(
        update(Export)
        .where(col(Export.id).in_([export_id for export_id, _ in with_files]))
        .values(output_path=None)
    )
    session.commit()
    return expired, [path for _, path in with_files if path]


# --- Automatic scoring --------------------------------------------------------
# Every change that can move the score (rally fixes, match bounds, answers, flipped
# points, new evidence) re-decodes in the same transaction, with the video row
# locked (FOR UPDATE), so the stored ScoreResult always matches the rallies. Decoding
# is CPU-only and takes ~0.3 s for a 20-minute match (app/scoring/decoder.py).
# Rallies whose evidence is missing or was computed for other times get it from a
# small worker job (EvidenceJob) queued right here; the worker re-decodes when done.


class ScoreRefused(Exception):
    def __init__(
        self, status_code: int, detail: str, code: ErrorCode | None = None
    ) -> None:
        super().__init__(detail)
        self.status_code, self.detail, self.code = status_code, detail, code


NOT_DOUBLES_DETAIL = (
    "Score tracking is only available for doubles matches for now (set match_type "
    "to doubles)"
)


def _lock_video(session: Session, video_id: uuid.UUID) -> Video:
    video = session.exec(
        select(Video).where(col(Video.id) == video_id).with_for_update()
    ).first()
    if video is None:
        session.rollback()
        raise ScoreRefused(404, "Video not found")
    return video


def _ordered_rallies(session: Session, video_id: uuid.UUID) -> list[Rally]:
    return list(
        session.exec(
            select(Rally)
            .where(col(Rally.video_id) == video_id)
            .order_by(col(Rally.start), col(Rally.id))
        ).all()
    )


def _rally_in(rally: Rally) -> score.RallyIn:
    assert rally.id is not None
    return score.RallyIn(
        id=rally.id,
        start=rally.start,
        end=rally.end,
        source=rally.source,
        confidence=rally.confidence,
        is_maybe=rally.is_maybe,
        counts=rally.counts_for_score,
        winner=None if rally.score_winner is None else _team(rally.score_winner),
    )


def _team(value: str) -> Team:
    if value not in ("near", "far"):
        raise ValueError(f"not a team: {value!r}")
    return "near" if value == "near" else "far"


def _evidence_in(row: RallyEvidence) -> score.EvidenceIn:
    return score.EvidenceIn(
        start=row.start,
        end=row.end,
        prev_end=row.prev_end,
        p_near_serves=row.p_near_serves,
        p_far_court_right=row.p_far_court_right,
        setup_windows=row.setup_windows,
        gap_setups=row.gap_setups,
        q_near_landing=row.q_near_landing,
    )


def _evidence_rows(
    session: Session, video_id: uuid.UUID
) -> dict[int, score.EvidenceIn]:
    rows = session.exec(
        select(RallyEvidence).where(col(RallyEvidence.video_id) == video_id)
    ).all()
    return {row.rally_id: _evidence_in(row) for row in rows}


def match_bounds_valid(video: Video, rallies: Sequence[Rally]) -> bool:
    ids = {r.id for r in rallies}
    return video.match_start_rally_id in ids and video.match_end_rally_id in ids


def ensure_evidence_job(*, session: Session, video_id: uuid.UUID) -> None:
    """Queue an evidence job unless one is already queued (one may be processing:
    it took its list of rallies when it started). Race-safe: ON CONFLICT DO NOTHING
    on the partial unique index. Doesn't commit."""
    now = get_datetime_utc()
    session.exec(
        pg_insert(EvidenceJob)
        .values(id=uuid.uuid4(), video_id=video_id, status="queued", progress=0.0,
                attempts=0, created_at=now, updated_at=now)
        .on_conflict_do_nothing(
            index_elements=[col(EvidenceJob.video_id)],
            index_where=col(EvidenceJob.status) == "queued",
        )
    )  # fmt: skip


def redecode_score(*, session: Session, video: Video) -> None:
    """Bring the video's score up to date: score_status, the stored ScoreResult, and
    an evidence job if rallies lack evidence. In the caller's transaction (no commit);
    the caller holds the video row lock.

    Evidence (the pose serve-window pass) runs for EVERY doubles video, scored or
    not: its gap scan finds serve set-ups, the review queue's "possibly missed"
    suggestions. Singles / unknown: none (the set-up rule is doubles-only)."""
    if video.match_type != "doubles":
        _score_off(session, video)
        return
    rallies = _ordered_rallies(session, video.id)
    rally_ins = [_rally_in(r) for r in rallies]
    evidence = _evidence_rows(session, video.id)
    if (
        video.status not in ACTIVE_STATUSES
        and rally_ins
        and score.needs_evidence(rally_ins, evidence)
    ):
        ensure_evidence_job(session=session, video_id=video.id)
    if not video.track_score:
        _score_off(session, video)
        return
    if not match_bounds_valid(video, rallies):
        video.score_status = "needs_bounds"
        session.add(video)
        session.exec(delete(ScoreResult).where(col(ScoreResult.video_id) == video.id))
        return
    assert (
        video.match_start_rally_id is not None and video.match_end_rally_id is not None
    )
    gaps = session.exec(
        select(ScoreGap)
        .where(col(ScoreGap.video_id) == video.id)
        .order_by(col(ScoreGap.created_at), col(ScoreGap.id))
    ).all()
    computed = score.compute(
        score.MatchIn(
            rallies=rally_ins,
            start_id=video.match_start_rally_id,
            end_id=video.match_end_rally_id,
            first_server=_first_server(video.first_server),
            evidence=evidence,
            gaps=[
                score.GapIn(
                    g.t,
                    g.missed_point,
                    None if g.winner is None else _team(g.winner),
                    deleted=g.source == "deleted",
                )
                for g in gaps
            ],
            duration=video.duration,
            switched_ends=dict(video.switched_ends or {}),
            switch_setting=_switch_setting(video.players_switch_ends),
            facts=match_facts(video),
        )
    )
    data = computed.data()
    questions = [q.model_dump() for q in computed.questions]
    values = {"data": data, "questions": questions, "updated_at": get_datetime_utc()}
    session.exec(
        pg_insert(ScoreResult)
        .values(video_id=video.id, **values)
        .on_conflict_do_update(index_elements=[col(ScoreResult.video_id)], set_=values)
    )
    # Open questions = the review queue's scoring items (ignored ones don't count)
    items = review.build(_review_input(session, video, (data, questions)))
    video.score_status = "needs_check" if review.score_questions(items) else "ready"
    session.add(video)


def _score_off(session: Session, video: Video) -> None:
    video.score_status = "off"
    session.add(video)
    session.exec(delete(ScoreResult).where(col(ScoreResult.video_id) == video.id))


def _switch_setting(value: str) -> SwitchEnds:
    return "yes" if value == "yes" else "no" if value == "no" else "unsure"


def match_facts(video: Video) -> decoder.Facts | None:
    """The user's match facts as decoder constraints (None: none given)."""
    finals: dict[int, tuple[int, int] | str] = {}
    for game, item in enumerate(video.final_scores or [], 1):
        if item is None:
            continue
        if not item.get("finished", True):
            finals[game] = decoder.UNFINISHED
        else:  # near = team A (near at the match's start)
            finals[game] = (int(item["near"]), int(item["far"]))
    facts = decoder.Facts(games=video.games_played, finals=finals)
    return facts if facts else None


def _first_server(value: str) -> FirstServer:
    return "near" if value == "near" else "far" if value == "far" else "unknown"


def move_match_bounds(video: Video, old_id: int, new_id: int | None) -> None:
    """A correction replaced rally old_id by new_id (None: deleted, no replacement)."""
    if video.match_start_rally_id == old_id:
        video.match_start_rally_id = new_id
    if video.match_end_rally_id == old_id:
        video.match_end_rally_id = new_id


def update_video_match(
    *, session: Session, video_id: uuid.UUID, update: VideoUpdate
) -> tuple[Video, ReviewChanges]:
    """PATCH /videos/{id}, and what it did to the review queue and score. Raises
    ScoreRefused (422/409) for invalid changes."""
    video = _lock_video(session, video_id)
    before = review_snapshot(session=session, video=video)
    changes = update.model_dump(exclude_unset=True)
    if update.final_scores is not None:  # whole objects (finished stored too)
        changes["final_scores"] = [
            None if f is None else f.model_dump() for f in update.final_scores
        ]
    for name in ("near_name", "far_name"):
        if isinstance(changes.get(name), str):
            changes[name] = changes[name].strip() or None
    for key in ("match_type", "first_server", "track_score"):
        if key in changes and changes[key] is None:
            session.rollback()
            raise ScoreRefused(422, f"{key} can't be null")
    match_type = changes.get("match_type", video.match_type)
    if changes.get("track_score", video.track_score) and match_type != "doubles":
        session.rollback()
        raise ScoreRefused(422, NOT_DOUBLES_DETAIL, ErrorCode.NOT_DOUBLES)
    bounds = {"match_start_rally_id", "match_end_rally_id"} & changes.keys()
    if bounds:
        if video.status in ACTIVE_STATUSES:
            session.rollback()
            raise ScoreRefused(
                409,
                f"Can't change the match's rallies while the video is {video.status}",
            )
        rallies = {r.id: r for r in _ordered_rallies(session, video_id)}
        for key in bounds:
            if changes[key] is not None and changes[key] not in rallies:
                session.rollback()
                raise ScoreRefused(
                    422, f"Rally {changes[key]} isn't one of this video's rallies"
                )
        first = rallies.get(
            changes.get("match_start_rally_id", video.match_start_rally_id)
        )
        last = rallies.get(changes.get("match_end_rally_id", video.match_end_rally_id))
        if first is not None and last is not None and first.start > last.start:
            session.rollback()
            raise ScoreRefused(422, "The match's first rally must come before its last")
    games = changes.get("games_played", video.games_played)
    finals = changes.get("final_scores", video.final_scores) or []
    if games is not None and len(finals) > games:
        session.rollback()
        raise ScoreRefused(
            422,
            f"{len(finals)} final scores for {games} game{'s' if games > 1 else ''}",
        )
    unfinished = [
        i for i, f in enumerate(finals, 1) if f and not f.get("finished", True)
    ]
    if games is not None and unfinished and unfinished[0] != games:
        session.rollback()
        raise ScoreRefused(
            422, f"Only game {games}, the last, can be one that didn't finish"
        )
    for key, value in changes.items():
        setattr(video, key, value)
    video.updated_at = get_datetime_utc()
    redecode_score(session=session, video=video)
    moved = review.changes(before, review_snapshot(session=session, video=video))
    session.commit()
    session.refresh(video)
    return video, moved


def _score_video(session: Session, video_id: uuid.UUID) -> Video:
    """Lock a video whose score can be read or answered; ScoreRefused otherwise."""
    video = _lock_video(session, video_id)
    _check_score_available(session, video)
    return video


def _check_score_available(session: Session, video: Video) -> None:
    if video.match_type != "doubles":
        session.rollback()
        raise ScoreRefused(422, NOT_DOUBLES_DETAIL, ErrorCode.NOT_DOUBLES)
    if not video.track_score:
        session.rollback()
        raise ScoreRefused(
            409, "Score tracking is off for this video", ErrorCode.SCORE_OFF
        )
    if video.status in ACTIVE_STATUSES:
        session.rollback()
        raise ScoreRefused(409, f"The video is {video.status}; its rallies will change")
    if video.score_status == "needs_bounds":
        session.rollback()
        raise ScoreRefused(
            409,
            "Confirm the match's first and last rally first (PATCH /videos/{id})",
            ErrorCode.SCORE_NEEDS_BOUNDS,
        )


def _score_result(session: Session, video: Video) -> ScoreResult:
    result = session.get(ScoreResult, video.id)
    # None: e.g. scoring added to the code after the video was set up; no
    # end_changes / facts: decoded before the decoder had them
    if result is None or not {"end_changes", "facts"} <= result.data.keys():
        redecode_score(session=session, video=video)
        session.commit()
        result = session.get(ScoreResult, video.id)
        assert result is not None
    return result


def _evidence_status(session: Session, video_id: uuid.UUID, missing: int) -> str:
    latest = session.exec(
        select(EvidenceJob.status)
        .where(col(EvidenceJob.video_id) == video_id)
        .order_by(col(EvidenceJob.created_at).desc())
        .limit(1)
    ).first()
    if latest in ACTIVE_STATUSES:
        return "pending"
    if latest == "failed" and missing:
        return "failed"
    return "ready"


def get_score(*, session: Session, video_id: uuid.UUID) -> ScorePublic:
    video = _score_video(session, video_id)
    result = _score_result(session, video)
    data = result.data
    missing = int(data.get("evidence_missing", 0))
    items = review.build(_review_input(session, video, (data, result.questions)))
    out = ScorePublic.model_validate(
        {
            **data,
            "status": video.score_status,
            "near_name": video.near_name,
            "far_name": video.far_name,
            "questions": len(review.score_questions(items)),
            "evidence": _evidence_status(session, video.id, missing),
            "evidence_missing": missing,
        }
    )
    session.commit()
    return out


def get_score_questions(*, session: Session, video_id: uuid.UUID) -> ScoreQuestions:
    """The quick check's questions: the review queue's scoring items, as questions
    (so ignoring one in the review hides it here too)."""
    video = _score_video(session, video_id)
    result = _score_result(session, video)
    items = review.build(_review_input(session, video, (result.data, result.questions)))
    questions = review.score_questions(items)
    session.commit()
    return ScoreQuestions(data=questions, count=len(questions))


def _decoder_view(
    result: ScoreResult, rally_id: int | None, question_id: str
) -> dict[str, Any]:
    """What the decoder thought before an answer: the open question (probability,
    reason) and the decoded rally, for the training log."""
    view: dict[str, Any] = {}
    question = next((q for q in result.questions if q.get("id") == question_id), None)
    if question is not None:
        view["question"] = {k: question.get(k) for k in ("id", "probability", "reason")}
    row = next(
        (r for r in result.data.get("rallies", []) if r.get("rally_id") == rally_id),
        None,
    )
    if row is not None:
        view["decoded"] = {k: row.get(k) for k in ("counts", "winner", "confidence")}
    return view


def answer_score_questions(
    *,
    session: Session,
    video_id: uuid.UUID,
    user_id: uuid.UUID,
    answers: Sequence[ScoreAnswerIn],
) -> ScoreQuestions:
    """Apply the answers, log them as training labels, re-decode once."""
    video = _score_video(session, video_id)
    result = _score_result(session, video)
    before = review_snapshot(session=session, video=video)
    rallies = _ordered_rallies(session, video_id)
    for a in answers:
        _apply_score_answer(session, video, result, rallies, a, user_id)
    session.flush()
    redecode_score(session=session, video=video)
    moved = review.changes(before, review_snapshot(session=session, video=video))
    session.commit()
    out = get_score_questions(session=session, video_id=video_id)
    out.review_changes = moved
    return out


def _apply_score_answer(
    session: Session,
    video: Video,
    result: ScoreResult,
    rallies: Sequence[Rally],
    a: ScoreAnswerIn,
    user_id: uuid.UUID,
) -> None:
    """One quick-check answer: change what the decoder reads, and log it (a training
    label). No re-decode, no commit."""
    position = {r.id: k for k, r in enumerate(rallies)}
    if a.rally_id not in position:
        session.rollback()
        raise ScoreRefused(404, f"Rally {a.rally_id} not found")
    k = position[a.rally_id]
    rally = rallies[k]
    log = ScoreAnswer(
        video_id=video.id, user_id=user_id, kind=a.kind, rally_id=rally.id,
        rally_start=rally.start, rally_end=rally.end, answer=a.answer,
        winner=a.winner, decoder=_decoder_view(result, rally.id, f"{a.kind}:{rally.id}"),
    )  # fmt: skip
    if a.kind == "final_scores":  # "clear": the facts go
        log.decoder = {"games_played": video.games_played,
                       "final_scores": video.final_scores}  # fmt: skip
        video.games_played, video.final_scores = None, None
        session.add(video)
    elif a.kind == "switched_ends":
        assert a.change is not None  # ScoreAnswerIn checks it
        video.switched_ends = {**(video.switched_ends or {}),
                               a.change: a.answer == "yes"}  # fmt: skip
        log.decoder = {
            **_decoder_view(result, None, f"switched_ends:{a.change}"),
            "change": a.change,
            "decoded": next(
                (c for c in result.data.get("end_changes", [])
                 if c.get("change") == a.change), None,
            ),
        }  # fmt: skip
        session.add(video)
    elif a.kind == "real_rally":
        rally.counts_for_score = a.answer == "real"
        if a.answer == "not_a_point":
            rally.score_winner = None
        session.add(rally)
    elif a.kind == "last_point":
        rally.score_winner = a.answer
        rally.counts_for_score = True
        session.add(rally)
    else:  # missed_point: the gap before this rally
        gap_start, gap_end = _gap_before(rallies, k)
        log.gap_start, log.gap_end = gap_start, gap_end
        session.exec(
            delete(ScoreGap).where(
                col(ScoreGap.video_id) == video.id,
                col(ScoreGap.t) >= gap_start,
                col(ScoreGap.t) < gap_end,
            )
        )
        session.add(
            ScoreGap(
                video_id=video.id,
                t=(gap_start + gap_end) / 2,
                gap_start=gap_start,
                gap_end=gap_end,
                missed_point=a.answer == "yes",
                winner=a.winner,
            )
        )
    session.add(log)


def _gap_before(rallies: Sequence[Rally], k: int) -> tuple[float, float]:
    return (rallies[k - 1].end if k > 0 else 0.0), rallies[k].start


def override_winner(
    *,
    session: Session,
    video_id: uuid.UUID,
    user_id: uuid.UUID,
    rally_id: int,
    winner: Team | None,
) -> ScorePublic:
    """The user says who won this rally (a flipped point); None hands it back to the
    decoder. Everything is re-decoded with it, so the scores after it follow."""
    video = _score_video(session, video_id)
    result = _score_result(session, video)
    before = review_snapshot(session=session, video=video)
    rallies = _ordered_rallies(session, video_id)
    rally = next((r for r in rallies if r.id == rally_id), None)
    if rally is None:
        session.rollback()
        raise ScoreRefused(404, "Rally not found")
    ids = [r.id for r in rallies]
    lo = ids.index(video.match_start_rally_id)
    hi = ids.index(video.match_end_rally_id)
    if not lo <= ids.index(rally_id) <= hi:
        session.rollback()
        raise ScoreRefused(
            422, f"Rally {ids.index(rally_id) + 1} isn't part of the match "
            f"(rallies {lo + 1}-{hi + 1})",
        )  # fmt: skip
    _apply_winner(session, video, result, rally, winner, user_id)
    session.flush()
    redecode_score(session=session, video=video)
    moved = review.changes(before, review_snapshot(session=session, video=video))
    session.commit()
    out = get_score(session=session, video_id=video_id)
    out.review_changes = moved
    return out


def _apply_winner(
    session: Session,
    video: Video,
    result: ScoreResult,
    rally: Rally,
    winner: Team | None,
    user_id: uuid.UUID,
) -> None:
    session.add(
        ScoreAnswer(
            video_id=video.id, user_id=user_id, kind="winner", rally_id=rally.id,
            rally_start=rally.start, rally_end=rally.end, answer=winner or "none",
            decoder=_decoder_view(result, rally.id, f"winner:{rally.id}"),
        )
    )  # fmt: skip
    rally.score_winner = winner
    if winner is not None:
        rally.counts_for_score = True
    session.add(rally)


def scoreboard_steps(*, session: Session, video_id: uuid.UUID) -> scoreboard.Steps:
    """The video's scoreboard over source time, as it stands NOW (exports read it
    when they render, so a re-export shows corrected scores). Never shows for a
    video without a usable score (not tracked, not doubles, match not confirmed)."""
    video = session.get(Video, video_id)
    if (
        video is None
        or video.match_type != "doubles"
        or not video.track_score
        or video.score_status not in ("needs_check", "ready")
    ):
        return scoreboard.score_steps(None, None, None)
    result = session.get(ScoreResult, video_id)
    return scoreboard.score_steps(
        None if result is None else result.data, video.near_name, video.far_name
    )


# --- Evidence jobs ---------------------------------------------------------------


class EvidenceTask(NamedTuple):
    """A claimed evidence job: what the worker needs, read before the session closes."""

    id: uuid.UUID
    video_id: uuid.UUID
    claim_id: uuid.UUID
    attempts: int
    rallies: list[tuple[int, float, float]]  # all the video's: (id, start, end)
    targets: list[int]  # ids of the rallies to compute evidence for


def claim_next_evidence_job(
    *, session: Session, claimed_by: str
) -> EvidenceTask | None:
    job = _claim_next(session, EvidenceJob, claimed_by)
    if job is None:
        return None
    assert job.claim_id is not None
    rallies = _ordered_rallies(session, job.video_id)
    targets = score.needs_evidence(
        [_rally_in(r) for r in rallies], _evidence_rows(session, job.video_id)
    )
    session.commit()
    return EvidenceTask(
        id=job.id,
        video_id=job.video_id,
        claim_id=job.claim_id,
        attempts=job.attempts,
        rallies=[(r.id, r.start, r.end) for r in rallies if r.id is not None],
        targets=targets,
    )


def heartbeat_evidence_job(
    *, session: Session, job_id: uuid.UUID, claim_id: uuid.UUID, progress: float
) -> bool:
    return _heartbeat(session, EvidenceJob, job_id, claim_id, progress)


EVIDENCE_FIELDS = (
    "start", "end", "prev_end", "p_near_serves", "p_far_court_right", "setup_windows",
    "gap_setups", "gap_setup_times", "q_near_landing", "landing", "near_front",
)  # fmt: skip


def finish_evidence_job(
    *,
    session: Session,
    job_id: uuid.UUID,
    claim_id: uuid.UUID,
    version: str,
    evidence: dict[int, dict[str, Any]],
) -> bool:
    """Store the evidence (rallies deleted meanwhile are skipped), mark the job done
    and re-decode, in one transaction. False = the job is no longer ours."""
    video_id = session.exec(
        select(EvidenceJob.video_id).where(col(EvidenceJob.id) == job_id)
    ).first()
    if video_id is None:
        session.rollback()
        return False
    video = session.exec(
        select(Video).where(col(Video.id) == video_id).with_for_update()
    ).first()
    result = session.exec(
        update(EvidenceJob)
        .where(*_claimed_job(EvidenceJob, job_id, claim_id))
        .values(status="done", progress=1.0, claim_id=None, updated_at=func.now())
    )
    if result.rowcount != 1 or video is None:
        session.rollback()
        return False
    existing = set(
        session.exec(select(Rally.id).where(col(Rally.video_id) == video_id)).all()
    )
    for rally_id, values in evidence.items():
        if rally_id not in existing:
            continue
        row = {k: values.get(k) for k in EVIDENCE_FIELDS}
        row.update(version=version, created_at=get_datetime_utc())
        session.exec(
            pg_insert(RallyEvidence)
            .values(rally_id=rally_id, video_id=video_id, **row)
            .on_conflict_do_update(
                index_elements=[col(RallyEvidence.rally_id)], set_=row
            )
        )
        if video.match_type == "doubles":  # set-ups mean nothing yet in singles
            add_serve_setup_suggestions(
                session=session,
                video_id=video_id,
                times=values.get("gap_setup_times") or [],
                before=float(values["start"]),
            )
    redecode_score(session=session, video=video)
    session.commit()
    return True


def fail_evidence_job(
    *,
    session: Session,
    job_id: uuid.UUID,
    claim_id: uuid.UUID,
    reason: EvidenceFailureReason,
    error: str,
) -> bool:
    return _fail(session, EvidenceJob, job_id, claim_id, reason, error)


def release_evidence_job(
    *, session: Session, job_id: uuid.UUID, claim_id: uuid.UUID
) -> bool:
    return _release(session, EvidenceJob, job_id, claim_id)


def requeue_stale_evidence_jobs(
    *, session: Session, stale_after: timedelta, max_attempts: int = MAX_ATTEMPTS
) -> tuple[int, int]:
    return _requeue_stale(
        session, EvidenceJob, stale_after, max_attempts,
        EvidenceFailureReason.KEPT_STOPPING,
    )  # fmt: skip


# --- Review queue ---------------------------------------------------------------
# One list of everything the app wasn't sure about (app/review.py builds it). Answers
# go through the paths above (rally corrections, score answers, flipped points), in a
# _Correction: one transaction, video locked, the queue + score taken before and
# after, so the response says what moved.

SCORED_STATUSES = ("needs_check", "ready")
DETECTOR_SUGGESTION_REASON = "Shuttle in play, but we weren't sure"
SERVE_SETUP_REASON = "Players set up for a serve here"
SAME_CANDIDATE = 1.0  # s: a new detector candidate within this of an answered one
SAME_SETUP = 2.0  # s: a serve set-up within this of any suggestion is that one


def _is_scored(video: Video) -> bool:
    return (
        video.match_type == "doubles"
        and video.track_score
        and video.score_status in SCORED_STATUSES
    )


def _stored_score(
    session: Session, video: Video
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """The stored decode, read fresh (a column select: an ORM ScoreResult loaded
    earlier in this session would be stale after redecode_score's upsert)."""
    if not _is_scored(video):
        return None
    row = session.exec(
        select(ScoreResult.data, ScoreResult.questions).where(
            col(ScoreResult.video_id) == video.id
        )
    ).first()
    if row is None:
        return None
    data: dict[str, Any] = dict(row[0])
    questions: list[dict[str, Any]] = list(row[1])
    return data, questions


def _review_input(
    session: Session,
    video: Video,
    stored: tuple[dict[str, Any], list[dict[str, Any]]] | None,
) -> review.ReviewIn:
    rallies = _ordered_rallies(session, video.id)
    suggestions = session.exec(
        select(RallySuggestion)
        .where(
            col(RallySuggestion.video_id) == video.id,
            col(RallySuggestion.status) == "open",
        )
        .order_by(col(RallySuggestion.start), col(RallySuggestion.id))
    ).all()
    marks = session.exec(
        select(ReviewMark.item_id, ReviewMark.fingerprint).where(
            col(ReviewMark.video_id) == video.id
        )
    ).all()
    view = None
    if stored is not None and video.match_type == "doubles" and video.track_score:
        data, questions = stored
        view = review.ScoreView(
            rallies=data.get("rallies", []),
            games=data.get("games", []),
            questions=[ScoreQuestion.model_validate(q) for q in questions],
            near_name=video.near_name,
            far_name=video.far_name,
            facts_key=json.dumps([video.games_played, video.final_scores]),
        )
    return review.ReviewIn(
        rallies=[
            review.RallyRow(r.id, n, r.start, r.end, r.is_maybe, r.confidence)
            for n, r in enumerate(rallies, 1)
            if r.id is not None
        ],
        suggestions=[
            review.SuggestionRow(s.id, s.source, s.start, s.end, s.reason, s.confidence)
            for s in suggestions
            if s.id is not None
        ],
        duration=video.duration,
        score=view,
        doubles=video.match_type == "doubles",
        ignored=frozenset((m[0], m[1]) for m in marks),
    )


def review_snapshot(*, session: Session, video: Video) -> review.Snapshot:
    """The review queue and the score as they are now (in this transaction)."""
    inp = _review_input(session, video, _stored_score(session, video))
    items, more = review.build_all(inp)
    return review.Snapshot(
        items=items,
        more=more,
        score_rallies=None if inp.score is None else inp.score.rallies,
        games=None if inp.score is None else inp.score.games,
        numbers={r.id: r.number for r in inp.rallies},
    )


def replace_detector_suggestions(
    *, session: Session, video_id: uuid.UUID, found: Sequence[DetectedRally]
) -> None:
    """After (re-)analysis: open suggestions go (they were about the old run), the
    detector's hidden candidates come in, except ones the user already answered
    (both ends within SAME_CANDIDATE of an answered suggestion). Answered ones stay:
    they're training labels. No commit."""
    session.exec(
        delete(RallySuggestion).where(
            col(RallySuggestion.video_id) == video_id,
            col(RallySuggestion.status) == "open",
        )
    )
    answered = session.exec(
        select(RallySuggestion).where(col(RallySuggestion.video_id) == video_id)
    ).all()
    for c in found:
        if any(
            abs(a.start - c.start) <= SAME_CANDIDATE
            and abs(a.end - c.end) <= SAME_CANDIDATE
            for a in answered
        ):
            continue
        session.add(
            RallySuggestion(
                video_id=video_id, source="detector", start=c.start, end=c.end,
                reason=DETECTOR_SUGGESTION_REASON, confidence=c.confidence,
            )
        )  # fmt: skip


def add_serve_setup_suggestions(
    *, session: Session, video_id: uuid.UUID, times: Sequence[float], before: float
) -> None:
    """Players set up for a serve at these times in the gap before a rally starting
    at `before`: a suggestion each, unless one (any status: answered ones are
    remembered) is already within SAME_SETUP. Each suggests a rally from the set-up's
    end, SERVE_SETUP_LENGTH long or up to the next rally. No commit."""
    existing = list(
        session.exec(
            select(RallySuggestion.start).where(
                col(RallySuggestion.video_id) == video_id
            )
        ).all()
    )
    for t in sorted(float(x) for x in times):
        if any(abs(t - other) <= SAME_SETUP for other in existing):
            continue
        end = min(t + review.SERVE_SETUP_LENGTH, before)
        if end - t < MIN_RALLY_SECONDS:
            continue
        session.add(
            RallySuggestion(video_id=video_id, source="serve_setup", start=round(t, 2),
                            end=round(end, 2), reason=SERVE_SETUP_REASON)
        )  # fmt: skip
        existing.append(t)


def _check_reviewable(session: Session, video: Video) -> None:
    if video.status in ACTIVE_STATUSES:
        session.rollback()
        raise CorrectionRefused(
            409, f"The video is {video.status}; its rallies will change"
        )


def get_review(*, session: Session, video_id: uuid.UUID) -> ReviewQueue:
    video = session.exec(
        select(Video).where(col(Video.id) == video_id).with_for_update()
    ).first()
    if video is None:
        session.rollback()
        raise CorrectionRefused(404, "Video not found")
    _check_reviewable(session, video)
    if _is_scored(video):
        _score_result(session, video)  # decoded before the decoder had everything
    snap = review_snapshot(session=session, video=video)
    session.commit()
    return _public_queue(snap)


def get_review_more(*, session: Session, video_id: uuid.UUID) -> ReviewMore:
    """The possibly missed rallies left out of the queue, strongest evidence first."""
    video = session.get(Video, video_id)
    if video is None:
        raise CorrectionRefused(404, "Video not found")
    _check_reviewable(session, video)
    more = review_snapshot(session=session, video=video).more
    session.rollback()  # read only
    return ReviewMore(data=[i.public for i in more], count=len(more))


def _public_queue(
    snap: review.Snapshot, changes: ReviewChanges | None = None
) -> ReviewQueue:
    items = [i.public for i in snap.items]
    return ReviewQueue(
        data=items, count=len(items), more_count=len(snap.more), changes=changes
    )


def _queue(c: _Correction) -> ReviewQueue:
    return _public_queue(c.after, c.changes)


def answer_review_item(
    *,
    session: Session,
    video_id: uuid.UUID,
    user_id: uuid.UUID,
    item_id: str,
    answer: ReviewAnswerIn,
) -> ReviewQueue:
    """Apply one answer through the existing paths (each logs its training label),
    re-decode, and return the queue with what changed."""
    c = _Correction(session, video_id, user_id)
    item = next(
        (i for i in [*c.before.items, *c.before.more] if i.public.id == item_id), None
    )
    if item is None:
        raise c.refuse(
            404, "No such review item now (answered, or the rallies changed)",
            ErrorCode.REVIEW_ITEM_MISSING,
        )  # fmt: skip
    allowed = [o.value for o in item.public.options]
    if answer.answer not in allowed:
        raise c.refuse(422, f"Answers for this item: {', '.join(allowed)}")
    c.answered = item_id
    public, q = item.public, item.question
    scored = c.before.score_rallies is not None
    result = session.get(ScoreResult, video_id) if scored else None
    added: list[Rally] = []
    updated: list[Rally] = []
    deleted: list[int] = []

    def score_answer(kind: str, value: str, rally_id: int, **extra: Any) -> None:
        assert result is not None
        a = ScoreAnswerIn.model_validate(
            {"kind": kind, "rally_id": rally_id, "answer": value, **extra}
        )
        _apply_score_answer(session, c.video, result, c.rallies, a, user_id)

    match public.kind:
        case "maybe_rally":
            assert public.rally_id is not None
            rally = c.get(public.rally_id)
            if answer.answer == "not_a_rally":
                if q is not None:  # the score's label too (the rally goes anyway)
                    score_answer("real_rally", "not_a_point", public.rally_id)
                _delete(c, rally)
                deleted.append(public.rally_id)
            else:
                if rally.is_maybe:
                    _confirm(c, rally)
                    updated.append(rally)
                if q is not None:
                    score_answer("real_rally", answer.answer, public.rally_id)
        case "missed_rally":
            _answer_missed(c, public, q, answer, added, score_answer)
        case "winner":
            assert public.rally_id is not None and result is not None
            winner = _team(answer.answer)
            _apply_winner(session, c.video, result, c.get(public.rally_id), winner,
                          user_id)  # fmt: skip
        case "end_switch":
            assert q is not None
            score_answer("switched_ends", answer.answer, q.rally_id, change=q.change)
        case "last_point" | "final_scores":
            assert q is not None
            score_answer(q.kind, answer.answer, q.rally_id)
    session.flush()
    c.finish(added=added, updated=updated, deleted=deleted)
    return _queue(c)


def _answer_missed(
    c: _Correction,
    public: Any,
    q: ScoreQuestion | None,
    answer: ReviewAnswerIn,
    added: list[Rally],
    score_answer: Any,
) -> None:
    """add: a rally with the user's marked times (through the add-rally fix);
    point: a score-only point in the gap; no: not a rally (the suggestion's label,
    and for the score: no point in this gap)."""
    suggestion = (
        c.session.get(RallySuggestion, public.suggestion_id)
        if public.suggestion_id is not None
        else None
    )
    status = {"add": "added", "point": "point", "no": "dismissed"}[answer.answer]
    if answer.answer == "add":
        assert answer.start is not None and answer.end is not None
        rally = _add(c, answer.start, answer.end)
        added.append(rally)
        if q is not None:  # the score's label; the new rally covers the gap's point
            k = next(i for i, r in enumerate(c.rallies) if r.id == q.rally_id)
            gap = _gap_before(c.rallies, k)
            c.session.add(ScoreAnswer(
                video_id=c.video_id, user_id=c.user_id, kind="missed_point",
                rally_id=q.rally_id, gap_start=gap[0], gap_end=gap[1], answer="yes",
                decoder={"question": {"id": q.id, "probability": q.probability,
                                      "reason": q.reason},
                         "added_rally": [answer.start, answer.end]},
            ))  # fmt: skip
        if suggestion is not None:
            suggestion.rally_id = rally.id
            suggestion.marked_start, suggestion.marked_end = answer.start, answer.end
    elif q is not None:  # point / no: the gap's answer for the score
        extra = {"winner": answer.winner} if answer.winner else {}
        score_answer("missed_point", "yes" if answer.answer == "point" else "no",
                     q.rally_id, **extra)  # fmt: skip
    if suggestion is not None:
        suggestion.status = status
        suggestion.user_id = c.user_id
        suggestion.answered_at = get_datetime_utc()
        c.session.add(suggestion)


def ignore_review_items(
    *,
    session: Session,
    video_id: uuid.UUID,
    user_id: uuid.UUID,
    item_ids: Sequence[str],
) -> ReviewQueue:
    """Hide these items (e.g. a change notice's) while their evidence stays the same.
    Ids not in the queue now are skipped (answered or gone meanwhile)."""
    c = _Correction(session, video_id, user_id)
    wanted = set(item_ids)
    for item in [*c.before.items, *c.before.more]:
        if item.public.id in wanted:
            session.exec(
                pg_insert(ReviewMark)
                .values(video_id=video_id, item_id=item.public.id,
                        fingerprint=item.fingerprint, user_id=user_id,
                        created_at=get_datetime_utc())
                .on_conflict_do_nothing(
                    index_elements=[col(ReviewMark.video_id), col(ReviewMark.item_id),
                                    col(ReviewMark.fingerprint)]
                )
            )  # fmt: skip
    c.finish()
    return _public_queue(c.after)
