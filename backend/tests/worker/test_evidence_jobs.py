"""Evidence jobs in the worker loop (worker/run_worker.py): claimed before exports and
videos, the evidence saved and the score re-decoded, failures that fail the job only.
A fake computer stands in for poses + evidence (worker/evidence_job.py needs
onnxruntime/OpenCV; its own tests are in worker/tests/)."""

import sys
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine
from sqlmodel import Session, col, delete, select, update

from app import crud
from app.core.config import settings
from app.models import EvidenceJob, Rally, RallyEvidence, ScoreResult, Video
from tests.api.routes.test_score import make_video
from tests.crud.test_video_jobs import (  # noqa: F401  (empty_videos is a fixture)
    empty_videos,
    fetch,
)
from tests.crud.test_video_jobs import make_video as make_queued_video

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "worker"))
import run_worker  # noqa: E402
from job_errors import PoseModelMissing  # noqa: E402

FAST_BEAT = 0.05


class FakeComputer:
    """Records its inputs; returns evidence that says "near serves" everywhere."""

    def __init__(self, fail: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail = fail
        self.before_return: Any = None

    def __call__(
        self,
        video_path: Path,
        corners: list[list[float]],
        rallies: list[tuple[int, float, float]],
        targets: list[int],
        track: dict[str, Any] | None,
        on_progress: Any,
        log: Any,
    ) -> run_worker.EvidenceResult:
        self.calls.append({"path": video_path, "corners": corners, "rallies": rallies,
                           "targets": targets, "track": track})  # fmt: skip
        on_progress(0.5)
        if self.fail is not None:
            raise self.fail
        if self.before_return is not None:
            self.before_return()
        times = {rally_id: (start, end) for rally_id, start, end in rallies}
        order = [rally_id for rally_id, _, _ in rallies]
        evidence = {}
        for rally_id in targets:
            k = order.index(rally_id)
            start, end = times[rally_id]
            evidence[rally_id] = {
                "start": start, "end": end,
                "prev_end": rallies[k - 1][2] if k > 0 else None,
                "p_near_serves": 0.98, "p_far_court_right": 0.1, "setup_windows": 3,
                "gap_setups": 0, "q_near_landing": 0.5, "landing": "clear",
                "near_front": {"xs": 0.1, "ssl": 0.5, "move": 0.01},
            }  # fmt: skip
        return {"version": "fake-1", "evidence": evidence}


def run(engine: Engine, computer: FakeComputer) -> bool:
    def no_videos(*_: Any) -> run_worker.Detection:
        raise AssertionError("no video job expected")

    return run_worker.process_one(
        no_videos, "test-worker", engine=engine, heartbeat_seconds=FAST_BEAT,
        evidence_computer=computer,
    )  # fmt: skip


def jobs(engine: Engine, video_id: uuid.UUID) -> list[EvidenceJob]:
    with Session(engine) as session:
        return list(
            session.exec(
                select(EvidenceJob)
                .where(col(EvidenceJob.video_id) == video_id)
                .order_by(col(EvidenceJob.created_at))
            ).all()
        )


def scored_video(db: Session) -> tuple[uuid.UUID, list[int]]:
    """Doubles, tracking on, match bounds set, no evidence yet: one queued job."""
    video_id, ids = make_video(db, evidence=False, owner_email=settings.FIRST_SUPERUSER)
    db.exec(
        update(Video)
        .where(col(Video.id) == video_id)
        .values(match_start_rally_id=ids[0], match_end_rally_id=ids[-1])
    )
    db.commit()
    video = db.get(Video, video_id)
    assert video
    crud.redecode_score(session=db, video=video)
    db.commit()
    return video_id, ids


def test_evidence_is_computed_saved_and_the_score_redecoded(
    db: Session, engine: Engine
) -> None:
    video_id, ids = scored_video(db)
    assert [j.status for j in jobs(engine, video_id)] == ["queued"]
    computer = FakeComputer()
    assert run(engine, computer) is True

    (call,) = computer.calls
    assert call["targets"] == ids
    assert [r[0] for r in call["rallies"]] == ids
    assert call["corners"] == [[0.4, 0.3], [0.7, 0.3], [0.9, 0.9], [0.1, 0.9]]
    assert call["path"].name == "original.mp4"  # the original, not the 288p copy
    assert call["track"] is None  # this video has no trajectory file
    (job,) = jobs(engine, video_id)
    assert (job.status, job.progress, job.claim_id) == ("done", 1.0, None)
    with Session(engine) as session:
        rows = session.exec(
            select(RallyEvidence).where(col(RallyEvidence.video_id) == video_id)
        ).all()
        assert sorted(r.rally_id for r in rows) == ids
        assert {r.version for r in rows} == {"fake-1"}
        result = session.get(ScoreResult, video_id)
        assert result is not None and result.data["evidence_missing"] == 0
    # Nothing left to do
    assert run(engine, computer) is False


def test_evidence_jobs_come_before_exports_and_videos(
    db: Session, engine: Engine
) -> None:
    waiting = make_queued_video(db, age=timedelta(hours=1))
    video_id, _ = scored_video(db)
    assert run(engine, FakeComputer()) is True
    assert jobs(engine, video_id)[0].status == "done"
    assert fetch(engine, waiting).status == "queued"


def test_only_rallies_lacking_evidence_are_computed(
    db: Session, engine: Engine
) -> None:
    video_id, ids = scored_video(db)
    run(engine, FakeComputer())
    # Move rally 3: it and rally 4 (its gap changed) need new evidence
    rally = db.get(Rally, ids[2])
    assert rally
    rally.end += 1.0
    db.add(rally)
    db.commit()
    video = db.get(Video, video_id)
    assert video
    crud.redecode_score(session=db, video=video)
    db.commit()
    computer = FakeComputer()
    assert run(engine, computer) is True
    assert computer.calls[0]["targets"] == [ids[2], ids[3]]


def test_a_job_with_nothing_to_compute_just_finishes(
    db: Session, engine: Engine
) -> None:
    video_id, _ = make_video(
        db, owner_email=settings.FIRST_SUPERUSER
    )  # all have evidence
    db.add(EvidenceJob(video_id=video_id))
    db.commit()
    computer = FakeComputer()
    assert run(engine, computer) is True
    assert computer.calls == []
    assert jobs(engine, video_id)[0].status == "done"


def test_rallies_deleted_meanwhile_are_skipped(db: Session, engine: Engine) -> None:
    video_id, ids = scored_video(db)
    computer = FakeComputer()

    def delete_rally() -> None:
        with Session(engine) as session:
            session.exec(delete(Rally).where(col(Rally.id) == ids[0]))
            session.commit()

    computer.before_return = delete_rally
    assert run(engine, computer) is True
    with Session(engine) as session:
        saved = session.exec(
            select(RallyEvidence.rally_id).where(
                col(RallyEvidence.video_id) == video_id
            )
        ).all()
    assert sorted(saved) == ids[1:]
    assert jobs(engine, video_id)[0].status == "done"


@pytest.mark.parametrize(
    "error, reason",
    [
        (PoseModelMissing("no file"), "The pose model isn't installed on the worker"),
        (run_worker.VideoUnreadable("bad"), "Couldn't read this video"),
        (RuntimeError("bug"), "Something went wrong while reading the serves"),
    ],
)
def test_a_failure_fails_the_job_not_the_worker(
    db: Session, engine: Engine, error: Exception, reason: str
) -> None:
    video_id, _ = scored_video(db)
    assert run(engine, FakeComputer(fail=error)) is True
    (job,) = jobs(engine, video_id)
    assert (job.status, job.failure_reason) == ("failed", reason)
    assert job.error is not None and type(error).__name__ in job.error
    with Session(engine) as session:
        crud_score = crud.get_score(session=session, video_id=video_id)
    assert (crud_score.evidence, crud_score.evidence_missing) == ("failed", 8)


def test_a_lost_job_discards_its_evidence(db: Session, engine: Engine) -> None:
    video_id, _ = scored_video(db)
    computer = FakeComputer()

    def taken_over() -> None:
        with Session(engine) as session:
            session.exec(
                update(EvidenceJob)
                .where(col(EvidenceJob.video_id) == video_id)
                .values(claim_id=uuid.uuid4())
            )
            session.commit()

    computer.before_return = taken_over
    assert run(engine, computer) is True
    with Session(engine) as session:
        saved = session.exec(
            select(RallyEvidence).where(col(RallyEvidence.video_id) == video_id)
        ).all()
    assert saved == []


def test_ctrl_c_puts_the_job_back(db: Session, engine: Engine) -> None:
    video_id, _ = scored_video(db)
    with pytest.raises(KeyboardInterrupt):
        run(engine, FakeComputer(fail=KeyboardInterrupt()))  # type: ignore[arg-type]
    (job,) = jobs(engine, video_id)
    assert (job.status, job.attempts, job.claim_id) == ("queued", 0, None)


def test_a_stale_job_is_requeued(db: Session, engine: Engine) -> None:
    video_id, _ = scored_video(db)
    db.exec(
        update(EvidenceJob)
        .where(col(EvidenceJob.video_id) == video_id)
        .values(status="processing", claim_id=uuid.uuid4(), attempts=1)
    )
    db.commit()
    with Session(engine) as session:
        requeued, failed = crud.requeue_stale_evidence_jobs(
            session=session, stale_after=timedelta(seconds=-1)
        )
    assert (requeued, failed) == (1, 0)
    assert jobs(engine, video_id)[0].status == "queued"
