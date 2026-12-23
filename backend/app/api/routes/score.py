"""
Automatic scoring (doubles): who won each point, decoded from the serves.

Flow: the video has match_type doubles and track_score on (upload form or PATCH
/videos/{id}); after processing, the worker reads each rally's serve (evidence job);
the user confirms the match's first and last rally (PATCH /videos/{id}
match_start_rally_id / match_end_rally_id); then GET /score/questions lists the few
things the serves can't settle, POST /score/answers answers them, and GET /score
gives every point's winner and the score after it. A wrong point is flipped with PUT
/score/rallies/{rally_id}; everything after it follows.

Rally fixes (corrections), new match bounds and confirmed maybes re-decode by
themselves. Answers and flips are logged as training labels (score_answer table).
"""

import uuid
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, HTTPException

from app import crud
from app.api.deps import CurrentUser, SessionDep
from app.api.errors import CodedHTTPException
from app.api.routes.videos import get_video_for_user
from app.models import (
    ErrorWithCode,
    ScoreAnswers,
    ScorePublic,
    ScoreQuestions,
    WinnerOverride,
)

router = APIRouter(prefix="/videos/{id}/score", tags=["score"])

REFUSALS: dict[int | str, dict[str, Any]] = {
    404: {"description": "Video (or rally) not found"},
    409: {
        "model": ErrorWithCode,
        "description": "code score_off: score tracking is off; score_needs_bounds: "
        "confirm the match's first and last rally first. Without a code: the video "
        "is queued/processing.",
    },
    422: {
        "model": ErrorWithCode,
        "description": "code not_doubles: scoring is for doubles only. Without a "
        "code: invalid input",
    },
}


def run[T](action: Callable[[], T]) -> T:
    try:
        return action()
    except crud.ScoreRefused as e:
        if e.code is not None:
            raise CodedHTTPException(e.status_code, e.code, e.detail)
        raise HTTPException(status_code=e.status_code, detail=e.detail)


@router.get("", response_model=ScorePublic, responses=REFUSALS)
def read_score(session: SessionDep, current_user: CurrentUser, id: uuid.UUID) -> Any:
    """
    Every rally of the match in time order: whether it was a point, who won it
    (teams are "near" / "far", named by their side when the match starts), how sure
    the decoder is, and the score after it; points the detector missed (no chapter)
    and the games. `unsure` rallies are the ones to check.
    """
    get_video_for_user(session, current_user, id)
    return run(lambda: crud.get_score(session=session, video_id=id))


@router.get("/questions", response_model=ScoreQuestions, responses=REFUSALS)
def read_score_questions(
    session: SessionDep, current_user: CurrentUser, id: uuid.UUID
) -> Any:
    """
    What the serves can't settle, in time order (the last point last): "real
    rally?", "missed point?" and "who won the last point?", each with the stretch of
    video to loop and a short reason. Answered questions disappear; new ones can
    appear after answers.
    """
    get_video_for_user(session, current_user, id)
    return run(lambda: crud.get_score_questions(session=session, video_id=id))


@router.post("/answers", response_model=ScoreQuestions, responses=REFUSALS)
def answer_score_questions(
    session: SessionDep, current_user: CurrentUser, id: uuid.UUID, body: ScoreAnswers
) -> Any:
    """
    Answer questions (one or several), then re-decode. real_rally: real /
    not_a_point (the chapter stays either way). missed_point: yes (a score-only
    point in the gap before rally_id, with its winner if known) / no. last_point: the
    team that won it. Returns the questions still open.
    """
    get_video_for_user(session, current_user, id)
    return run(
        lambda: crud.answer_score_questions(
            session=session, video_id=id, user_id=current_user.id, answers=body.answers
        )
    )


@router.put("/rallies/{rally_id}", response_model=ScorePublic, responses=REFUSALS)
def set_rally_winner(
    session: SessionDep,
    current_user: CurrentUser,
    id: uuid.UUID,
    rally_id: int,
    body: WinnerOverride,
) -> Any:
    """
    Say who won this rally (flip a point); null hands it back to the decoder. The
    whole match is re-decoded with it, so the scores after it follow.
    """
    get_video_for_user(session, current_user, id)
    return run(
        lambda: crud.override_winner(
            session=session,
            video_id=id,
            user_id=current_user.id,
            rally_id=rally_id,
            winner=body.winner,
        )
    )
