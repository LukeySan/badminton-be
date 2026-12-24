"""
The review queue: one list of everything the app wasn't sure about (maybe rallies,
possibly missed rallies, and for a scored doubles match: unsure winners, end
switches, the last point, final scores that don't fit), in match time order, each
with a clip to play, the part of it that matters, a question and the answers.

Answers go through the same paths as the rest of the app (rally fixes, score
answers, flipped points), so they're logged as training labels the same way. Every
answer returns the updated queue and `changes`: items that are new or changed, and
where the score moved. Rally fixes, PATCH /videos/{id}, score answers and flipped
points return the same `review_changes`; POST /review/ignore hides a change notice's
items until their evidence changes. Weakly supported possibly-missed rallies stay out
of the queue: GET /review/more lists them.
"""

import uuid
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter

from app import crud
from app.api.deps import CurrentUser, SessionDep
from app.api.routes.rallies import refused
from app.api.routes.score import run as run_score
from app.api.routes.videos import get_video_for_user
from app.models import (
    ErrorWithCode,
    ReviewAnswerIn,
    ReviewIgnore,
    ReviewMore,
    ReviewQueue,
)

router = APIRouter(prefix="/videos/{id}/review", tags=["review"])

REFUSALS: dict[int | str, dict[str, Any]] = {
    404: {
        "model": ErrorWithCode,
        "description": "code review_item_missing: the item isn't in the queue now "
        "(answered, or the rallies changed: reload it). Without a code: video or "
        "rally not found",
    },
    409: {
        "description": "The video is queued/processing, or (add) the marked rally "
        "overlaps another"
    },
    422: {"description": "Not one of the item's answers, or invalid times"},
}


def run[T](action: Callable[[], T]) -> T:
    try:
        return run_score(action)
    except crud.CorrectionRefused as e:
        raise refused(e)


@router.get("", response_model=ReviewQueue, responses=REFUSALS)
def read_review(session: SessionDep, current_user: CurrentUser, id: uuid.UUID) -> Any:
    """
    Everything to review, in match time order. Scoring items (winner, end_switch,
    last_point, final_scores, and the score's "real point?" / "missed point?" folded
    into maybe_rally / missed_rally) only for a scored doubles match.
    """
    get_video_for_user(session, current_user, id)
    return run(lambda: crud.get_review(session=session, video_id=id))


@router.get("/more", response_model=ReviewMore, responses=REFUSALS)
def read_review_more(
    session: SessionDep, current_user: CurrentUser, id: uuid.UUID
) -> Any:
    """
    "Show more possibilities" in the Possibly missed filter: missed_rally items whose
    evidence is too weak for the queue (candidates the rally finder hid, serve
    set-ups right before the next rally), strongest first. Not in the queue's count
    (its `more_count` says how many). Answer or ignore them like queue items.
    """
    get_video_for_user(session, current_user, id)
    return run(lambda: crud.get_review_more(session=session, video_id=id))


@router.post("/ignore", response_model=ReviewQueue, responses=REFUSALS)
def ignore_review_items(
    session: SessionDep, current_user: CurrentUser, id: uuid.UUID, body: ReviewIgnore
) -> Any:
    """
    "Ignore" on a change notice: hide these items. They stay hidden while their
    evidence is the same (new evidence brings them back). Ids no longer in the
    queue are skipped.
    """
    get_video_for_user(session, current_user, id)
    return run(
        lambda: crud.ignore_review_items(
            session=session, video_id=id, user_id=current_user.id,
            item_ids=body.item_ids,
        )
    )  # fmt: skip


@router.post("/{item_id}/answer", response_model=ReviewQueue, responses=REFUSALS)
def answer_review_item(
    session: SessionDep,
    current_user: CurrentUser,
    id: uuid.UUID,
    item_id: str,
    body: ReviewAnswerIn,
) -> Any:
    """
    Answer one item with one of its options' value:
    maybe_rally real (confirm; counts as a point) | not_a_rally (delete it) |
    not_a_point (keeps the clip, no score); missed_rally add + start/end (the rally
    the user marked, may go beyond the clip) | point (scored: a point with no clip,
    optional winner) | no (not a rally: remembered); winner / last_point near | far;
    end_switch yes | no; final_scores clear. Returns the queue and what changed.
    """
    get_video_for_user(session, current_user, id)
    return run(
        lambda: crud.answer_review_item(
            session=session, video_id=id, user_id=current_user.id, item_id=item_id,
            answer=body,
        )
    )  # fmt: skip
