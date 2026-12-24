import itertools
import re
import unicodedata
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    EmailStr,
    computed_field,
    field_validator,
    model_validator,
)
from pydantic import Field as PydanticField
from sqlalchemy import BigInteger, Column, DateTime, Index, Text, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, Relationship, SQLModel

from app.core.config import settings


def get_datetime_utc() -> datetime:
    return datetime.now(UTC)


# Shared properties
class UserBase(SQLModel):
    email: EmailStr = Field(unique=True, index=True, max_length=255)
    is_active: bool = True
    is_superuser: bool = False
    full_name: str | None = Field(default=None, max_length=255)


# Properties to receive via API on creation
class UserCreate(UserBase):
    password: str = Field(min_length=8, max_length=128)


class UserRegister(SQLModel):
    email: EmailStr = Field(max_length=255)
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = Field(default=None, max_length=255)


# Properties to receive via API on update, all are optional
class UserUpdate(SQLModel):
    email: EmailStr | None = Field(default=None, max_length=255)
    is_active: bool | None = None
    is_superuser: bool | None = None
    full_name: str | None = Field(default=None, max_length=255)
    password: str | None = Field(default=None, min_length=8, max_length=128)


class UserUpdateMe(SQLModel):
    full_name: str | None = Field(default=None, max_length=255)
    email: EmailStr | None = Field(default=None, max_length=255)


class UpdatePassword(SQLModel):
    current_password: str = Field(min_length=8, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)


# Database model, database table inferred from class name
class User(UserBase, table=True):
    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    hashed_password: str
    created_at: datetime | None = Field(default_factory=get_datetime_utc)
    videos: list[Video] = Relationship(back_populates="owner", cascade_delete=True)


# Properties to return via API, id is always required
class UserPublic(UserBase):
    id: uuid.UUID
    created_at: datetime | None = None


class UsersPublic(SQLModel):
    data: list[UserPublic]
    count: int


# ---------------------------------------------------------------------------
# Videos and rallies
# ---------------------------------------------------------------------------

# uploaded -> queued -> processing -> done | failed  (done/failed can be queued again)
VideoStatus = Literal["uploaded", "queued", "processing", "done", "failed"]


class FailureReason(StrEnum):
    """Why a video failed, in words for the user (Video.failure_reason). The technical
    details go to Video.error, which stays internal (it can contain server paths).
    An enum so the frontend's generated types list every possible value."""

    VIDEO_UNREADABLE = "Couldn't read this video"
    COURT_NOT_VISIBLE = "Court not visible"
    KEPT_STOPPING = "Processing kept stopping on this video"
    UNKNOWN = "Something went wrong while processing this video"


# Court corners are fractions of the displayed width/height (resolution independent);
# pixels only exist inside the worker. 0-1 is inside the frame, but a corner may be
# a little outside it (phone on a tripod; the court-tapping screen shows a gray margin
# around the frame so it can be tapped there):
COURT_MARGIN_OK = 0.1  # up to 10% outside the frame: fine, no warning (e.g. match 5)
COURT_MARGIN_MAX = (
    0.3  # up to 30% outside: accepted, with the court_out_of_frame warning
)
# Further out is rejected: that's a mis-tap, not a real court.
CourtCoord = Annotated[
    float, PydanticField(ge=-COURT_MARGIN_MAX, le=1 + COURT_MARGIN_MAX)
]
Point = tuple[CourtCoord, CourtCoord]


def is_court_out_of_frame(corners: Sequence[Sequence[float]]) -> bool:
    """True if any corner is more than COURT_MARGIN_OK outside the video frame."""
    return any(
        v < -COURT_MARGIN_OK or v > 1 + COURT_MARGIN_OK
        for point in corners
        for v in point
    )


def detector_release(version: str) -> tuple[int, ...] | None:
    """'v1.1-2026-11' -> (1, 1), 'v1' -> (1,); None for names that aren't releases
    (e.g. the test fixture's 'test-fixture'), which are never called outdated."""
    match = re.fullmatch(r"v(\d+(?:\.\d+)*)(?:-.*)?", version)
    return tuple(int(part) for part in match.group(1).split(".")) if match else None


MatchType = Literal["singles", "doubles", "unknown"]
FirstServer = Literal["near", "far", "unknown"]
Team = Literal["near", "far"]  # a team, named by its side when the match starts
Side = Literal["near", "far"]  # where someone stands at that moment
# Where the players may change ends: after game 1, after game 2, at 11 in game 3
EndChange = Literal["after_game_1", "after_game_2", "game_3_at_11"]
# "Do you switch ends between games?" (and at 11 in game 3)
SwitchEnds = Literal["yes", "no", "unsure"]
MAX_GAMES = 3


def is_final_score(winner: int, loser: int) -> bool:
    """A score a game can end on: 21 with a 2-point lead, beyond 21 exactly 2 points
    ahead, or 30-29."""
    return (
        (winner == 21 and loser <= 19)
        or (22 <= winner <= 30 and loser == winner - 2)
        or (winner, loser) == (30, 29)
    )


class GameFinalScore(SQLModel):
    """How a game ended, by team (near / far: the sides at the match's start), or
    that it didn't finish (the video's last game only)."""

    finished: bool = True
    near: int | None = Field(default=None, ge=0, le=30)
    far: int | None = Field(default=None, ge=0, le=30)

    @model_validator(mode="after")
    def check_score(self) -> Self:
        if not self.finished:
            if self.near is not None or self.far is not None:
                raise ValueError("a game that didn't finish has no final score")
            return self
        if self.near is None or self.far is None:
            raise ValueError("give both teams' points (or finished: false)")
        if not is_final_score(max(self.near, self.far), min(self.near, self.far)):
            raise ValueError(
                f"{self.near}-{self.far} isn't a final score (21 with a 2-point lead, "
                "2 ahead from 22, or 30-29)"
            )
        return self


ScoreStatus = Literal["off", "needs_bounds", "needs_check", "ready"]
MIN_RALLY_SECONDS = 0.1  # shortest rally (or part of a split) a user can make
TEAM_NAME_MAX_LENGTH = 60


class CourtUpdate(SQLModel):
    corners: list[Point] = Field(
        min_length=4,
        max_length=4,
        description=(
            "Fractions of width/height, order: far-left, far-right, near-right, "
            "near-left. 0-1 is inside the frame; -0.3 to 1.3 is accepted (see "
            "court_out_of_frame on the video)."
        ),
        schema_extra={
            "examples": [
                [[0.478, 0.347], [0.777, 0.369], [0.930, 0.943], [0.054, 0.781]]
            ]
        },
    )

    @model_validator(mode="after")
    def check_order(self) -> Self:
        # Wrong tap order is the likely user mistake, and it gives bad rallies without
        # any error later, so catch it here. With the camera behind the baseline the far
        # baseline is higher in the image (smaller y) than the near one.
        fl, fr, nr, nl = self.corners
        if max(fl[1], fr[1]) >= min(nr[1], nl[1]):
            raise ValueError(
                "far corners must be above the near corners; tap far-left, "
                "far-right, near-right, near-left"
            )
        if fl[0] >= fr[0] or nl[0] >= nr[0]:
            raise ValueError("left corners must be left of the right corners")
        return self


# Database model
class Video(SQLModel, table=True):
    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    owner_id: uuid.UUID = Field(
        foreign_key="user.id", nullable=False, ondelete="CASCADE", index=True
    )
    filename: str = Field(max_length=255)  # the user's original name, display only
    storage_path: str = Field(max_length=255)  # relative to settings.STORAGE_DIR
    status: str = Field(default="uploaded", max_length=20, index=True)
    progress: float = 0.0  # 0-1 while processing
    # When failed: a FailureReason for the user, and the technical details (internal)
    failure_reason: str | None = Field(default=None, max_length=255)
    error: str | None = Field(default=None, sa_type=Text)
    duration: float | None = None
    fps: float | None = None
    width: int | None = None  # as displayed (rotation applied)
    height: int | None = None
    # [[x, y] x4]. none_as_null: Python None is stored as SQL NULL, not JSON 'null'
    court_corners: list[list[float]] | None = Field(
        default=None, sa_column=Column(JSONB(none_as_null=True))
    )
    # Which detector made the current rallies ("v1", "v1.1-2026-11", ...); set by
    # the worker with them. Null until the video has been processed.
    detector_version: str | None = Field(default=None, max_length=30)
    # The match on the video and automatic scoring (see "Automatic scoring" below).
    # near/far name the TEAMS by the side they stand on when the match starts.
    match_type: str = Field(
        default="unknown", max_length=10, sa_column_kwargs={"server_default": "unknown"}
    )  # MatchType
    near_name: str | None = Field(default=None, max_length=TEAM_NAME_MAX_LENGTH)
    far_name: str | None = Field(default=None, max_length=TEAM_NAME_MAX_LENGTH)
    first_server: str = Field(
        default="unknown", max_length=10, sa_column_kwargs={"server_default": "unknown"}
    )  # FirstServer
    track_score: bool = Field(
        default=False, sa_column_kwargs={"server_default": "false"}
    )
    # First and last rally of the match (warm-up before, practice after don't count).
    # No foreign keys: corrections move them (crud.move_match_bounds); a dangling id
    # reads as "not set".
    match_start_rally_id: int | None = None
    match_end_rally_id: int | None = None
    score_status: str = Field(
        default="off", max_length=20, sa_column_kwargs={"server_default": "off"}
    )  # ScoreStatus, kept up to date by crud.redecode_score
    # The user's answers to "did the players switch ends?": {EndChange: bool}
    switched_ends: dict[str, bool] | None = Field(
        default=None, sa_column=Column(JSONB(none_as_null=True))
    )
    # Match facts from the user (decoder constraints): "do you switch ends between
    # games?", how many games the video has, each game's final score (GameFinalScore
    # dicts, null = not remembered)
    players_switch_ends: str = Field(
        default="unsure", max_length=10, sa_column_kwargs={"server_default": "unsure"}
    )  # SwitchEnds
    games_played: int | None = None
    final_scores: list[dict[str, Any] | None] | None = Field(
        default=None, sa_column=Column(JSONB(none_as_null=True))
    )
    # Worker bookkeeping (not in the API). claim_id is new on every claim; a worker
    # only writes to the video while claim_id is still its own, so a worker that was
    # wrongly declared dead can't overwrite the results of the one that took over.
    claim_id: uuid.UUID | None = None
    claimed_by: str | None = Field(default=None, max_length=255)  # "hostname:pid"
    attempts: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    created_at: datetime = Field(
        default_factory=get_datetime_utc,
        sa_type=DateTime(timezone=True),
    )
    # While processing, the worker refreshes this every few seconds as a heartbeat,
    # using the database's clock (see crud.claim_next_video)
    updated_at: datetime = Field(
        default_factory=get_datetime_utc,
        sa_type=DateTime(timezone=True),
        sa_column_kwargs={"onupdate": get_datetime_utc},
    )
    owner: User | None = Relationship(back_populates="videos")
    rallies: list[Rally] = Relationship(
        back_populates="video",
        cascade_delete=True,
        sa_relationship_kwargs={"order_by": "Rally.start"},
    )


# ---------------------------------------------------------------------------
# Review queue: everything the app wasn't sure about, in one list (app/review.py)
# ---------------------------------------------------------------------------

ReviewKind = Literal[
    "maybe_rally", "missed_rally", "winner", "end_switch", "last_point", "final_scores"
]
ReviewAnswerValue = Literal[
    "real", "not_a_rally", "not_a_point", "add", "point", "no", "near", "far", "yes",
    "clear",
]  # fmt: skip
SuggestionSource = Literal["detector", "serve_setup"]
SuggestionStatus = Literal["open", "added", "dismissed"]


class TimeWindow(BaseModel):
    """A stretch of the video in seconds: {"from": 300.0, "to": 324.0}."""

    model_config = ConfigDict(populate_by_name=True)
    from_: float = PydanticField(alias="from")
    to: float


class ReviewOption(SQLModel):
    value: ReviewAnswerValue = Field(description="What to send as `answer`")
    label: str = Field(description='Button text, e.g. "Real point" or a team name')
    sub: str | None = Field(
        default=None, description='Second line, e.g. "Keep it" or "Near side now"'
    )
    needs_times: bool = Field(
        default=False,
        description="add: send the rally the user marked as start and end (seconds; "
        "they may go beyond the clip)",
    )


class ReviewItem(SQLModel):
    id: str = Field(
        description="Stable while the item is open, e.g. maybe_rally:12, "
        "missed_rally:s4 (a suggestion), missed_rally:gap13 (the gap before rally "
        "13), winner:31, end_switch:after_game_1, last_point:71, final_scores"
    )
    kind: ReviewKind
    at: float | None = Field(
        description="Match time it's about (the queue's order); null for final_scores, "
        "which comes first"
    )
    rally_id: int | None = Field(
        description="The rally it's about; end_switch: the first rally after the "
        "change; missed_rally: null"
    )
    rally_number: int | None
    previous_rally_id: int | None = Field(
        default=None, description="missed_rally: the rally before the gap"
    )
    next_rally_id: int | None = Field(
        default=None, description="missed_rally: the rally after the gap"
    )
    suggestion_id: int | None = Field(
        default=None, description="missed_rally from a stored suggestion"
    )
    start: float | None = Field(
        default=None,
        description="maybe_rally: the rally; missed_rally: the suggested rally (null "
        "when only the score says a point is missing: mark it from `region`)",
    )
    end: float | None = None
    clip: TimeWindow = Field(description="The stretch to play")
    region: TimeWindow = Field(
        description="The part of the clip it's about: the whole maybe rally, the "
        "serve moment of a missed rally, the end of a rally for its winner, the first "
        "serve after an end change"
    )
    question: str = Field(description='e.g. "Was this a real point?"')
    reason: str = Field(description="One line: why we ask")
    options: list[ReviewOption] = Field(description="The answers, first = most likely")
    probability: float | None = Field(
        default=None,
        description="maybe_rally: P(not a point / not a rally); missed_rally: P(a "
        "missed point) or the detector's P(rally); winner: P(the decoded winner); "
        "end_switch: P(they switched)",
    )
    team_sides: dict[Team, Side] | None = Field(
        default=None,
        description="Scoring items: where each team stands during the rally asked about",
    )
    change: EndChange | None = Field(default=None, description="end_switch only")


class ScoreShift(SQLModel):
    """The score after rallies moved: from this rally on, in this game."""

    game: int
    rally_id: int = Field(description="First rally whose score changed")
    rally_number: int
    points: int | None = Field(
        description="Points added (+) or taken away (-) in the game from here on; 0: "
        "the same number, but points went to the other team; null: the game starts "
        "at a different rally now"
    )


class ReviewChanges(SQLModel):
    """What an edit changed in the review queue and the score: for a notice like
    "Removing rally 23 changed the score" with "Review 2" / "Ignore"."""

    items: list[ReviewItem] = Field(
        description="Review items that are new or whose evidence changed (ignore them "
        "with POST /videos/{id}/review/ignore)"
    )
    score: list[ScoreShift] = Field(description="Per game: where the score moved")
    summary: list[str] = Field(
        description='Short lines, e.g. "Game 2 shifted by 1 point from rally 24 on"'
    )


class ReviewQueue(SQLModel):
    data: list[ReviewItem] = Field(description="In match time order")
    count: int
    more_count: int = Field(
        default=0,
        description="Possibly missed rallies with weaker evidence, NOT in data/count: "
        "GET /videos/{id}/review/more (the Possibly missed filter's \"Show more "
        'possibilities")',
    )
    changes: ReviewChanges | None = Field(
        default=None, description="Answers: what the answer changed (null for reads)"
    )


class ReviewMore(SQLModel):
    data: list[ReviewItem] = Field(
        description="missed_rally items not in the queue, strongest evidence first"
    )
    count: int


class ReviewAnswerIn(SQLModel):
    """One of the item's options' `value`. add (missed_rally): start and end of the
    rally the user marked; point (missed_rally, scored matches): a point was played
    there but it gets no chapter, with its winner if known."""

    answer: ReviewAnswerValue
    start: float | None = Field(default=None, ge=0)
    end: float | None = Field(default=None, ge=0)
    winner: Team | None = Field(default=None, description="point only")

    @model_validator(mode="after")
    def check_times(self) -> Self:
        if (self.start is None) != (self.end is None):
            raise ValueError("send both start and end")
        if (self.start is not None) != (self.answer == "add"):
            raise ValueError("start and end go with add, and only with it")
        if (
            self.start is not None
            and self.end is not None
            and self.end - self.start < MIN_RALLY_SECONDS
        ):
            raise ValueError(f"end must be at least {MIN_RALLY_SECONDS} s after start")
        if self.winner is not None and self.answer != "point":
            raise ValueError("winner only goes with point")
        return self


class ReviewIgnore(SQLModel):
    item_ids: list[str] = Field(
        min_length=1, max_length=100, description="Items of a change notice"
    )


class VideoPublic(SQLModel):
    id: uuid.UUID
    owner_id: uuid.UUID
    filename: str
    status: VideoStatus
    progress: float
    failure_reason: FailureReason | None = Field(
        description="Why it failed, for the user (only when status is 'failed')"
    )
    duration: float | None
    fps: float | None
    width: int | None
    height: int | None
    court_corners: list[Point] | None
    detector_version: str | None = Field(
        description="Detector that made the rallies, e.g. 'v1' or 'v1.1-2026-11' "
        "(null until processed). Re-analyzing uses the current detector."
    )
    match_type: MatchType = Field(description="Scoring is only available for doubles")
    near_name: str | None = Field(
        description="The team on the near side (closest to the camera) when the match "
        "starts; it keeps this name after changing ends"
    )
    far_name: str | None = Field(description="The team on the far side at the start")
    first_server: FirstServer = Field(
        description="Which team served first (named by its side at the start)"
    )
    track_score: bool = Field(description="Work out who won each point")
    match_start_rally_id: int | None = Field(
        description="First rally of the match (null: not confirmed yet)"
    )
    match_end_rally_id: int | None = Field(description="Last rally of the match")
    score_status: ScoreStatus = Field(
        description="off (not tracking) | needs_bounds (confirm the match's first and "
        "last rally) | needs_check (questions to answer: GET /score/questions) | ready"
    )
    players_switch_ends: SwitchEnds = Field(
        description='"Do you switch ends between games?" yes: every end change is a '
        "switch, no: none is, unsure: worked out from the serves"
    )
    games_played: int | None = Field(description="Games in the video (null: not sure)")
    final_scores: list[GameFinalScore | None] | None = Field(
        description="Per game (1, 2, 3): its final score by team, finished false for "
        "a last game that didn't finish, null if not remembered"
    )
    created_at: datetime
    updated_at: datetime
    # Filled in by crud (one aggregate query, also for whole lists)
    rally_count: int = Field(description="Number of detected rallies")
    play_seconds: float = Field(
        description="Total rally time in seconds (sum of rally durations): "
        "the match without the breaks"
    )
    review_changes: ReviewChanges | None = Field(
        default=None,
        description="PATCH only: what the change did to the review queue and score",
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def court_out_of_frame(self) -> bool:
        """Warning, not an error: part of the court is well outside the video, so
        results may be less accurate. The app should tell the user and let them
        decide. Computed here so the web and mobile apps can't disagree."""
        return self.court_corners is not None and is_court_out_of_frame(
            self.court_corners
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def detector_outdated(self) -> bool:
        """A newer detector than the one that made these rallies is in use, so the
        app can offer to re-analyze. False until processed, and after a rollback to
        an older detector (re-analyzing would make it worse)."""
        if self.detector_version is None:
            return False
        made_with = detector_release(self.detector_version)
        current = detector_release(settings.DETECTOR_VERSION)
        return made_with is not None and current is not None and made_with < current


class VideosPublic(SQLModel):
    data: list[VideoPublic]
    count: int


class Rally(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    video_id: uuid.UUID = Field(
        foreign_key="video.id", nullable=False, ondelete="CASCADE", index=True
    )
    start: float  # seconds
    end: float
    # 'rules' | 'model' (found by a detector) | 'user' (added by hand)
    source: str = Field(default="rules", max_length=10)
    # The detector's bounds, kept when the user corrects the rally; null for rallies
    # the user added. Corrections copy them, so detector output vs. the user's
    # version stays available as training labels.
    detected_start: float | None = None
    detected_end: float | None = None
    # The detector's probability (0-1) that this is a real rally; null for v1 (rules)
    # and for rallies the user added.
    confidence: float | None = None
    # Shown as a "maybe" the user confirms or deletes (detector was unsure). Cleared
    # when the user confirms, edits, splits or merges it.
    is_maybe: bool = Field(default=False, sa_column_kwargs={"server_default": "false"})
    # Scoring answers from the user (null: the decoder decides). counts_for_score:
    # a point (True) or not (False: warm-up, let...); the chapter stays either way.
    # score_winner: the team that won it ("near" | "far", named by their side at the
    # match's start): the "who won the last point?" answer or a flipped point.
    counts_for_score: bool | None = None
    score_winner: str | None = Field(default=None, max_length=4)
    created_at: datetime = Field(
        default_factory=get_datetime_utc,
        sa_type=DateTime(timezone=True),
    )
    video: Video | None = Relationship(back_populates="rallies")


class RallyPublic(SQLModel):
    id: int
    number: int = Field(
        description="1, 2, 3... in time order; changes when rallies are added, "
        "split, merged or deleted before this one"
    )
    start: float
    end: float
    confidence: float | None = Field(
        default=None,
        description="Detector's probability (0-1) that this is a real rally; null "
        "for the v1 detector and for rallies the user added",
    )
    is_maybe: bool = Field(
        default=False,
        description="The detector was unsure: show it as a 'maybe' the user confirms "
        "(POST /rallies/{id}/confirm) or deletes. Cleared by any edit.",
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def duration(self) -> float:
        return round(self.end - self.start, 2)


class RalliesPublic(SQLModel):
    data: list[RallyPublic]
    count: int


# Rally corrections ----------------------------------------------------------

CorrectionAction = Literal[
    "add", "edit", "delete", "split", "merge", "confirm", "unconfirm"
]


class Correction(SQLModel, table=True):
    """The log of the user's rally corrections, kept as future training data: the
    detector's bounds (original_*) next to the user's (edited_*). One row per rally
    involved; a split or a merge writes two rows with the same operation_id. No
    foreign keys to rally: the rows outlive the rallies they describe."""

    id: int | None = Field(default=None, primary_key=True)
    video_id: uuid.UUID = Field(
        foreign_key="video.id", nullable=False, ondelete="CASCADE", index=True
    )
    operation_id: uuid.UUID = Field(index=True)  # one per API call
    user_id: uuid.UUID | None = Field(
        default=None, foreign_key="user.id", ondelete="SET NULL"
    )
    action: str = Field(max_length=10)  # CorrectionAction
    rally_id: int | None = None  # the rally before the change (null for add)
    result_rally_id: int | None = None  # the rally after it (null for delete)
    # The detector's bounds for that rally (null: the user added it)
    original_start: float | None = None
    original_end: float | None = None
    # Bounds after the change (null for delete)
    edited_start: float | None = None
    edited_end: float | None = None
    created_at: datetime = Field(
        default_factory=get_datetime_utc,
        sa_type=DateTime(timezone=True),
    )


class RallyTimes(SQLModel):
    """Add a rally, or set an existing one's start/end (seconds)."""

    start: float = Field(ge=0)
    end: float = Field(ge=0)

    @model_validator(mode="after")
    def check_length(self) -> Self:
        if self.end - self.start < MIN_RALLY_SECONDS:
            raise ValueError(f"end must be at least {MIN_RALLY_SECONDS} s after start")
        return self


class RallySplit(SQLModel):
    at: float = Field(gt=0, description="Seconds; becomes the end of the first part "
                      "and the start of the second")  # fmt: skip


class RallyMerge(SQLModel):
    rally_ids: list[int] = Field(
        min_length=2, max_length=2, description="Two rallies next to each other"
    )


class RallyChange(SQLModel):
    """What a correction changed, so the app can update its list and tell the user
    (e.g. "Rally 5 split into 5 and 6"). Reels aren't changed: their segments are
    just times (a deleted rally's segments keep playing, labelled rally_id null)."""

    added: list[RallyPublic]
    updated: list[RallyPublic] = Field(description="Rallies whose start/end changed")
    deleted: list[int] = Field(description="Ids of rallies that no longer exist")
    rallies: list[RallyPublic] = Field(
        description="All the video's rallies after the change, numbered in time order"
    )
    review_changes: ReviewChanges | None = Field(
        default=None, description="What the fix did to the review queue and the score"
    )


# ---------------------------------------------------------------------------
# Automatic scoring (doubles)
# ---------------------------------------------------------------------------
# The worker reads each rally's serve from the players' positions (RTMO poses in the
# 3 s before it starts) plus the landing, and stores it as RallyEvidence; the decoder
# (app/scoring/) turns that into who won each point with badminton's rules, on the
# CPU, every time something changes. Research: EXPERIMENTS.md experiments 9 and 10.


class VideoUpdate(SQLModel):
    """PATCH /videos/{id}: only the fields sent change. Score tracking needs doubles."""

    match_type: MatchType | None = None
    near_name: str | None = Field(default=None, max_length=TEAM_NAME_MAX_LENGTH)
    far_name: str | None = Field(default=None, max_length=TEAM_NAME_MAX_LENGTH)
    first_server: FirstServer | None = None
    track_score: bool | None = None
    match_start_rally_id: int | None = Field(
        default=None, description="First rally of the match; null clears it"
    )
    match_end_rally_id: int | None = Field(
        default=None, description="Last rally of the match; null clears it"
    )
    players_switch_ends: SwitchEnds | None = None
    games_played: int | None = Field(
        default=None, ge=1, le=MAX_GAMES, description="null: not sure"
    )
    final_scores: list[GameFinalScore | None] | None = Field(
        default=None,
        max_length=MAX_GAMES,
        description="Game 1, 2, 3 in order; null items: not remembered; only the last "
        "may be finished: false",
    )

    @field_validator("final_scores")
    @classmethod
    def check_unfinished_last(
        cls, scores: list[GameFinalScore | None] | None
    ) -> list[GameFinalScore | None] | None:
        if scores:
            for item in scores[:-1]:
                if item is not None and not item.finished:
                    raise ValueError("only the last game can be one that didn't finish")
        return scores


class RallyEvidence(SQLModel, table=True):
    """What the worker measured for one rally (worker/score_evidence.py), so decoding
    never needs the GPU again. Computed for the rally's times then (start, end, and the
    end of the rally before it); when those change, the parts that depend on them are
    out of date and a small evidence job recomputes them."""

    __tablename__ = "rally_evidence"
    rally_id: int = Field(primary_key=True, foreign_key="rally.id", ondelete="CASCADE")
    video_id: uuid.UUID = Field(
        foreign_key="video.id", nullable=False, ondelete="CASCADE", index=True
    )
    version: str = Field(max_length=30)  # score_evidence.VERSION
    start: float  # the rally's start, end, and the previous rally's end, when computed
    end: float
    prev_end: float | None = None
    p_near_serves: float | None = None  # null: the near players weren't seen
    p_far_court_right: float | None = None  # far server's court, camera's view
    setup_windows: int | None = None  # 0-3 windows before the start: players set
    gap_setups: int | None = None  # serve set-ups seen in the gap before it
    # When each of those set-ups ended (seconds: about when the serve would be);
    # null for evidence from before serve-pose-2. Become "missed rally" suggestions.
    gap_setup_times: list[float] | None = Field(
        default=None, sa_column=Column(JSONB(none_as_null=True))
    )
    q_near_landing: float | None = None  # P(near side won) from the landing (raw)
    landing: str | None = Field(default=None, max_length=10)  # clear|unclear|none
    near_front: dict[str, Any] | None = Field(
        default=None, sa_column=Column(JSONB(none_as_null=True))
    )  # the near front player before the serve: {xs, ssl, move} in meters
    created_at: datetime = Field(
        default_factory=get_datetime_utc, sa_type=DateTime(timezone=True)
    )


class RallySuggestion(SQLModel, table=True):
    """A rally the app thinks it may have missed: a v1.1 candidate the classifier hid
    (source detector, p < 0.2), or players set up for a serve in a gap without a
    rally (source serve_setup, from the evidence job). Shown in the review queue
    while open. The answer stays as a training label: added (with the user's marked
    times; the Correction log has the add too) or dismissed ("not a rally")."""

    __tablename__ = "rally_suggestion"
    id: int | None = Field(default=None, primary_key=True)
    video_id: uuid.UUID = Field(
        foreign_key="video.id", nullable=False, ondelete="CASCADE", index=True
    )
    source: str = Field(max_length=20)  # SuggestionSource
    start: float  # the suggested rally (serve_setup: from the serve moment)
    end: float
    reason: str = Field(max_length=200)
    confidence: float | None = None  # detector: the classifier's P(rally)
    status: str = Field(default="open", max_length=10)  # SuggestionStatus
    rally_id: int | None = None  # added: the rally made from it (no FK)
    marked_start: float | None = None  # added: the times the user marked
    marked_end: float | None = None
    user_id: uuid.UUID | None = Field(
        default=None, foreign_key="user.id", ondelete="SET NULL"
    )
    created_at: datetime = Field(
        default_factory=get_datetime_utc, sa_type=DateTime(timezone=True)
    )
    answered_at: datetime | None = Field(default=None, sa_type=DateTime(timezone=True))


class ReviewMark(SQLModel, table=True):
    """A review item the user ignored (from a change notice). It stays hidden while
    its evidence is the same (fingerprint: app/review.py); different evidence brings
    it back. Cleared when the video is re-analyzed (new rallies, new ids)."""

    __tablename__ = "review_mark"
    __table_args__ = (
        Index("uq_review_mark_item", "video_id", "item_id", "fingerprint", unique=True),
    )
    id: int | None = Field(default=None, primary_key=True)
    video_id: uuid.UUID = Field(
        foreign_key="video.id", nullable=False, ondelete="CASCADE", index=True
    )
    item_id: str = Field(max_length=64)
    fingerprint: str = Field(max_length=255)
    user_id: uuid.UUID | None = Field(
        default=None, foreign_key="user.id", ondelete="SET NULL"
    )
    created_at: datetime = Field(
        default_factory=get_datetime_utc, sa_type=DateTime(timezone=True)
    )


class ScoreGap(SQLModel, table=True):
    """The user's answer to "did we miss a point here?" for one gap between rallies:
    missed_point true = a score-only point there (no chapter), with its winner if
    known; false = no point in this gap. Anchored by time (t = the gap's middle when
    answered): it applies to whichever gap contains t, and to none if a rally now
    covers t (e.g. the user added the missed rally as a chapter). Deleting a rally
    writes a "no" at its middle too (source deleted)."""

    __tablename__ = "score_gap"
    id: int | None = Field(default=None, primary_key=True)
    video_id: uuid.UUID = Field(
        foreign_key="video.id", nullable=False, ondelete="CASCADE", index=True
    )
    t: float
    gap_start: float
    gap_end: float
    missed_point: bool
    winner: str | None = Field(default=None, max_length=4)  # Team
    # answer: the user's answer; deleted: the user deleted a rally here (a "no" the
    # decoder re-checks against the serves). Re-analysis removes the deleted ones.
    source: str = Field(
        default="answer", max_length=10, sa_column_kwargs={"server_default": "answer"}
    )
    created_at: datetime = Field(
        default_factory=get_datetime_utc, sa_type=DateTime(timezone=True)
    )


ScoreAnswerKind = Literal[
    "real_rally",
    "missed_point",
    "last_point",
    "switched_ends",
    "final_scores",
    "winner",
]


class ScoreAnswer(SQLModel, table=True):
    """Log of every scoring answer and flipped point, kept as training labels (like
    Correction): what the user said next to what the decoder thought. No foreign key
    to rally: the rows outlive the rallies."""

    __tablename__ = "score_answer"
    id: int | None = Field(default=None, primary_key=True)
    video_id: uuid.UUID = Field(
        foreign_key="video.id", nullable=False, ondelete="CASCADE", index=True
    )
    user_id: uuid.UUID | None = Field(
        default=None, foreign_key="user.id", ondelete="SET NULL"
    )
    kind: str = Field(max_length=20)  # ScoreAnswerKind
    rally_id: int | None = None
    rally_start: float | None = None
    rally_end: float | None = None
    gap_start: float | None = None  # missed_point: the gap asked about
    gap_end: float | None = None
    answer: str = Field(
        max_length=20
    )  # real | not_a_point | yes | no | near | far | none
    winner: str | None = Field(default=None, max_length=4)  # missed point's, if given
    decoder: dict[str, Any] | None = Field(
        default=None, sa_column=Column(JSONB(none_as_null=True))
    )  # the decoder's view before the answer (probabilities, decoded winner, reason)
    created_at: datetime = Field(
        default_factory=get_datetime_utc, sa_type=DateTime(timezone=True)
    )


class ScoreResult(SQLModel, table=True):
    """The latest decoding of a video's score: ScorePublic's rallies / missed points /
    games, and the open questions. Rewritten by crud.redecode_score."""

    __tablename__ = "score_result"
    video_id: uuid.UUID = Field(
        primary_key=True, foreign_key="video.id", ondelete="CASCADE"
    )
    data: dict[str, Any] = Field(sa_column=Column(JSONB, nullable=False))
    questions: list[dict[str, Any]] = Field(sa_column=Column(JSONB, nullable=False))
    updated_at: datetime = Field(
        default_factory=get_datetime_utc, sa_type=DateTime(timezone=True)
    )


class EvidenceJob(SQLModel, table=True):
    """A worker job: compute RallyEvidence for the video's rallies that lack it (or
    whose times changed). Same job columns as Video and Export (crud's generic job
    functions). At most one queued job per video; one may be processing meanwhile."""

    __tablename__ = "evidence_job"
    __table_args__ = (
        Index(
            "uq_evidence_job_video_id_queued",
            "video_id",
            unique=True,
            postgresql_where=text("status = 'queued'"),
        ),
    )
    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    video_id: uuid.UUID = Field(
        foreign_key="video.id", nullable=False, ondelete="CASCADE", index=True
    )
    status: str = Field(default="queued", max_length=20, index=True)
    progress: float = 0.0
    failure_reason: str | None = Field(default=None, max_length=255)
    error: str | None = Field(default=None, sa_type=Text)
    claim_id: uuid.UUID | None = None
    claimed_by: str | None = Field(default=None, max_length=255)
    attempts: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    created_at: datetime = Field(
        default_factory=get_datetime_utc, sa_type=DateTime(timezone=True)
    )
    updated_at: datetime = Field(
        default_factory=get_datetime_utc, sa_type=DateTime(timezone=True)
    )


class EvidenceFailureReason(StrEnum):
    POSE_MODEL_MISSING = "The pose model isn't installed on the worker"
    VIDEO_UNREADABLE = "Couldn't read this video"
    KEPT_STOPPING = "Processing kept stopping on this video"
    UNKNOWN = "Something went wrong while reading the serves"


# --- Score API models ---------------------------------------------------------


class ScoreState(SQLModel):
    """The score right after a rally (or missed point)."""

    game: int = Field(description="Game it was played in (1-3)")
    near: int = Field(description="Points of the near team (near_name) in that game")
    far: int = Field(description="Points of the far team (far_name)")
    games_near: int = Field(description="Games won by the near team, after it")
    games_far: int
    server: Team | None = Field(description="Serves next; null once the match is over")
    game_end: bool = Field(description="This point won the game")
    match_end: bool = Field(description="This point won the match")


class ScoreRally(SQLModel):
    rally_id: int
    number: int = Field(description="The rally's number in the video (1, 2, ...)")
    start: float
    end: float
    counts: bool = Field(description="A point (false: let, warm-up, not a rally)")
    winner: Team | None = Field(description="Team that won it; null if not a point")
    winner_side: Side | None = Field(
        description="Where the winner stood during this rally (teams change ends)"
    )
    confidence: float = Field(description="Decoder's probability of this outcome")
    unsure: bool = Field(
        description="Below SCORE_UNSURE_BELOW: show it as one to check (flip it if wrong)"
    )
    decided_by: Literal["decoder", "user"] = Field(
        description="user: the user said who won it or whether it counts"
    )
    score: ScoreState = Field(description="Score after this rally")


class ScoreMissedPoint(SQLModel):
    """A point with no chapter: the detector missed the rally, but the serves (or the
    user) say it was played, in the gap before rally before_rally_id."""

    before_rally_id: int
    after_rally_id: int | None = Field(description="Rally before the gap")
    winner: Team | None = Field(description="Null: unknown (it still counts)")
    winner_side: Side | None
    confirmed: bool = Field(description="The user said there was a point here")
    score: ScoreState = Field(description="Score after this point")


class ScoreEndChange(SQLModel):
    """Did the players change ends here? The rules say yes; casual players often
    don't, so the decoder chooses from the serves after it."""

    change: EndChange = Field(
        description="after_game_1 | after_game_2 | game_3_at_11 (in game 3 at 11)"
    )
    at_rally_id: int = Field(description="The first rally played after it")
    switched: bool
    confidence: float = Field(description="Decoder's probability of this choice")
    decided_by: Literal["decoder", "user", "setting"] = Field(
        description="user: the quick check's answer for this change; setting: the "
        "match's players_switch_ends"
    )


class ScoreGame(SQLModel):
    game: int
    near: int
    far: int
    finished: bool
    winner: Team | None


class ScorePublic(SQLModel):
    status: ScoreStatus
    near_name: str | None
    far_name: str | None
    first_server: Team | None = Field(description="Decoded first server")
    rallies: list[ScoreRally] = Field(description="The match's rallies, in time order")
    missed_points: list[ScoreMissedPoint]
    games: list[ScoreGame]
    end_changes: list[ScoreEndChange] = Field(
        description="Where the players changed ends (or didn't), in time order"
    )
    facts: Literal["none", "used", "ignored"] = Field(
        description="The match facts (games_played, final_scores): used as "
        "constraints, or ignored because no score fits them (a final_scores question "
        "asks the user to check them)"
    )
    questions: int = Field(description="Questions still open (GET /score/questions)")
    evidence: Literal["ready", "pending", "failed"] = Field(
        description="pending: serves are still being read for some rallies (the score "
        "updates by itself when done); failed: reading them failed"
    )
    evidence_missing: int = Field(
        description="In-match rallies whose serve hasn't been read (yet)"
    )
    review_changes: ReviewChanges | None = Field(
        default=None,
        description="Flipping a point (PUT): what it did to the review queue and score",
    )


ScoreQuestionKind = Literal[
    "real_rally", "missed_point", "last_point", "switched_ends", "final_scores"
]


class ScoreQuestion(SQLModel):
    id: str = Field(description="Stable while the question is open, e.g. real_rally:12")
    kind: ScoreQuestionKind
    rally_id: int = Field(
        description="The rally asked about; for missed_point the rally after the gap"
    )
    rally_number: int
    previous_rally_id: int | None = Field(
        default=None, description="missed_point: the rally before the gap"
    )
    loop_start: float = Field(description="Seconds: play this stretch in a loop")
    loop_end: float
    reason: str = Field(description='Why we ask, e.g. "Only 1.2 seconds long"')
    probability: float | None = Field(
        default=None,
        description="real_rally: P(not a point); missed_point: P(a missed point); "
        "switched_ends: P(they switched)",
    )
    team_sides: dict[Team, Side] = Field(
        description="Where each team stands during the rally asked about"
    )
    change: EndChange | None = Field(
        default=None,
        description='switched_ends: which one ("Did the players switch ends after '
        'game 1?"); rally_id is the first rally played after it',
    )


class ScoreQuestions(SQLModel):
    data: list[ScoreQuestion]
    count: int
    review_changes: ReviewChanges | None = Field(
        default=None,
        description="Answers (POST): what they did to the review queue and score",
    )


ScoreAnswerValue = Literal["real", "not_a_point", "yes", "no", "near", "far", "clear"]


class ScoreAnswerIn(SQLModel):
    """real_rally: real | not_a_point. missed_point (rally_id = the rally after the
    gap): yes | no, plus the point's winner if known. last_point: near | far (team).
    switched_ends: yes | no, with `change` (rally_id: the question's). final_scores:
    clear (removes games_played and final_scores; to correct them, PATCH the video)."""

    kind: ScoreQuestionKind
    rally_id: int
    answer: ScoreAnswerValue
    winner: Team | None = Field(default=None, description="missed_point yes only")
    change: EndChange | None = Field(default=None, description="switched_ends only")

    @model_validator(mode="after")
    def check_answer(self) -> Self:
        allowed: dict[str, tuple[str, ...]] = {
            "real_rally": ("real", "not_a_point"),
            "missed_point": ("yes", "no"),
            "last_point": ("near", "far"),
            "switched_ends": ("yes", "no"),
            "final_scores": ("clear",),
        }
        if self.answer not in allowed[self.kind]:
            raise ValueError(
                f"{self.kind} answers are {' or '.join(allowed[self.kind])}"
            )
        if (self.change is None) != (self.kind != "switched_ends"):
            raise ValueError("change goes with switched_ends answers, and only them")
        if self.winner is not None and (self.kind, self.answer) != (
            "missed_point",
            "yes",
        ):
            raise ValueError("winner only goes with a missed_point 'yes'")
        return self


class ScoreAnswers(SQLModel):
    answers: list[ScoreAnswerIn] = Field(min_length=1, max_length=100)


class WinnerOverride(SQLModel):
    winner: Team | None = Field(
        description="The team that won this rally (it then counts as a point); null "
        "gives the decision back to the decoder"
    )


# ---------------------------------------------------------------------------
# Errors the app handles specially carry a machine-readable code
# ---------------------------------------------------------------------------


class ErrorCode(StrEnum):
    SCORE_OFF = "score_off"  # score tracking isn't on for this video
    SCORE_NEEDS_BOUNDS = "score_needs_bounds"  # confirm the match's first/last rally
    NOT_DOUBLES = "not_doubles"  # scoring works for doubles only (for now)
    TRAJECTORY_MISSING = "trajectory_missing"  # analyzed before trails existed
    REEL_CHANGED = "reel_changed"  # stale save: the reel was saved elsewhere
    REEL_MISSING = "reel_missing"  # the video has no reel yet
    THUMBNAILS_MISSING = "thumbnails_missing"  # analyzed before thumbnails existed
    REVIEW_ITEM_MISSING = "review_item_missing"  # answered or changed meanwhile


class ErrorWithCode(SQLModel):
    """{"detail": "...", "code": "..."}: detail is for people, code for the app."""

    detail: str
    code: ErrorCode


# ---------------------------------------------------------------------------
# Shuttle trajectory (a file per video in storage, see app/trajectory.py)
# ---------------------------------------------------------------------------


class TrajectoryPoint(SQLModel):
    frame: int = Field(description="Frame index; the frame is at frame / fps seconds")
    t: float = Field(description="Seconds in the original video (frame / fps)")
    visible: bool = Field(description="Shuttle seen in this frame")
    x: float | None = Field(description="Fraction of the frame width; null if not seen")
    y: float | None = Field(
        description="Fraction of the frame height; null if not seen"
    )


class TrajectoryPublic(SQLModel):
    fps: float
    start: float
    end: float
    points: list[TrajectoryPoint] = Field(
        description="Every frame between start and end, in order"
    )


# ---------------------------------------------------------------------------
# Reels: non-destructive highlight edits. The original video is never changed; a
# reel is an edit list (JSON) that the app plays back. Segment times are seconds in
# the original video; overlay times are seconds of the reel itself.
# ---------------------------------------------------------------------------

REEL_TITLE_MAX_LENGTH = 100
# Segments per reel. Also the export's limit: ffmpeg opens the original once per
# segment (frame-accurate seeks), so this bounds the worker's memory.
MAX_REEL_SEGMENTS = 200
MIN_SEGMENT_SECONDS = 0.3
SEGMENT_PRECISION = 1  # decimals: start/end are stored to 0.1 s
SEGMENT_ID_MAX_LENGTH = 64
# The app's player may report a slightly different duration than ffprobe did
TRIM_TOLERANCE = 0.1  # seconds
# Overlays (text on top of the reel)
MAX_OVERLAYS = 20
MIN_OVERLAY_SECONDS = 0.3
OVERLAY_TEXT_MAX_LENGTH = 80
OVERLAY_ID_MAX_LENGTH = 64
OVERLAY_SIZE_MIN, OVERLAY_SIZE_MAX, OVERLAY_SIZE_DEFAULT = 0.03, 0.15, 0.06
SLOW_MO_FACTOR = 2.0  # slow-mo = half speed = twice as long in the reel


class EditModel(BaseModel):
    # Unknown fields are an error, not silently dropped: a typo in the app would
    # otherwise lose the user's edit without anyone noticing
    model_config = ConfigDict(extra="forbid")


def _to_tenths(value: float) -> float:
    return round(value, SEGMENT_PRECISION)


class Segment(EditModel):
    """One clip of the reel: a stretch of the original video."""

    id: str = PydanticField(
        min_length=1,
        max_length=SEGMENT_ID_MAX_LENGTH,
        description="Chosen by the app, unique within the reel; kept as is",
    )
    start: float = PydanticField(
        ge=0, description="Seconds in the original video, stored to 0.1 s"
    )
    end: float = PydanticField(ge=0, description="Seconds, after start (>= 0.3 s)")
    slow_mo: bool = PydanticField(default=False, description="Plays at half speed")
    rally_id: int | None = PydanticField(
        default=None,
        description="Label only: the rally this footage shows; null for footage from "
        "outside the rallies, and for a rally that was deleted since. Never "
        "changes what plays.",
    )

    @field_validator("start", "end")
    @classmethod
    def to_precision(cls, value: float) -> float:
        return _to_tenths(value)

    @model_validator(mode="after")
    def check_length(self) -> Self:
        if self.end - self.start < MIN_SEGMENT_SECONDS - 1e-9:
            raise ValueError(
                f"a segment must be at least {MIN_SEGMENT_SECONDS} s long (end after "
                "start)"
            )
        return self

    @property
    def reel_length(self) -> float:
        """How long it plays in the reel (slow-mo twice its source length)."""
        factor = SLOW_MO_FACTOR if self.slow_mo else 1.0
        return (self.end - self.start) * factor


class OverlayBase(EditModel):
    """What every overlay type has: when (reel time) and where (fractions of the
    output frame, so one position works for 16:9 and 9:16 and any quality)."""

    id: str = PydanticField(
        min_length=1,
        max_length=OVERLAY_ID_MAX_LENGTH,
        description="Chosen by the app, unique within the reel; kept as is",
    )
    start: float = PydanticField(
        ge=0,
        description="Seconds of REEL time (the reel's own timeline: segments one "
        "after another, slow-mo counted double), stored to 0.1 s",
    )
    end: float = PydanticField(
        ge=0,
        description="Reel seconds, at least 0.3 s after start. Clamped to the reel's "
        "length when saved",
    )
    x: float = PydanticField(
        ge=0, le=1, description="Centre, as a fraction of the output frame's width"
    )
    y: float = PydanticField(
        ge=0, le=1, description="Centre, as a fraction of the output frame's height"
    )
    size: float = PydanticField(
        default=OVERLAY_SIZE_DEFAULT,
        ge=OVERLAY_SIZE_MIN,
        le=OVERLAY_SIZE_MAX,
        description="Text height (font size, CSS font-size) as a fraction of the "
        "output frame's height",
    )

    @field_validator("start", "end")
    @classmethod
    def to_precision(cls, value: float) -> float:
        return _to_tenths(value)

    @model_validator(mode="after")
    def check_length(self) -> Self:
        if self.end - self.start < MIN_OVERLAY_SECONDS - 1e-9:
            raise ValueError(
                f"an overlay must be at least {MIN_OVERLAY_SECONDS} s long (end after "
                "start)"
            )
        return self


class TextOverlay(OverlayBase):
    """Text in a rounded box (the app's caption style), centred on (x, y)."""

    type: Literal["text"]
    text: str = PydanticField(min_length=1, max_length=OVERLAY_TEXT_MAX_LENGTH)


class ScoreOverlay(OverlayBase):
    """The match's scoreboard (names, games, points, serving dot), drawn in the style
    of the app's scoreboard. No stored content: the export computes it when it
    renders, from the video's score at the SOURCE time of the footage underneath:
    during a rally the score going into that point, after the rally's end the score
    after it (like a TV broadcast); outside a rally or after the match, the last score
    before; nothing before the match's first rally. One scoreboard per reel: it can
    be cut into several parts (several "score" overlays), which mustn't overlap in
    time. `size` is the scoreboard's font size (the app's 12 px board)."""

    type: Literal["score"]


# Overlay types, told apart by `type` (a tagged union, so error locations look like
# ["overlays", 0, "text", "size"]).
Overlay = Annotated[
    TextOverlay | ScoreOverlay,
    PydanticField(discriminator="type"),
]


ReelFormat = Literal["16:9", "9:16"]


def _unique_ids(items: Sequence[Segment | OverlayBase], what: str) -> None:
    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            raise ValueError(f"{what} ids must be unique: {item.id!r} repeats")
        seen.add(item.id)


class ReelEdit(EditModel):
    """The edit list, stored as JSON. `version` changes when the format does; an
    Alembic migration converts stored reels, so the code only knows the current one.
    v6 (this): overlays on the reel's own timeline. v5 had captions in source time
    (migration 4c1e7a9b2d60 turned them into text overlays). v4 and before described
    a reel as rally clips cut into pieces; migration 8f3a5c2d9e14 turned each into
    the segments it played."""

    version: Literal[6] = 6
    format: ReelFormat = "16:9"
    segments: list[Segment] = PydanticField(
        default=[],
        max_length=MAX_REEL_SEGMENTS,
        description="In playback order. May overlap in source time (a replay).",
    )
    overlays: list[Overlay] = PydanticField(
        default=[],
        max_length=MAX_OVERLAYS,
        description="Drawn in list order (later ones on top), each while the reel "
        'time is inside [start, end). Types: "text", and "score" (the scoreboard, '
        "computed at export from the scored match at the source time underneath; "
        "one per reel, possibly cut into parts that don't overlap in time).",
    )

    @field_validator("segments")
    @classmethod
    def check_unique_segment_ids(cls, segments: list[Segment]) -> list[Segment]:
        _unique_ids(segments, "segment")
        return segments

    @field_validator("overlays")
    @classmethod
    def check_unique_overlay_ids(cls, overlays: list[Overlay]) -> list[Overlay]:
        _unique_ids(overlays, "overlay")
        parts = sorted(
            (o for o in overlays if isinstance(o, ScoreOverlay)), key=lambda o: o.start
        )
        for before, after in itertools.pairwise(parts):
            if after.start < before.end:
                raise ValueError(
                    f"score overlays {before.id!r} and {after.id!r} overlap: a reel "
                    "has one scoreboard, its parts can't overlap in time"
                )
        return overlays

    @model_validator(mode="after")
    def clamp_overlays(self) -> Self:
        """Overlays are kept inside the reel: one running past its end is cut at
        the end, one starting too late to show 0.3 s moves to the last 0.3 s. A reel
        without segments has no length yet: its overlays are left as they are."""
        length = self.length
        if length <= 0:
            return self
        latest_start = _to_tenths(max(0.0, length - MIN_OVERLAY_SECONDS))
        for overlay in self.overlays:
            if overlay.end > length:
                overlay.end = length
                overlay.start = min(overlay.start, latest_start)
        return self

    @property
    def length(self) -> float:
        """The reel's length in seconds (to 0.1 s, like its segments)."""
        return _to_tenths(sum(s.reel_length for s in self.segments))

    def problems(
        self, *, duration: float | None
    ) -> list[tuple[tuple[str | int, ...], str]]:
        """Checks that need the video: (location in the edit, message) for each
        segment past its end (TRIM_TOLERANCE of slack)."""
        if duration is None:
            return []
        limit = duration + TRIM_TOLERANCE
        past_end = f"must be within the video (0-{duration:.2f} s)"
        return [
            (("segments", i, "end"), past_end)
            for i, segment in enumerate(self.segments)
            if segment.end > limit
        ]

    def with_known_rallies(self, rally_ids: set[int]) -> ReelEdit:
        """rally_id is a label: one that isn't (any more) a rally of the video reads
        as null, so a deleted rally's footage keeps playing, unlabelled."""
        segments = [
            s if s.rally_id is None or s.rally_id in rally_ids
            else s.model_copy(update={"rally_id": None})
            for s in self.segments
        ]  # fmt: skip
        return self.model_copy(update={"segments": segments})


ReelTitle = Annotated[
    str, PydanticField(min_length=1, max_length=REEL_TITLE_MAX_LENGTH)
]


class Reel(SQLModel, table=True):
    """One reel per video for the beta: at most one non-deleted reel per video_id
    (a partial unique index; soft-deleted ones don't count)."""

    __table_args__ = (
        Index(
            "uq_reel_video_id_live",
            "video_id",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
        ),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    video_id: uuid.UUID = Field(
        foreign_key="video.id", nullable=False, ondelete="CASCADE", index=True
    )
    # The video's owner (also when a superuser made the reel): a reel belongs to
    # whoever owns the footage. Stored, not joined, so "my reels" is one query.
    owner_id: uuid.UUID = Field(
        foreign_key="user.id", nullable=False, ondelete="CASCADE", index=True
    )
    title: str = Field(max_length=REEL_TITLE_MAX_LENGTH)
    edit: dict[str, Any] = Field(sa_column=Column(JSONB, nullable=False))  # ReelEdit
    created_at: datetime = Field(
        default_factory=get_datetime_utc, sa_type=DateTime(timezone=True)
    )
    # Set on every save; also the version token for stale-save checks (crud.update_reel)
    updated_at: datetime = Field(
        default_factory=get_datetime_utc, sa_type=DateTime(timezone=True)
    )
    # Soft delete: hidden from the API, kept in the database
    deleted_at: datetime | None = Field(default=None, sa_type=DateTime(timezone=True))


class ReelCreate(SQLModel):
    title: ReelTitle
    edit: ReelEdit = Field(default_factory=ReelEdit)


class ReelSave(SQLModel):
    """PUT /videos/{id}/reel: create the video's reel, or replace its title and edit
    list."""

    title: ReelTitle
    edit: ReelEdit
    updated_at: AwareDatetime | None = Field(
        default=None,
        description="null: create the reel (the video has none yet). Otherwise the "
        "reel's updated_at as you loaded it. If the reel changed since (saved, "
        "created or deleted elsewhere), nothing is saved: 409, code reel_changed",
    )


class ReelUpdate(SQLModel):
    """Full replace of the title and edit list."""

    title: ReelTitle
    edit: ReelEdit
    updated_at: AwareDatetime = Field(
        description="The reel's updated_at as you loaded it. If it was saved "
        "elsewhere since then, the save is refused (409, code reel_changed)"
    )


class ReelPublic(SQLModel):
    id: uuid.UUID
    video_id: uuid.UUID
    owner_id: uuid.UUID
    title: str
    edit: ReelEdit
    created_at: datetime
    updated_at: datetime


class ReelsPublic(SQLModel):
    data: list[ReelPublic]
    count: int


# ---------------------------------------------------------------------------
# Exports: a reel rendered into an MP4 by the worker (worker/reel_export.py).
# What to render is resolved when the export is requested and stored with it (the
# snapshot, app/export_snapshot.py), so later reel edits or rally fixes don't change
# an export that is queued or running.
# ---------------------------------------------------------------------------

ExportStatus = Literal["queued", "processing", "done", "failed"]
ExportQuality = Literal["720p", "1080p"]
# Output size per format and quality (width, height)
EXPORT_SIZES: dict[tuple[str, str], tuple[int, int]] = {
    ("16:9", "720p"): (1280, 720),
    ("16:9", "1080p"): (1920, 1080),
    ("9:16", "720p"): (720, 1280),
    ("9:16", "1080p"): (1080, 1920),
}


class ExportFailureReason(StrEnum):
    """Why an export failed, in words for the user (details stay in Export.error)."""

    SOURCE_UNREADABLE = "Couldn't read the original video"
    KEPT_STOPPING = "The export kept stopping"
    UNKNOWN = "Something went wrong while exporting this reel"


class ExportSegment(BaseModel):
    """One stretch of the original video, in output order. (Snapshots made before
    edit list v5 also have a `kind`; it's ignored.)"""

    start: float = PydanticField(description="Seconds in the original video")
    end: float
    slow_mo: bool = PydanticField(default=False, description="Played at half speed")
    rally_id: int | None = PydanticField(default=None, description="Label only")


class ExportTextOverlay(BaseModel):
    type: Literal["text"] = "text"
    text: str
    start: float = PydanticField(description="Seconds in the exported video")
    end: float
    x: float = PydanticField(description="Centre, fraction of the output width")
    y: float = PydanticField(description="Centre, fraction of the output height")
    size: float = PydanticField(description="Font size, fraction of the height")


class ExportScoreOverlay(BaseModel):
    """A part of the scoreboard: no numbers here. The worker fills them in when it
    renders (from the video's score then), so a re-export shows corrected scores."""

    type: Literal["score"] = "score"
    start: float = PydanticField(description="Seconds in the exported video")
    end: float
    x: float
    y: float
    size: float


ExportOverlay = Annotated[
    ExportTextOverlay | ExportScoreOverlay, PydanticField(discriminator="type")
]


class ExportSnapshot(BaseModel):
    """Everything the worker needs to render, with absolute times (stored as JSON).
    v2: overlays (v1 had bottom captions; migration 4c1e7a9b2d60 converted them).
    Score overlays were added to v2 without a new version: a worker that doesn't know
    them skips them."""

    version: Literal[2] = 2
    format: ReelFormat
    segments: list[ExportSegment]
    overlays: list[ExportOverlay] = PydanticField(
        description="Drawn in list order, later ones on top"
    )
    duration: float = PydanticField(description="Expected output length, seconds")


class Export(SQLModel, table=True):
    """At most one queued/processing export per reel: a partial unique index, so two
    clicks on "Export" can't both queue one."""

    __table_args__ = (
        Index(
            "uq_export_reel_id_active",
            "reel_id",
            unique=True,
            postgresql_where=text(
                "status IN ('queued', 'processing') AND deleted_at IS NULL"
            ),
        ),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    video_id: uuid.UUID = Field(
        foreign_key="video.id", nullable=False, ondelete="CASCADE", index=True
    )
    reel_id: uuid.UUID = Field(
        foreign_key="reel.id", nullable=False, ondelete="CASCADE", index=True
    )
    # The video's owner, like reels (also when a superuser requested it)
    owner_id: uuid.UUID = Field(
        foreign_key="user.id", nullable=False, ondelete="CASCADE", index=True
    )
    title: str = Field(max_length=REEL_TITLE_MAX_LENGTH)  # the reel's, when requested
    status: str = Field(default="queued", max_length=20, index=True)  # ExportStatus
    progress: float = 0.0
    format: str = Field(max_length=10)  # ReelFormat
    quality: str = Field(max_length=10)  # ExportQuality
    snapshot: dict[str, Any] = Field(sa_column=Column(JSONB, nullable=False))
    # The finished file: relative to settings.STORAGE_DIR; null until done, and again
    # once the purge (or DELETE) has removed the file
    output_path: str | None = Field(default=None, max_length=255)
    size_bytes: int | None = Field(default=None, sa_type=BigInteger)
    duration: float | None = None  # measured on the finished file
    failure_reason: str | None = Field(default=None, max_length=255)
    error: str | None = Field(default=None, sa_type=Text)
    # Worker bookkeeping, as for videos (see crud's worker job functions)
    claim_id: uuid.UUID | None = None
    claimed_by: str | None = Field(default=None, max_length=255)
    attempts: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    created_at: datetime = Field(
        default_factory=get_datetime_utc, sa_type=DateTime(timezone=True)
    )
    # Queue time, then the worker's heartbeat (database clock)
    updated_at: datetime = Field(
        default_factory=get_datetime_utc, sa_type=DateTime(timezone=True)
    )
    deleted_at: datetime | None = Field(default=None, sa_type=DateTime(timezone=True))


def export_filename(title: str) -> str:
    """'Saturday doubles' -> 'saturday-doubles-highlight.mp4'. Letters of any script
    are kept (with their combining marks, e.g. Thai vowels); everything else becomes
    a dash. A title that already ends in "highlight(s)" gets no second one."""
    slug = "".join(
        ch if unicodedata.category(ch)[0] in "LMN" else "-" for ch in title.lower()
    )
    slug = re.sub(r"-{2,}", "-", slug).strip("-")[:80].strip("-")
    if not slug:
        return "highlight.mp4"
    if re.search(r"(^|-)highlights?$", slug):
        return f"{slug}.mp4"
    return f"{slug}-highlight.mp4"


class ExportCreate(SQLModel):
    quality: ExportQuality = Field(
        default="720p", description="1080p only if the video is at least 1080p"
    )
    format: ReelFormat | None = Field(
        default=None, description="null: the reel's format"
    )


class ExportPublic(SQLModel):
    id: uuid.UUID
    video_id: uuid.UUID
    reel_id: uuid.UUID
    title: str
    status: ExportStatus
    progress: float
    failure_reason: ExportFailureReason | None = Field(
        description="Why it failed, for the user (only when status is 'failed')"
    )
    format: ReelFormat
    quality: ExportQuality
    width: int
    height: int
    duration: float = Field(
        description="Length in seconds: expected until done, then measured"
    )
    size_bytes: int | None = Field(description="File size once done")
    filename: str = Field(description="Name the download is saved as")
    created_at: datetime
    updated_at: datetime
    expires_at: datetime = Field(
        description="When the file is deleted (created_at + 7 days)"
    )


class ExportsPublic(SQLModel):
    data: list[ExportPublic]
    count: int


class ExportDownload(SQLModel):
    url: str = Field(description="Signed link (relative to the API host); the "
                     "response is an attachment named `filename`")  # fmt: skip
    filename: str
    expires_at: datetime


class Health(SQLModel):
    status: Literal["ok", "error"]
    database: Literal["ok", "unreachable"]
    queued: int | None = Field(default=None, description="Videos waiting for a worker")
    processing: int | None = Field(default=None, description="Videos being processed")
    oldest_queued_seconds: float | None = Field(
        default=None,
        description="How long the oldest queued video has waited (since it was "
        "queued or re-queued); null when nothing is queued",
    )


class ThumbnailUrls(SQLModel):
    """Signed links (12 h) to a video's thumbnail strip. The index says where each
    second's tile is: tile i (time i * interval) is in sheet i // (columns * rows),
    at column i % columns and row (i // columns) % rows."""

    index_url: str
    sheet_urls: list[str] = Field(description="In the order of the index's `sheets`")
    expires_at: datetime


class FileUrl(SQLModel):
    url: str  # relative to the API host, includes a signed token
    expires_at: datetime


# Generic message
class Message(SQLModel):
    message: str


# JSON payload containing access token
class Token(SQLModel):
    access_token: str
    token_type: str = "bearer"


# Contents of JWT token
class TokenPayload(SQLModel):
    sub: str | None = None


class NewPassword(SQLModel):
    token: str
    new_password: str = Field(min_length=8, max_length=128)
