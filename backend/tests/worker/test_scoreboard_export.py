"""Score overlays in a real export, end to end: a scored video, a reel with reordered
clips and a scoreboard in two parts, rendered by the worker loop with ffmpeg; grabbed
frames compared with the scoreboard drawn for the expected numbers."""

import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from sqlalchemy import Engine
from sqlmodel import Session, col, update

from app import crud
from app.core.config import settings
from app.export_snapshot import build_snapshot
from app.models import Export, ReelEdit, Team, Video, VideoUpdate
from tests.api.routes.test_score import make_video
from tests.crud.test_video_jobs import empty_videos  # noqa: F401  (a fixture)

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "worker"))
import run_worker  # noqa: E402
import scoreboard_image  # noqa: E402

W, H = 1280, 720
GRAY = 128
PLACE = {"x": 0.3, "y": 0.2, "size": 0.06}
NAMES = ("Britney & Mai", "Ken & Joe")  # make_video's teams
# make_video's match: rally k (from 0) is 10+20k .. 18+20k s; winners near, near,
# far, near, far, far, near, near -> after each 1-0, 2-0, 2-1, 3-1, 3-2, 3-3, 4-3, 5-3


@pytest.fixture(scope="module")
def gray_source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Plain gray, 170 s (the match's 8 rallies end at 158 s), small and fast."""
    out = tmp_path_factory.mktemp("gray") / "gray.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", f"color=c=0x{GRAY:02x}{GRAY:02x}{GRAY:02x}:size=320x180:rate=10:duration=170",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(out)],
        check=True,
    )  # fmt: skip
    return out


def scored_video(db: Session, source: Path) -> tuple[uuid.UUID, list[int]]:
    video_id, ids = make_video(db, owner_email=settings.FIRST_SUPERUSER)
    relative = f"{video_id}/original.mp4"
    (settings.STORAGE_DIR / str(video_id)).mkdir(parents=True, exist_ok=True)
    shutil.copy(source, settings.STORAGE_DIR / relative)
    db.exec(
        update(Video)
        .where(col(Video.id) == video_id)
        .values(storage_path=relative, duration=170.0, width=320, height=180)
    )
    db.commit()
    crud.update_video_match(
        session=db,
        video_id=video_id,
        update=VideoUpdate(match_start_rally_id=ids[0], match_end_rally_id=ids[-1]),
    )
    return video_id, ids


def export_reel(db: Session, engine: Engine, video_id: uuid.UUID) -> Path:
    """Rally 4 (69-80 s), rally 2 (29-34 s), warm-up before the match (0-5 s); the
    scoreboard over the first two clips, a second part over the warm-up."""
    edit = ReelEdit.model_validate(
        {
            "segments": [
                {"id": "r4", "start": 69, "end": 80},  # reel 0-11
                {"id": "r2", "start": 29, "end": 34},  # reel 11-16
                {"id": "warm", "start": 0, "end": 5},  # reel 16-21
            ],
            "overlays": [
                {"id": "s1", "type": "score", "start": 0, "end": 16, **PLACE},
                {"id": "s2", "type": "score", "start": 16, "end": 21, **PLACE},
            ],
        }
    )
    video = db.get(Video, video_id)
    assert video
    reel = crud.get_video_reel(session=db, video_id=video_id)
    if reel is None:
        reel = crud.create_reel(session=db, video=video, title="Score", edit=edit)
    assert reel
    export, result = crud.create_export(
        session=db, video=video, reel=reel,
        snapshot=build_snapshot(edit, duration=170.0), quality="720p", max_active=3,
    )  # fmt: skip
    assert result == "created" and export

    def no_videos(*_: Any) -> run_worker.Detection:
        raise AssertionError("no video job expected")

    assert run_worker.process_one(no_videos, "test-worker", engine=engine,
                                  heartbeat_seconds=0.05)  # fmt: skip
    db.expire_all()
    done = db.get(Export, export.id)
    assert done and done.status == "done" and done.output_path, done
    return settings.STORAGE_DIR / done.output_path


def frame(path: Path, t: float) -> Image.Image:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t}", "-i", str(path), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    return Image.frombytes("L", (W, H), raw)


def expected(near: int, far: int, server: Team | None) -> Image.Image:
    """The frame as it should look: the board for this score on the gray picture."""
    board = {"near_name": NAMES[0], "far_name": NAMES[1], "games_near": 0,
             "games_far": 0, "near": near, "far": far, "server": server}  # fmt: skip
    drawn = scoreboard_image.render_scoreboard(board, W, H, **PLACE)
    picture = Image.new("RGBA", (W, H), (GRAY, GRAY, GRAY, 255))
    # ffmpeg's overlay on yuv420p puts images at even coordinates (chroma is
    # subsampled): 35 -> 34
    picture.alpha_composite(drawn.image, (drawn.x // 2 * 2, drawn.y // 2 * 2))
    return picture.convert("L")


BOX = scoreboard_image.render_scoreboard(
    {"near_name": NAMES[0], "far_name": NAMES[1], "games_near": 0, "games_far": 0,
     "near": 0, "far": 0, "server": "near"}, W, H, **PLACE,
)  # fmt: skip
REGION = (BOX.x // 2 * 2, BOX.y // 2 * 2, BOX.x // 2 * 2 + BOX.image.width,
          BOX.y // 2 * 2 + BOX.image.height)  # fmt: skip


def mean_difference(a: Image.Image, b: Image.Image, mask: list[bool]) -> float:
    pa = list(a.crop(REGION).get_flattened_data())
    pb = list(b.crop(REGION).get_flattened_data())
    picked = [abs(x - y) for x, y, m in zip(pa, pb, mask, strict=True) if m]
    return sum(picked) / max(1, len(picked))


def shows(grab: Image.Image, want: Image.Image, others: list[Image.Image]) -> None:
    """The grabbed frame is the wanted board, not any other: compared where the two
    differ (digits, dot, colours), it's much closer to the wanted one."""
    w = list(want.crop(REGION).get_flattened_data())
    for other in others:
        o = list(other.crop(REGION).get_flattened_data())
        mask = [abs(x - y) > 30 for x, y in zip(w, o, strict=True)]
        assert any(mask)
        near_want = mean_difference(grab, want, mask)
        near_other = mean_difference(grab, other, mask)
        assert near_want * 4 < near_other, (near_want, near_other)


def test_score_overlay_numbers_follow_the_footage(
    db: Session, engine: Engine, gray_source: Path
) -> None:
    video_id, ids = scored_video(db, gray_source)
    out = export_reel(db, engine, video_id)

    into_4 = expected(2, 1, "far")  # rally 4 under way: far won rally 3
    after_4 = expected(3, 1, "near")  # rally 4's end at 78 s (output 9 s)
    into_2 = expected(1, 0, "near")  # the reordered clip: back to rally 2
    # After the fix below: 3-0, plus a point the far team won before rally 4 (its
    # serve says they served it, so the decoder adds a missed point): 3-1, far serving
    corrected = expected(3, 1, "far")
    boards = [into_4, after_4, into_2, corrected]
    plain = Image.new("L", (W, H), GRAY)

    shows(frame(out, 4.0), into_4, [b for b in boards if b is not into_4])
    shows(frame(out, 8.5), into_4, [after_4])  # just before the switch
    shows(frame(out, 9.5), after_4, [b for b in boards if b is not after_4])
    shows(frame(out, 13.0), into_2, [b for b in boards if b is not into_2])
    # The second part is over warm-up footage, before the match: no board
    shows(frame(out, 18.5), plain, boards)

    # A corrected score: rally 3 was the near team's. A new export shows it, without
    # a new reel or anything else changing
    crud.override_winner(session=db, video_id=video_id,
                         user_id=crud_owner(db), rally_id=ids[2], winner="near")  # fmt: skip
    again = export_reel(db, engine, video_id)
    shows(frame(again, 4.0), corrected, [b for b in boards if b is not corrected])
    shows(frame(again, 13.0), into_2, [b for b in boards if b is not into_2])


def crud_owner(db: Session) -> uuid.UUID:
    user = crud.get_user_by_email(session=db, email=settings.FIRST_SUPERUSER)
    assert user
    return user.id
