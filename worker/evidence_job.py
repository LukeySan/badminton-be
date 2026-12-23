"""
One evidence job: player poses around the rallies that need them (poses.py), then each
rally's evidence (score_evidence.py) for the backend's score decoder.

Reads the ORIGINAL upload, not the 512x288 analysis copy: measured on the 4 labeled
matches (research modal_worker_poses.py + score_detected.py --poses), the analysis
copy changed the serving side on 5 of 143 rallies and the "players set" check on ~20 %,
and the scoring after both question rounds fell from 138/141 to 129/141 (games with the
exact score 3/5 -> 0/5). On the original the worker's poses give research's numbers
exactly. Cost on a T4: ~4.2 s per video-minute (match 4 and 5, CUDA).
"""

import functools
from collections.abc import Callable, Sequence
from typing import Any, TypedDict

import cv2

from job_errors import VideoUnreadable
from poses import PoseModel, pose_frames, run_poses
from score_evidence import VERSION, Track, rally_evidence


@functools.cache
def pose_model() -> PoseModel:
    """Loaded once per worker process (raises poses.PoseModelMissing)."""
    return PoseModel()


class EvidenceResult(TypedDict):
    version: str  # score_evidence.VERSION
    evidence: dict[int, dict[str, Any]]  # rally id -> its evidence


def compute_evidence(
    video_path: str,
    corners: Sequence[Sequence[float]],
    rallies: Sequence[tuple[int, float, float]],
    targets: Sequence[int],
    trajectory: dict[str, Any] | None,
    on_progress: Callable[[float], None] | None = None,
    log: Callable[[str], None] = print,
    model: PoseModel | None = None,
) -> EvidenceResult:
    """Evidence for the rallies whose ids are in `targets`. rallies: all the video's
    (id, start, end) in time order; trajectory: {fps, visible, x, y} (fractions) or
    None (then no landing guess)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise VideoUnreadable(f"OpenCV can't open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if not fps or not n_frames or not width or not height:
        raise VideoUnreadable(f"OpenCV reads no frames from {video_path}")
    times = [(start, end) for _, start, end in rallies]
    wanted = set(targets)
    indices = [k for k, (rally_id, _, _) in enumerate(rallies) if rally_id in wanted]
    frames = pose_frames(fps, n_frames, times, indices)
    model = model or pose_model()
    log(f"reading serves: {len(indices)} rallies, {len(frames)} frames ({model.device})")
    poses = run_poses(video_path, frames, corners, model, on_progress)
    track = None
    if trajectory is not None:
        track = Track(trajectory["visible"], trajectory["x"], trajectory["y"],
                      float(trajectory["fps"]), corners, aspect=width / height)
    evidence = {rallies[k][0]: rally_evidence(poses, track, fps, times, k) for k in indices}
    return {"version": VERSION, "evidence": evidence}
