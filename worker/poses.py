"""
Player positions around serves, for automatic scoring (score_evidence.py reads them).

The model is RTMO-s (OpenMMLab, Apache-2.0): one network finds the people and their 17
COCO keypoints. It runs with onnxruntime on the GPU: CUDA with an NVIDIA card, CoreML
on a Mac (else the CPU). The inference steps are ported from rtmlib 0.0.16's RTMO class (Apache-2.0,
github.com/Tau-J/rtmlib), which research used: letterbox the frame into 640x640 with grey
(114) padding, no normalisation (the model does its own), then NMS with IoU 0.45 and
score 0.7. rtmlib itself isn't a dependency because it requires opencv-contrib-python,
which clashes with opencv-python.

Only some frames are run (research EXPERIMENTS.md, experiment 10, "production cost"):
  - every sample from 3 s before to 0.5 s after each rally start: the serve read and
    the "players set for a serve" check look at the 0.8 s windows before it;
  - in the gaps between rallies, one pair of consecutive samples out of every 8: the
    scan for serve set-ups inside a gap needs a little motion ("standing still").
A sample is every ~1/15 s: every 2nd frame at 30 fps (research's "stride 2"), every 4th
at 60 fps, so the "standing still" threshold means the same at any frame rate.

Each person's position is their feet (ankles, else hips) mapped onto the court with the
4 corners: X 0..6.1 m from the left doubles sideline, Y 0..13.4 m from the near
baseline (court_geometry.py's axes). Rounded like research's pose CSVs (court fractions
to 3 decimals), so evidence computed from either agrees.
"""

import os
from collections.abc import Callable, Iterable, Sequence

import cv2
import numpy as np
import pandas as pd

from court_geometry import LENGTH, WIDTH
from job_errors import PoseModelMissing

WORKER_DIR = os.path.dirname(os.path.abspath(__file__))
RTMO_FILE = os.path.join(WORKER_DIR, "ckpts", "rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.onnx")
INPUT_SIZE = 640
NMS_IOU = 0.45
SCORE_MIN = 0.7          # person score
KEYPOINT_MIN = 0.3       # keypoints below this score don't count (research's detect_pose_rtmlib)
MAX_PERSONS = 6

SAMPLES_PER_SECOND = 15  # research ran every 2nd frame of 30 fps video
SERVE_BEFORE, SERVE_AFTER = 3.0, 0.5    # s around each rally start, every sample
PAIR_EVERY = 8           # gap scan: 2 consecutive samples out of every 8
GAP_AFTER_END, GAP_BEFORE_START = 1.5, 2.5   # the gap scan's span (score_evidence.gap_setups)
CUE_WINDOW = (-0.8, -0.1)                    # score_evidence.POSE_WINDOW
SEEK_SECONDS = 10.0      # jump ahead with a seek instead of decoding when this far


def sample_step(fps: float) -> int:
    """Frames between samples: 2 at 30 fps, 4 at 60 fps, 1 at 15 fps or less."""
    return max(1, round(fps / SAMPLES_PER_SECOND))


def pose_frames(fps: float, n_frames: int, rallies: Sequence[tuple[float, float]],
                targets: Iterable[int]) -> list[int]:
    """Frames to run for the rallies at index `targets` of `rallies` (all the video's
    rallies as (start, end) seconds, in time order): the serve window around each
    target's start, and the gap scan between the rally before it and its start."""
    step = sample_step(fps)
    keep: set[int] = set()

    def samples(t0: float, t1: float) -> range:
        f0 = max(0, int(np.ceil(t0 * fps / step)) * step)
        return range(f0, min(n_frames - 1, int(t1 * fps)) + 1, step)

    for k in targets:
        start = rallies[k][0]
        keep.update(samples(start - SERVE_BEFORE, start + SERVE_AFTER))
        if k > 0:
            t0 = rallies[k - 1][1] + GAP_AFTER_END + CUE_WINDOW[0]
            t1 = start - GAP_BEFORE_START + CUE_WINDOW[1]
            keep.update(f for f in samples(t0, t1) if (f // step) % PAIR_EVERY < 2)
    return sorted(keep)


# ---------------------------------------------------------------- the model

def providers() -> list[str]:
    """CUDA (NVIDIA), else CoreML (Apple: 54 vs 76 ms per frame on the CPU, positions
    within 1.3 cm of the CPU's on 46 people of match 4), else the CPU."""
    import onnxruntime as ort

    available = ort.get_available_providers()
    preferred = ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
    return [p for p in preferred if p in available]


class PoseModel:
    """RTMO: frame (BGR, any size) -> keypoints (N, 17, 2) in pixels, scores (N, 17)."""

    def __init__(self, path: str = RTMO_FILE) -> None:
        if not os.path.exists(path):
            raise PoseModelMissing(f"pose model missing: {path} (see worker/ckpts/README.md)")
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3          # no warnings about unused providers
        self.session = ort.InferenceSession(path, sess_options=options, providers=providers())
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    @property
    def device(self) -> str:
        used = self.session.get_providers()
        return next((name for provider, name in (("CUDAExecutionProvider", "cuda"),
                                                 ("CoreMLExecutionProvider", "coreml"))
                     if provider in used), "cpu")

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        padded, ratio = letterbox(frame)
        blob = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32)[None]
        dets, poses = self.session.run(self.output_names, {self.input_name: blob})
        boxes, box_scores = dets[0, :, :4] / ratio, dets[0, :, 4]
        keypoints, scores = poses[0, :, :, :2] / ratio, poses[0, :, :, 2]
        keep = nms(boxes, box_scores)
        return keypoints[keep], scores[keep]


def letterbox(img: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, float]:
    padded = np.ones((size, size, 3), dtype=np.uint8) * 114
    ratio = min(size / img.shape[0], size / img.shape[1])
    h, w = int(img.shape[0] * ratio), int(img.shape[1] * ratio)
    padded[:h, :w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.uint8)
    return padded, ratio


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float = NMS_IOU,
        score_min: float = SCORE_MIN) -> np.ndarray:
    """Indices of the boxes kept, best first (rtmlib's numpy NMS, one class)."""
    valid = np.flatnonzero(scores > score_min)
    if not len(valid):
        return valid
    b, s = boxes[valid], scores[valid]
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = s.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        w = np.maximum(0.0, np.minimum(x2[i], x2[order[1:]]) - np.maximum(x1[i], x1[order[1:]]) + 1)
        h = np.maximum(0.0, np.minimum(y2[i], y2[order[1:]]) - np.maximum(y1[i], y1[order[1:]]) + 1)
        inter = w * h
        overlap = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.flatnonzero(overlap <= iou) + 1]
    return valid[np.array(keep, dtype=int)]


# ---------------------------------------------------------------- positions on the court

def court_homography(corners_px: Sequence[Sequence[float]]) -> np.ndarray:
    """Video pixels -> court fractions: x 0..1 left to right, y 0 at the far baseline
    .. 1 at the near one. corners: far-left, far-right, near-right, near-left."""
    src = np.array(corners_px, dtype=np.float32)
    dst = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def feet_point(kpts: np.ndarray) -> np.ndarray:
    """Mean of the ankles (15, 16), else of the hips (11, 12), else of everything;
    keypoints below KEYPOINT_MIN were zeroed by the caller."""
    for idx in ([15, 16], [11, 12]):
        pts = kpts[idx]
        valid = pts[(pts[:, 0] != 0) | (pts[:, 1] != 0)]
        if len(valid):
            return valid.mean(axis=0)
    return kpts.mean(axis=0)


def feet_on_court(keypoints: np.ndarray, scores: np.ndarray, H: np.ndarray) -> list[tuple[float, float]]:
    """(X, Y) in court meters for each person (at most MAX_PERSONS)."""
    out = []
    for kpts, sc in zip(keypoints[:MAX_PERSONS], scores[:MAX_PERSONS]):
        masked = np.where((sc > KEYPOINT_MIN)[:, None], kpts.astype(np.float32), 0.0)
        fx, fy = feet_point(masked)
        cx, cy = cv2.perspectiveTransform(np.array([[[fx, fy]]], dtype=np.float32), H)[0, 0]
        cx, cy = round(float(cx), 3), round(float(cy), 3)
        out.append((WIDTH * cx, LENGTH * (1 - cy)))
    return out


def run_poses(video_path: str, frames: Sequence[int], corners: Sequence[Sequence[float]],
              model: PoseModel, on_progress: Callable[[float], None] | None = None) -> pd.DataFrame:
    """Run the model on `frames` (sorted) of the video. corners: 4 fractions of the
    frame (far-left, far-right, near-right, near-left). Returns one row per person per
    frame: Frame, X, Y (court meters)."""
    cap = cv2.VideoCapture(video_path)
    width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    H = court_homography([(x * width, y * height) for x, y in corners])
    seek = int(SEEK_SECONDS * (cap.get(cv2.CAP_PROP_FPS) or 30.0))
    rows: list[tuple[int, float, float]] = []
    pos = 0                                   # index of the next frame cap.read() returns
    try:
        for done, f in enumerate(frames):
            if f - pos > seek:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                pos = f
            while pos < f:
                if not cap.grab():
                    return _frame(rows)
                pos += 1
            ok, image = cap.read()
            pos += 1
            if not ok:
                break
            keypoints, scores = model(image)
            rows += [(f, X, Y) for X, Y in feet_on_court(keypoints, scores, H)]
            if on_progress and done % 50 == 0:
                on_progress(done / len(frames))
    finally:
        cap.release()
    return _frame(rows)


def _frame(rows: list[tuple[int, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["Frame", "X", "Y"])
