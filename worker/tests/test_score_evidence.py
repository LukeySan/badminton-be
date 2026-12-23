"""
Scoring evidence (score_evidence.py, poses.py, evidence_job.py). Needs the worker's
dependencies; run locally from the repo root: uv run pytest worker/tests -q

The reference: research's per-chapter evidence for the 4 labeled matches
(backend/tests/fixtures/score_reference/, exported by score_detected.py
--export-reference from research's whole-video RTMO poses). Given the same poses and
tracking (from ../badminton-test, skipped without it), the worker's functions must
give the same numbers.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WORKER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKER))

from court_geometry import LENGTH, WIDTH  # noqa: E402
from poses import nms, pose_frames, sample_step  # noqa: E402
from score_evidence import Track, landing_evidence, rally_evidence  # noqa: E402

RESEARCH = WORKER.parents[1] / "badminton-test" / "TrackNetV3"
REFERENCE = WORKER.parent / "backend" / "tests" / "fixtures" / "score_reference"
needs_research = pytest.mark.skipif(not RESEARCH.exists(), reason="needs ../badminton-test")


def reference(name: str) -> dict:
    return json.loads((REFERENCE / f"{name}.json").read_text())


def research_poses(name: str) -> pd.DataFrame:
    p = pd.read_csv(RESEARCH / "results" / name / "poses_rtmo_s2.csv",
                    usecols=["Frame", "CourtX", "CourtY"])
    return pd.DataFrame({"Frame": p.Frame, "X": WIDTH * p.CourtX, "Y": LENGTH * (1 - p.CourtY)})


def research_match(name: str) -> dict:
    matches = json.loads((RESEARCH / "matches_fast.json").read_text())
    return next(m for m in matches if m["name"] == name)


@needs_research
@pytest.mark.parametrize("name", ["match1", "match3", "match4", "match5"])
def test_serve_evidence_matches_research(name: str) -> None:
    chapters = reference(name)["chapters"]
    poses = research_poses(name)
    rallies = [(c["start"], c["end"]) for c in chapters]
    for k, c in enumerate(chapters):
        got = rally_evidence(poses, None, 30.0, rallies, k)
        assert got["p_near_serves"] == c["p_near_serves"], (name, k)
        assert got["p_far_court_right"] == c["p_far_court_right"], (name, k)
        assert got["setup_windows"] == c["setup_windows"], (name, k)
        if k > 0:  # research's first chapter has no gap scan
            assert got["gap_setups"] == c["gap_setups"], (name, k)


@needs_research
@pytest.mark.parametrize("name", ["match3", "match4", "match5"])
def test_landing_matches_research(name: str) -> None:
    """From the tracking positions as fractions (what the trajectory file stores).
    Not match 1: research measured it in 1080p pixels with 720p-tuned pixel margins;
    the worker always uses 1280-wide units."""
    m = research_match(name)
    court = json.loads((RESEARCH / m["court"]).read_text())
    w, h = court["video_size"]
    corners = [[court["corners"][k][0] / w, court["corners"][k][1] / h]
               for k in ("far-left", "far-right", "near-right", "near-left")]
    with open(RESEARCH / m["csv"]) as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(r["Frame"]))
    visible = [int(r["Visibility"]) for r in rows]
    x = [float(r["X"]) / w if v else None for r, v in zip(rows, visible)]
    y = [float(r["Y"]) / h if v else None for r, v in zip(rows, visible)]
    track = Track(visible, x, y, 30.0, corners, aspect=w / h)
    chapters = reference(name)["chapters"]
    same = 0
    for k, c in enumerate(chapters):
        got = landing_evidence(track, c["end"], seed=k)["q_near_landing"]
        same += abs(got - c["q_near_landing"]) < 1e-9
    assert same == len(chapters)


def test_evidence_has_every_field_the_backend_stores() -> None:
    """crud.finish_evidence_job saves these columns; a missing one failed a live job
    (end was missing: NOT NULL)."""
    from app.crud import EVIDENCE_FIELDS

    poses = pd.DataFrame({"Frame": [0, 2], "X": [3.0, 3.0], "Y": [4.0, 4.0]})
    got = rally_evidence(poses, None, 30.0, [(1.0, 5.0), (20.0, 26.0)], 1)
    assert set(got) == set(EVIDENCE_FIELDS)
    assert (got["start"], got["end"], got["prev_end"]) == (20.0, 26.0, 5.0)


def test_frames_are_the_serve_windows_and_gap_pairs() -> None:
    assert (sample_step(30), sample_step(60), sample_step(25), sample_step(10)) == (2, 4, 2, 1)
    rallies = [(10.0, 18.0), (40.0, 50.0)]
    frames = pose_frames(30.0, 3000, rallies, [1])
    window = [f for f in frames if 37 * 30 <= f <= 40.5 * 30]
    assert window == list(range(37 * 30, int(40.5 * 30) + 1, 2))  # every sample
    gap = [f for f in frames if f < 37 * 30]
    assert gap and all(f % 2 == 0 and (f // 2) % 8 < 2 for f in gap)  # pairs
    assert min(gap) >= (18 + 1.5 - 0.8) * 30
    assert pose_frames(30.0, 3000, rallies, [0]) == list(range(7 * 30, 10 * 30 + 15 + 1, 2))


def test_nms_keeps_the_best_of_overlapping_people() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [0, 0, 5, 5]], float)
    scores = np.array([0.8, 0.9, 0.75, 0.5])
    assert list(nms(boxes, scores)) == [1, 2]  # 0 overlaps 1; 3 is below 0.7
    assert list(nms(boxes, np.zeros(4))) == []


@pytest.mark.skipif(not (WORKER / "ckpts" / "rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.onnx")
                    .exists(), reason="needs the RTMO model")
@needs_research
def test_compute_evidence_end_to_end_on_a_real_clip() -> None:
    """The whole job on match 1 (a 1-minute 1080p clip): research's chapter times in,
    the side read and set-ups out, as research has them."""
    from evidence_job import compute_evidence

    m = research_match("match1")
    court = json.loads((RESEARCH / m["court"]).read_text())
    w, h = court["video_size"]
    corners = [[court["corners"][k][0] / w, court["corners"][k][1] / h]
               for k in ("far-left", "far-right", "near-right", "near-left")]
    chapters = reference("match1")["chapters"]
    rallies = [(i + 1, c["start"], c["end"]) for i, c in enumerate(chapters)]
    result = compute_evidence(str((RESEARCH / m["video"]).resolve()), corners, rallies,
                              [i for i, _, _ in rallies], None, log=lambda _: None)
    assert len(result["evidence"]) == len(chapters)
    sides = [result["evidence"][i]["p_near_serves"] for i, _, _ in rallies]
    assert sides == [c["p_near_serves"] for c in chapters]
