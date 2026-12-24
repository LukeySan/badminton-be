"""
Per-rally evidence for automatic scoring (doubles), from player poses (poses.py) and the
shuttle track. The backend's decoder (backend/app/scoring/) turns it into who won each
point; it never needs the GPU again.

Ported from research (../badminton-test/TrackNetV3, EXPERIMENTS.md experiments 9 and 10),
same settings and the same arithmetic, so the same inputs give the same evidence:
  serve      serve_side.pose_cue / pose_guess: in the 0.8 s before the rally starts, the
             near team's front player (closest to the net) stands ON the centre line
             when the near team serves (the server at the T) and ~1 m off it when
             receiving -> P(near serves). For a far serve, the near receiver's side of
             the centre line gives the far server's court (diagonal); a near server's
             court isn't readable (50/50).
  set-ups    score_detected.serve_set: "players set for a serve" (near front player
             still, -0.6..1.8 m behind the short service line, on the centre line or
             0.6-1.6 m off it) in the windows ending 0, 1 and 2 s before the start
  gap        score_detected.gap_setups: serve set-ups inside the gap before the rally
             (each real rally starts from one; a gap hiding a missed point holds an
             extra one), scanned every 0.5 s from 1.5 s after the previous rally to
             2.5 s before this one; gap_setup_times: when each one ended (about when
             the serve came), for the app's "possibly missed rally" suggestions
  landing    rally_score.find_landing / hitter_cue / guess: P(near side won) from where
             the shuttle came down (weak: 54 % in research; the decoder shrinks it)
"""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from court_geometry import LENGTH, LINE_SETS, NET_HEIGHT, NET_Y, SHORT_SERVICE, WIDTH, Court, line_distances
from rally_detect import court_zone, in_zone

VERSION = "serve-pose-2"     # recorded with the evidence; bump when the evidence changes
# serve-pose-2: + gap_setup_times (the numbers are serve-pose-1's)

# serve_side.py / score_detected.py (the settings experiment 10 reports)
POSE_WINDOW = (-0.8, -0.1)    # s around the start: players set, shuttle not yet hit
CENTER_DIST = 0.6             # m: near front player this close to the centre line = near serves
P_SIDE = 0.98                 # trust in the pose's serving side (measured 99 %)
P_COURT = 0.9                 # ... and in the far server's court from the near receiver (97 %)
SETUP_OFFSETS = (0.0, -1.0, -2.0)
SETUP_MOVE = 0.05             # m between samples: "standing still"
GAP_STEP, GAP_MIN_RUN = 0.5, 3
GAP_AFTER_END, GAP_BEFORE_START = 1.5, 2.5

# rally_score.py (landing)
ZONE_MARGIN = 60          # px (at 1280 wide) outside the court (+ air above it) still ours
FLOOR_MARGIN = 2.0        # m outside the lines where a landing can be
STILL_RADIUS = 0.25       # m: a landed shuttle stays within this on the floor
STILL_MIN = 0.2           # s: ... for at least this long
LINE_CLOSE = 0.30
CONFIDENT_P = 0.8
N_SAMPLES = 400
TRACK_WIDTH = 1280        # the track is mapped to a frame this wide (research's pixel units)


# ---------------------------------------------------------------- serve (poses)

def frame_of(t: float, fps: float) -> int:
    return int(round(t * fps))


def pose_cue(poses: pd.DataFrame, fps: float, t: float) -> dict[str, dict[str, float]]:
    """Players just before a serve at time t: per side, the front player (closest to the
    net): signed distance to the centre line (xs, + = camera right), distance behind the
    short service line (ssl) and median movement between samples (move)."""
    w = poses[(poses.Frame >= frame_of(t + POSE_WINDOW[0], fps)) & (poses.Frame <= frame_of(t + POSE_WINDOW[1], fps))]
    w = w[(w.X > -0.5) & (w.X < WIDTH + 0.5) & (w.Y > -1) & (w.Y < LENGTH + 1)]
    out = {}
    for side in ("near", "far"):
        s = w[(w.Y < NET_Y) if side == "near" else (w.Y >= NET_Y)]
        if not len(s):
            continue
        s = s.assign(dnet=(s.Y - NET_Y).abs())
        front = s.loc[s.groupby("Frame").dnet.idxmin()]
        out[side] = {"xs": float(np.median(front.X - WIDTH / 2)),
                     "ssl": float(np.median(front.dnet - SHORT_SERVICE)),
                     "move": float(np.hypot(front.X.diff(), front.Y.diff()).median())
                     if len(front) > 1 else math.nan}
    return out


def pose_guess(pc: dict[str, dict[str, float]]) -> tuple[float, float] | None:
    """(P(near serves), P(far server in the camera's right court | far serves)), or None
    without the near front player. The decoder builds research's 4-way serve dict
    {(near|far, L|R): p} from these two numbers."""
    near = pc.get("near")
    if near is None:
        return None
    p_near = P_SIDE if abs(near["xs"]) < CENTER_DIST else 1 - P_SIDE
    # Far serve -> the near receiver is diagonal to the server: receiver on camera-left
    # means the far server is on camera-right ("R" in the camera's view).
    far_r = P_COURT if near["xs"] < 0 else 1 - P_COURT
    return p_near, far_r


def serve_set(pc: dict[str, dict[str, float]], move: float = SETUP_MOVE) -> bool:
    n = pc.get("near")
    if not n:
        return False
    xc = abs(n["xs"])
    return n["move"] < move and -0.6 <= n["ssl"] <= 1.8 and (xc < 0.4 or 0.6 < xc < 1.6)


def gap_setups(poses: pd.DataFrame, fps: float, t0: float, t1: float) -> int:
    """Runs of >= GAP_MIN_RUN scan points with the players set for a serve, in [t0, t1)."""
    return len(gap_setup_times(poses, fps, t0, t1))


def gap_setup_times(poses: pd.DataFrame, fps: float, t0: float, t1: float) -> list[float]:
    """gap_setups' runs, as the time each one ends: the last scan point with the
    players set (they stop standing still when the serve comes)."""
    times = list(np.arange(t0, t1, GAP_STEP))
    flags = [serve_set(pose_cue(poses, fps, t)) for t in times]
    out, run = [], 0
    for k, f in enumerate(flags + [False]):
        if f:
            run += 1
        else:
            if run >= GAP_MIN_RUN:
                out.append(round(float(times[k - 1]), 2))
            run = 0
    return out


def serve_evidence(poses: pd.DataFrame, fps: float, start: float, prev_end: float | None) -> dict[str, Any]:
    """The pose part of one rally's evidence (start: the rally's start; prev_end: the
    end of the rally before it, None for the video's first)."""
    pc = pose_cue(poses, fps, start)
    guess = pose_guess(pc)
    near = pc.get("near")
    times = None if prev_end is None else gap_setup_times(
        poses, fps, prev_end + GAP_AFTER_END, start - GAP_BEFORE_START)
    return {
        "p_near_serves": None if guess is None else guess[0],
        "p_far_court_right": None if guess is None else guess[1],
        "setup_windows": sum(serve_set(pose_cue(poses, fps, start + o)) for o in SETUP_OFFSETS),
        "gap_setups": None if times is None else len(times),
        "gap_setup_times": times,
        "near_front": None if near is None else {k: None if math.isnan(v) else round(v, 3)
                                                 for k, v in near.items()},
    }


# ---------------------------------------------------------------- landing (shuttle track)

class Track:
    """The shuttle track in research's pixel units (rally_score.MatchData): positions
    mapped to a TRACK_WIDTH-wide frame, the court calibrated from the corners."""

    def __init__(self, visible: Sequence[int], x: Sequence[float | None], y: Sequence[float | None],
                 fps: float, corners: Sequence[Sequence[float]], aspect: float):
        w, h = TRACK_WIDTH, TRACK_WIDTH / aspect
        self.fps = fps
        self.n = len(visible)
        # Not seen: 0, as in research's tracking CSVs (only frames seen are used)
        vis = np.array(visible, dtype=bool) & np.array([v is not None for v in x], dtype=bool)
        self.u = np.array([0.0 if v is None else v * w for v in x], dtype=float)
        self.v = np.array([0.0 if v is None else v * h for v in y], dtype=float)
        px = {name: [cx * w, cy * h] for name, (cx, cy) in
              zip(("far-left", "far-right", "near-right", "near-left"), corners)}
        self.court = Court.from_corners(px, (w, h))
        zone = court_zone([px["far-left"], px["far-right"], px["near-right"], px["near-left"]])
        self.inz = vis & np.array([bool(ok) and in_zone(zone, a, b, ZONE_MARGIN)
                                   for ok, a, b in zip(vis, self.u, self.v)])
        X, Y = self.court.to_court(self.u, self.v)
        self.floor_ok = (self.inz & (X > -FLOOR_MARGIN) & (X < LINE_SETS["doubles"][1] + FLOOR_MARGIN)
                         & (Y > -FLOOR_MARGIN) & (Y < LENGTH + FLOOR_MARGIN))
        self.px = w / 1280.0

    def frame(self, t: float) -> int:
        return frame_of(t, self.fps)


def still_runs(md: Track, f0: int, f1: int) -> list[list[int]]:
    runs, i = [], max(0, f0)
    limit = min(md.n, f1 + int(2 * md.fps))
    while i < min(f1, md.n):
        if not md.floor_ok[i]:
            i += 1
            continue
        X0, Y0 = md.court.to_court(md.u[i], md.v[i])
        pts, j, last = [i], i + 1, i
        while j < limit and j - last <= 3:
            if md.floor_ok[j]:
                X, Y = md.court.to_court(md.u[j], md.v[j])
                if math.hypot(X - X0, Y - Y0) > STILL_RADIUS:
                    break
                pts.append(j)
                last = j
            j += 1
        if pts[-1] - pts[0] >= STILL_MIN * md.fps and len(pts) >= 4:
            runs.append(pts)
            i = pts[-1] + 1
        else:
            i += 1
    return runs


def find_landing(md: Track, end_t: float) -> dict[str, Any]:
    f_end = md.frame(end_t)
    runs = still_runs(md, f_end - int(1.0 * md.fps), f_end + int(1.5 * md.fps))
    if runs:
        best = min(runs, key=lambda r: abs(r[0] - f_end))
        first = best[:5]
        u, v = float(np.median(md.u[first])), float(np.median(md.v[first]))
        status, frame, extra = "clear", best[0], 0.0
    else:
        cand = [f for f in range(f_end - int(0.5 * md.fps), min(md.n, f_end + int(0.3 * md.fps)))
                if 0 <= f and md.floor_ok[f]]
        if not cand:
            return {"status": "none"}
        frame = cand[-1]
        u, v = float(md.u[frame]), float(md.v[frame])
        status, extra = "unclear", 1.0
    X, Y = md.court.to_court(u, v)
    sx, sy = md.court.floor_sigma(u, v, 6 * md.px)
    return {"status": status, "frame": frame, "t": frame / md.fps, "u": u, "v": v, "X": X, "Y": Y,
            "sx": math.hypot(sx, 0.15, extra), "sy": math.hypot(sy, 0.15, extra),
            "net_h": md.court.height_at_net(u, v)}


def _likelihood(md: Track, uv, X, Y, Z, sigma):
    pu, pv = md.court.calib.project(X, Y, Z)
    d2 = (pu - uv[0]) ** 2 + (pv - uv[1]) ** 2
    return float(np.nanmean(np.exp(-d2 / (2 * sigma ** 2)))) if np.any(~np.isnan(d2)) else 0.0


def hitter_cue(md: Track, land: dict[str, Any], rng: np.random.Generator) -> tuple[float, int]:
    if land["status"] == "none" or md.court.calib is None:
        return 0.0, 0
    fl = land["frame"]
    frames = [f for f in range(fl - int(0.7 * md.fps), fl - int(0.15 * md.fps)) if 0 <= f < md.n and md.inz[f]]
    if len(frames) > 4:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, 4).astype(int)]
    sigma = 8 * md.px
    total, used = 0.0, 0
    for f in frames:
        dt = (fl - f) / md.fps
        like = {}
        for side, sign in (("near", -1), ("far", 1)):
            dY = rng.uniform(0.1, min(4.5, 0.1 + 10 * dt), N_SAMPLES)
            X = land["X"] + rng.uniform(-1, 1, N_SAMPLES) * min(1.5, 4 * dt)
            Z = rng.uniform(0.05, min(3.5, 0.3 + 7 * dt), N_SAMPLES)
            like[side] = _likelihood(md, (md.u[f], md.v[f]), X, land["Y"] + sign * dY, Z, sigma)
        if max(like.values()) < 1e-4:
            continue
        total += math.log((like["near"] + 1e-6) / (like["far"] + 1e-6))
        used += 1
    if used:
        total /= math.sqrt(used)
    return float(np.clip(total, -math.log(9), math.log(9))), used


def guess(land: dict[str, Any], hitter_llr: float, lines: str, rng: np.random.Generator,
          p_net_catch: float = 0.25) -> dict[str, Any]:
    """P(near side won) from the landing (rally_score.guess)."""
    if land["status"] == "none":
        return {"q": 0.5, "confident": False, "reason": "no landing"}
    X = rng.normal(land["X"], land["sx"], 2000)
    Y = rng.normal(land["Y"], land["sy"], 2000)
    x0, x1 = LINE_SETS[lines]
    far_half = Y >= NET_Y
    inside = (X >= x0) & (X <= x1) & (Y >= 0) & (Y <= LENGTH)
    d_net = np.abs(Y - NET_Y)
    p_other = np.where(d_net > 2, 0.97, np.where(d_net > 1, 0.9, 0.75))
    prior_near = np.where(far_half, p_other, 1 - p_other)
    odds = prior_near / (1 - prior_near) * math.exp(hitter_llr)
    p_hit_near = odds / (1 + odds)
    near_wins = np.where(inside, far_half.astype(float), 1 - p_hit_near)
    net_h = land.get("net_h")
    in_net = p_net_catch if (net_h is not None and 0 <= net_h <= NET_HEIGHT
                             and NET_Y <= land["Y"] < NET_Y + 1.5) else 0.0
    q = (1 - in_net) * float(near_wins.mean()) + in_net * float((1 - p_hit_near).mean())
    ld = line_distances(land["X"], land["Y"], lines)
    reasons = []
    if land["status"] != "clear":
        reasons.append("landing unclear")
    close = max(LINE_CLOSE, 2 * (land["sx"] if ld["nearest_line"] == "sideline" else land["sy"]))
    if ld["nearest_dist"] < close:
        reasons.append(f"{ld['nearest_dist'] * 100:.0f} cm from {ld['nearest_line']}")
    if in_net:
        reasons.append("maybe in the net")
    if max(q, 1 - q) < CONFIDENT_P:
        reasons.append(f"p={max(q, 1 - q):.2f}")
    return {"q": q, "confident": not reasons, "reason": "; ".join(reasons), "in_net": in_net, **ld}


def landing_evidence(track: Track, end: float, seed: int) -> dict[str, Any]:
    """P(near side won) from the landing, as score_detected.build computes it (raw: the
    decoder shrinks it toward 50/50)."""
    land = find_landing(track, end)
    llr, _ = hitter_cue(track, land, np.random.default_rng(seed))
    g = guess(land, llr, "doubles", np.random.default_rng(seed))
    return {"q_near_landing": float(g["q"]), "landing": land["status"]}


# ---------------------------------------------------------------- one call for the worker

def rally_evidence(poses: pd.DataFrame, track: Track | None, fps: float,
                   rallies: Sequence[tuple[float, float]], k: int, seed: int | None = None) -> dict[str, Any]:
    """Evidence for rallies[k] ((start, end) seconds, all the video's rallies in time
    order). seed: the landing's random samples (default k)."""
    start, end = rallies[k]
    prev_end = rallies[k - 1][1] if k > 0 else None
    out = {"start": start, "end": end, "prev_end": prev_end,
           **serve_evidence(poses, fps, start, prev_end)}
    if track is None:
        out.update(q_near_landing=None, landing="none")
    else:
        out.update(landing_evidence(track, end, k if seed is None else seed))
    return out


def corners_px(corners: Sequence[Sequence[float]], width: float, height: float) -> list[list[float]]:
    return [[x * width, y * height] for x, y in corners]

