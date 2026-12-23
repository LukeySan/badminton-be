"""
Court geometry: video pixels <-> court meters, from court.json's 4 corners.

Court coordinates (meters), as seen from the camera:
    X = 0 on the left doubles sideline ... 6.10 on the right one
    Y = 0 on the near baseline ... 6.70 at the net ... 13.40 on the far baseline
    Z = height above the floor

The 4 corners give a homography for the floor (Z = 0). Points in the air (a shuttle in
flight, the server's hand) don't lie on the floor, so the floor homography puts them too
far from the camera. `calibrate` estimates the camera from the same 4 corners (focal
length from "the court's X and Y axes are perpendicular and equally scaled", principal
point at the image center), which allows mapping a pixel at a *known* height, e.g. a
serve at ~1 m.

Usage (prints the court lines' pixel positions and the estimated camera):
    python court_geometry.py results/match5/court.json
"""

import json
import sys

import cv2
import numpy as np

LENGTH, WIDTH = 13.40, 6.10
NET_Y = LENGTH / 2
NET_HEIGHT = 1.55                 # at the posts; 1.524 in the middle
CENTER_X = WIDTH / 2
SINGLES_INSET = 0.46              # singles sideline, inside the doubles one
SHORT_SERVICE = 1.98              # short service line, from the net
DOUBLES_LONG_SERVICE = 0.76       # doubles long service line, inside the baseline

# Sideline positions (X) of each line set; both use the full length (baselines).
LINE_SETS = {"doubles": (0.0, WIDTH), "singles": (SINGLES_INSET, WIDTH - SINGLES_INSET)}


class Court:
    def __init__(self, court_json):
        with open(court_json) as fh:
            data = json.load(fh)
        self._setup(data["corners"], data.get("video_size"))

    @classmethod
    def from_corners(cls, corners, video_size):
        """Court(court_json) without the file (worker addition): corners =
        {"far-left": [x, y], ...} in pixels of a video_size [w, h] frame."""
        court = cls.__new__(cls)
        court._setup(corners, video_size)
        return court

    def _setup(self, c, video_size):
        self.video_size = video_size
        img = np.float32([c["near-left"], c["near-right"], c["far-right"], c["far-left"]])
        crt = np.float32([[0, 0], [WIDTH, 0], [WIDTH, LENGTH], [0, LENGTH]])
        self.H = cv2.getPerspectiveTransform(img, crt).astype(np.float64)    # image -> floor
        self.Hinv = np.linalg.inv(self.H)                                      # floor -> image
        self.calib = None
        if self.video_size:
            try:
                self.calib = calibrate(self.Hinv, *self.video_size)
            except ValueError:
                self.calib = None

    # --- floor (Z = 0) ---
    def to_court(self, u, v):
        """Pixels -> floor meters (X, Y). Accepts scalars or arrays."""
        return _apply(self.H, u, v)

    def to_image(self, X, Y, Z=0.0):
        if Z == 0.0 or self.calib is None:
            return _apply(self.Hinv, X, Y)
        return _apply(self.calib.plane_to_image(Z), X, Y)

    def floor_sigma(self, u, v, px):
        """Std (meters) in X and Y of the floor position for a `px`-pixel detection error."""
        J = np.empty((2, 2))
        eps = 1.0
        x0 = np.array(self.to_court(u, v))
        J[:, 0] = (np.array(self.to_court(u + eps, v)) - x0) / eps
        J[:, 1] = (np.array(self.to_court(u, v + eps)) - x0) / eps
        cov = J @ J.T * px ** 2
        return float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))

    # --- points at a known height (needs the calibration) ---
    def to_court_at_height(self, u, v, z):
        """Pixels -> (X, Y) of the point at height z meters seen at that pixel."""
        if self.calib is None:
            return self.to_court(u, v)
        return _apply(np.linalg.inv(self.calib.plane_to_image(z)), u, v)

    def height_at_net(self, u, v):
        """Height (m) at which this pixel's viewing ray crosses the net plane (Y = 6.7),
        or None without a calibration. A shuttle caught in the net appears where its ray
        crosses the net plane at 0..1.55 m."""
        if self.calib is None:
            return None
        C, d = self.calib.ray(u, v)
        if abs(d[1]) < 1e-9:
            return None
        s = (NET_Y - C[1]) / d[1]
        return float(C[2] + s * d[2]) if s > 0 else None


class Calibration:
    def __init__(self, K, R, t):
        self.K, self.R, self.t = K, R, t
        self.center = (-R.T @ t).ravel()           # camera position in court meters

    def plane_to_image(self, z):
        """Homography from the horizontal plane at height z to pixels."""
        return self.K @ np.column_stack([self.R[:, 0], self.R[:, 1], z * self.R[:, 2] + self.t])

    def project(self, X, Y, Z):
        """Court meters (arrays) -> pixels (u, v); NaN for points behind the camera."""
        P = np.vstack([np.asarray(X, float), np.asarray(Y, float), np.asarray(Z, float)])
        cam = self.R @ P + self.t.reshape(3, 1)
        uvw = self.K @ cam
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
        bad = cam[2] <= 0.1
        u[bad], v[bad] = np.nan, np.nan
        return u, v

    def ray(self, u, v):
        d = self.R.T @ np.linalg.inv(self.K) @ np.array([u, v, 1.0])
        return self.center, d / np.linalg.norm(d)

    @property
    def focal(self):
        return float(self.K[0, 0])


def calibrate(Hinv, width, height):
    """Camera from a floor->image homography, assuming square pixels and the principal
    point at the image center. Raises ValueError when the focal length can't be solved."""
    cx, cy = width / 2.0, height / 2.0
    h1, h2, h3 = Hinv[:, 0], Hinv[:, 1], Hinv[:, 2]

    def centered(h):
        return np.array([h[0] - cx * h[2], h[1] - cy * h[2], h[2]])

    a, b = centered(h1), centered(h2)
    candidates = []
    if abs(a[2] * b[2]) > 1e-12:                              # r1 . r2 = 0
        f2 = -(a[0] * b[0] + a[1] * b[1]) / (a[2] * b[2])
        if f2 > 0:
            candidates.append(f2)
    if abs(b[2] ** 2 - a[2] ** 2) > 1e-12:                    # |r1| = |r2|
        f2 = (a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2) / (b[2] ** 2 - a[2] ** 2)
        if f2 > 0:
            candidates.append(f2)
    if not candidates:
        raise ValueError("no positive focal length")
    f = float(np.sqrt(np.mean(candidates)))
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    Ki = np.linalg.inv(K)
    lam = 1.0 / np.linalg.norm(Ki @ h1)
    r1, r2, t = lam * (Ki @ h1), lam * (Ki @ h2), lam * (Ki @ h3)
    if t[2] < 0:                                              # court in front of the camera
        r1, r2, t = -r1, -r2, -t
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(R)                               # nearest true rotation
    R = U @ Vt
    return Calibration(K, R, t.reshape(3))


def _apply(M, u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    w = M[2, 0] * u + M[2, 1] * v + M[2, 2]
    x = (M[0, 0] * u + M[0, 1] * v + M[0, 2]) / w
    y = (M[1, 0] * u + M[1, 1] * v + M[1, 2]) / w
    if x.ndim == 0:
        return float(x), float(y)
    return x, y


def line_distances(X, Y, lines="doubles"):
    """Where a floor point is relative to the lines used in rallies.

    Returns half (near/far), inside (bool, line counts as in), signed distances in meters
    (positive = inside) to the sideline and to that half's baseline, the distance to the
    net, and which line is nearest with its distance."""
    x0, x1 = LINE_SETS[lines]
    half = "near" if Y < NET_Y else "far"
    d_side = min(X - x0, x1 - X)
    d_base = Y if half == "near" else LENGTH - Y
    d_net = abs(Y - NET_Y)
    cands = {"sideline": abs(d_side), "baseline": abs(d_base), "net": d_net}
    nearest = min(cands, key=cands.get)
    return {"half": half, "inside": d_side >= 0 and d_base >= 0, "d_side": d_side,
            "d_base": d_base, "d_net": d_net, "nearest_line": nearest,
            "nearest_dist": cands[nearest]}


def main():
    court = Court(sys.argv[1])
    print("floor -> pixels:")
    for name, (X, Y) in {"near-left": (0, 0), "near-right": (WIDTH, 0), "net-left": (0, NET_Y),
                         "net-right": (WIDTH, NET_Y), "far-left": (0, LENGTH),
                         "far-right": (WIDTH, LENGTH), "near T": (CENTER_X, NET_Y - SHORT_SERVICE),
                         "far T": (CENTER_X, NET_Y + SHORT_SERVICE)}.items():
        u, v = court.to_image(X, Y)
        print(f"  {name:>10}: ({u:7.1f}, {v:6.1f})")
    cal = court.calib
    if cal is None:
        print("no calibration (video_size missing or focal length unsolvable)")
        return
    C = cal.center
    print(f"camera: focal {cal.focal:.0f} px, position X {C[0]:.1f} m, Y {C[1]:.1f} m "
          f"(negative = behind the near baseline), height {C[2]:.1f} m")
    for X in (0, CENTER_X, WIDTH):
        u, v = court.to_image(X, NET_Y, NET_HEIGHT)
        print(f"  net top at X={X:4.2f}: ({u:7.1f}, {v:6.1f})")


if __name__ == "__main__":
    main()
