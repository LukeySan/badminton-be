"""
Stored evidence + what the user told us -> the decoder's per-rally inputs.

Same settings and arithmetic as research's score_detected.py (experiment 10, the
defaults behind its reported numbers), checked against its exported inputs in
tests/scoring/test_decoder_reference.py:
  p_real    the v1.1 classifier's P(real rally), capped at 0.93 (it gives ~0.99 to real
            rallies and confident fakes alike), times an odds ratio for how many of the
            3 windows before the start show the players set for a serve
  p_hidden  P(a missed point right before the rally), by the gap since the previous
            rally, times an odds ratio for the serve set-ups seen inside that gap
  q_near    the landing guess, shrunk toward 50/50 (it claims far more certainty than
            its ~54 % accuracy)
  serve     research's 4-way serve dict, from P(near serves) and the far server's court
The settings were picked on the same 4 matches they were measured on (optimistic).
"""

from dataclasses import dataclass

from app.scoring.decoder import Court, DecoderRally, Side

LANDING_WEIGHT = 0.3
SERVE_EPS = 0.05  # chance the serve evidence is pure noise
P_REAL_CAP = 0.93
P_REAL_MIN = 0.02
# Odds multiplier for "real" when 0, 1, 2, 3 windows show players set for a serve
SETUP_LR = (0.25, 0.5, 3.0, 3.0)
# P(missed point before a rally) from this gap (seconds) up
HIDDEN_BINS = ((8.0, 0.05), (15.0, 0.15), (20.0, 0.35))
# Odds multiplier for a missed point when the gap holds 0, 1, 2+ serve set-ups
GAP_SETUP_LR = (0.2, 1.3, 5.0)
HIDDEN_FIRST = 0.02  # before the match's first rally
# P(the players changed ends at an end-change point: after a game, at 11 in game 3).
# The rules say always; casual players often don't, so it's chosen from the serves
# after it, leaning towards a switch (decoder.py). Not measured: all 4 labeled matches
# switch (match 5 is the only one with a game change).
SWITCH_PRIOR = 0.8
# Ask "did the players switch ends?" unless the decoder is this sure. High on purpose:
# the serves (by side) often can't tell "stayed" from "the other team serving", and a
# wrong choice relabels every point after it (tests/scoring/test_rules.py).
END_CHANGE_SURE = 0.95
# A rally the user kept (confirmed a "maybe", added or reshaped it) is a rally; it may
# still be a let or a warm-up hit, so not 1.
P_REAL_USER = 0.98


@dataclass(frozen=True)
class Evidence:
    """One rally's stored evidence (the RallyEvidence row's numbers)."""

    p_near_serves: float | None = None
    p_far_court_right: float | None = None
    setup_windows: int | None = None
    gap_setups: int | None = None
    q_near_landing: float | None = None


def serve_dict(
    p_near: float | None, far_right: float | None
) -> dict[tuple[Side, Court], float] | None:
    """serve_side.pose_guess's {(side, court): p}: a near server's court isn't readable
    (they stand on the centre line), so 50/50."""
    if p_near is None or far_right is None:
        return None
    return {
        ("near", "R"): p_near / 2,
        ("near", "L"): p_near / 2,
        ("far", "R"): (1 - p_near) * far_right,
        ("far", "L"): (1 - p_near) * (1 - far_right),
    }


def p_real(classifier: float | None, setup_windows: int | None) -> float:
    """score_detected.p_real_of. classifier None (v1 detector): the cap."""
    p = min(
        max(P_REAL_CAP if classifier is None else classifier, P_REAL_MIN), P_REAL_CAP
    )
    if setup_windows is not None:
        odds = p / (1 - p) * SETUP_LR[min(setup_windows, len(SETUP_LR) - 1)]
        p = odds / (1 + odds)
    return p


def p_hidden(gap_before: float | None, gap_setups: int | None) -> float:
    """score_detected.hidden_prior. gap_before None: the match's first rally."""
    if gap_before is None:
        return HIDDEN_FIRST
    h = 0.0
    for lo_s, p in HIDDEN_BINS:
        if gap_before >= lo_s:
            h = p
    if h <= 0 or h >= 1 or gap_setups is None:
        return h
    odds = h / (1 - h) * GAP_SETUP_LR[min(gap_setups, len(GAP_SETUP_LR) - 1)]
    return odds / (1 + odds)


def q_near(landing: float | None) -> float | None:
    return None if landing is None else 0.5 + LANDING_WEIGHT * (landing - 0.5)


def decoder_rally(
    evidence: Evidence | None,
    *,
    classifier: float | None,
    gap_before: float | None,
    kept_by_user: bool = False,
) -> DecoderRally:
    """The decoder's input for one rally from its evidence (None: not computed yet,
    so no serve, landing or set-up evidence)."""
    ev = evidence or Evidence()
    real = P_REAL_USER if kept_by_user else p_real(classifier, ev.setup_windows)
    return {
        "q_near": q_near(ev.q_near_landing),
        "serve": serve_dict(ev.p_near_serves, ev.p_far_court_right),
        "p_real": real,
        "p_hidden": p_hidden(gap_before, ev.gap_setups),
    }
