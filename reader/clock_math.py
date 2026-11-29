"""The time from clock hands by geometry, and a frontal view of a tilted dial from its marks. numpy only.

Angles are clockwise from 12 o'clock in degrees, with image y pointing down (as clock_read.hand_angle).

Who is the hour hand is not learnt here but worked out: the hour hand stands at 30h + m/2 (+ s/120), the minute
hand at 6m + s/10, the second hand at 6s. `time_joint` tries every assignment of the seen hands to these roles and
keeps the one whose angles agree best; the length of a hand only breaks near-ties (the literature's main failure:
two hands of similar length read swapped [1]; a vision-language model relying on hand thickness [2]).

[1] C. Yang, W. Xie, A. Zisserman. It's About Time: Analog Clock Reading in the Wild. CVPR 2022. arXiv:2111.09162.
[2] T. Fu, M. González, J. Conde, E. Merino-Gómez, P. Reviriego. Have Multimodal Large Language Models (MLLMs) Really
    Learned to Tell the Time on Analog Clocks? arXiv preprint, 2025. arXiv:2505.10862.
"""

from __future__ import annotations

import itertools
import math
import re

import numpy as np


def hand_angle(c, p) -> float:
    return math.degrees(math.atan2(p[0] - c[0], -(p[1] - c[1]))) % 360


def wrap(a):
    """A signed angle difference in (-180, 180]."""
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def angles_of(h: int, m: int, s: int = 0) -> tuple[float, float, float]:
    """(hour, minute, second) hand angles of a time on a 12-hour dial, the hands moving smoothly."""
    return ((30 * (h % 12) + m / 2 + s / 120) % 360, (6 * m + s / 10) % 360, (6 * s) % 360)


def _time_from(theta_h: float, theta_m: float, theta_s: float | None):
    """The time the angles mean, and how far they are from a consistent clock (degrees on each hand)."""
    s = None if theta_s is None else int(round(theta_s / 6.0)) % 60
    m_cont = theta_m / 6.0 if s is None else (theta_m - s / 10.0) / 6.0  # minutes on the minute hand
    m_round = int(round(m_cont))  # 60 carries into the next hour: 3:59:59 without a second hand is 4:00
    r_m = 0.0 if s is None else float(wrap(theta_m - (6 * m_round + s / 10.0)))
    m_exact = m_cont if s is None else m_round + s / 60.0
    h_raw = int(round((theta_h - m_exact / 2.0) / 30.0))
    r_h = float(wrap(theta_h - (30 * h_raw + m_exact / 2.0)))
    total = (h_raw * 60 + m_round) % 720
    return (total // 60, total % 60, s), r_h, r_m


def time_by_length(hands):
    """The classical rule: the shortest hand is the hour hand, the longest of the rest the minute hand; with three
    hands the longest is the second hand. `hands`: [(angle, length)], at least one."""
    order = sorted(hands, key=lambda a: a[1])
    if len(order) == 1:
        return _time_from(order[0][0], order[0][0], None)[0]
    if len(order) == 2:
        return _time_from(order[0][0], order[1][0], None)[0]
    return _time_from(order[0][0], order[1][0], order[2][0])[0]


def time_joint(hands, second: bool, sigma_h: float = 3.0, sigma_m: float = 2.0, length_weight: float = 1.0,
               tip_sigma: float | None = None):
    """The time whose hand angles agree best with the seen hands.

    `hands`: [(angle, length)] of the peaks found; a hand hidden under another is one peak serving two roles.
    `second`: whether the dial has a second hand (then one peak is the second hand).
    `tip_sigma`: how far a found tip may be off, in the units of the lengths (pixels); when given, each hand's angle
    tolerance is the angle that error makes at that hand's length, so a short hand is trusted less (else the fixed
    sigma_h and sigma_m, degrees).
    Cost of an assignment: (r_h / sigma_h)^2 + (r_m / sigma_m)^2, plus length_weight * 10 * the log ratio by which
    the hour hand is longer than the minute hand, or the second hand shorter than the minute hand, when it is.
    Returns (time, cost, margin): margin is the cost of the best
    assignment that gives another time, minus the best cost (bigger: surer).
    """
    roles = 3 if second else 2
    n = len(hands)
    best: dict[tuple, float] = {}
    for pick in itertools.product(range(n), repeat=roles):  # a peak may serve two roles (overlapping hands)
        if len(set(pick)) < min(n, roles):  # every peak must be used when there are enough roles
            continue
        (a_h, l_h), (a_m, l_m) = hands[pick[0]], hands[pick[1]]
        a_s = hands[pick[2]][0] if second else None
        t, r_h, r_m = _time_from(a_h, a_m, a_s)
        if tip_sigma is None:
            s_h, s_m = sigma_h, sigma_m
        else:  # r_h: the hour hand against the minutes; r_m: the minute hand against the seconds
            s_h = max(0.5, math.degrees(math.atan2(tip_sigma, l_h)))
            s_m = max(0.5, math.degrees(math.atan2(tip_sigma, l_m)))
        cost = (r_h / s_h) ** 2 + (r_m / s_m) ** 2
        if length_weight:  # the hour hand is not longer than the minute hand, the second hand not shorter
            cost += length_weight * 10.0 * max(0.0, math.log(l_h / l_m))
            if second:
                cost += length_weight * 10.0 * max(0.0, math.log(l_m / hands[pick[2]][1]))
        if t not in best or cost < best[t]:
            best[t] = cost
    ranked = sorted(best.items(), key=lambda kv: kv[1])
    t, c = ranked[0]
    # the margin against the best reading that is another time (more than a minute away), not a second off
    others = [cost for other, cost in ranked[1:] if minutes_apart(other, t) > 1]
    margin = others[0] - c if others else float("inf")
    return t, c, margin


def minutes_apart(a, b) -> int:
    """How many minutes apart two readings (h, m, s) are on a 12-hour dial."""
    return abs(((a[0] * 60 + a[1]) - (b[0] * 60 + b[1]) + 360) % 720 - 360)


# ---------------------------------------------------------------- a frontal view of a tilted dial

MARKS = {12: 0.0, 3: 90.0, 6: 180.0, 9: 270.0}  # the hour marks used for the view, by their angle


def dial_points(radius: float = 1.0) -> np.ndarray:
    """The centre and the 12, 3, 6 and 9 marks of a frontal dial of this radius, centred on (0, 0), y down."""
    pts = [(0.0, 0.0)] + [(radius * math.sin(math.radians(a)), -radius * math.cos(math.radians(a))) for a in MARKS.values()]
    return np.array(pts)


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The plane-to-plane map taking src points to dst points (direct linear transform, least squares, >= 4 points)."""
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=float))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def apply(h: np.ndarray, pts) -> np.ndarray:
    p = np.c_[np.asarray(pts, dtype=float), np.ones(len(pts))] @ h.T
    return p[:, :2] / p[:, 2:3]


def frontal(center, marks: dict[int, tuple[float, float]]):
    """The map from the photo to a frontal unit dial, from the centre and the 12/3/6/9 marks seen (at least 3 marks),
    and its residual: the mean distance, in units of the dial radius, between the marks mapped back and where a
    frontal dial puts them (0 for a perfect fit; with 5 points for 8 unknowns it is not forced to 0)."""
    keys = [k for k in (12, 3, 6, 9) if k in marks]
    ref = dial_points()
    src = np.array([center] + [marks[k] for k in keys], dtype=float)
    dst = np.array([ref[0]] + [ref[1 + (12, 3, 6, 9).index(k)] for k in keys])
    h = homography(src, dst)
    residual = float(np.mean(np.linalg.norm(apply(h, src) - dst, axis=1)))
    return h, residual


BINS = 360  # the clock head's rays, one a degree (clock_heads.PolarHead)


def peaks(logits: np.ndarray, lengths: np.ndarray, threshold: float = 0.3, window: int = 6, top: int = 4):
    """The hands found: [(angle deg, length, angular spread deg)] from one image's rays, strongest first. A peak is a
    local maximum of the probability within +-window degrees above the threshold; its angle is the probability-
    weighted circular mean over +-3 degrees, its spread the weighted standard deviation there."""
    p = 1 / (1 + np.exp(-logits))
    out = []
    for i in np.argsort(-p):
        if p[i] < threshold or len(out) >= top:
            break
        near = [(i + k) % BINS for k in range(-window, window + 1)]
        if p[i] < p[near].max() or any(abs(((i - j) + 180) % 360 - 180) <= window for j, _, _, _ in out):
            continue
        ks = np.arange(-3, 4)
        w = p[(i + ks) % BINS]
        mean = float((w * ks).sum() / w.sum())
        spread = float(np.sqrt((w * (ks - mean) ** 2).sum() / w.sum()))
        out.append((i, (i + mean) % 360, float(lengths[i]), max(spread, 0.5)))
    return [(a, length, s) for _, a, length, s in out]


# The dial's own numerals as orientation (finding v1.4-6): RapidOCR's tokens read as 1..12, Arabic or Roman.
ROMAN = {"I": 1, "II": 2, "III": 3, "IIII": 4, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12}


def numeral(text: str) -> int | None:
    t = text.strip().upper().replace(" ", "")
    if re.fullmatch(r"\d{1,2}", t) and 1 <= int(t) <= 12:
        return int(t)
    return ROMAN.get(t)


def orientation(center, nums: list[tuple[int, np.ndarray]]):
    """The turn (degrees) most numerals agree with, its inliers, and a photo -> frontal map from the tilt when it fits."""
    if not nums:
        return None, [], None
    offs = [(k, p, wrap(hand_angle(center, p) - 30 * k)) for k, p in nums]
    best = max(offs, key=lambda o: sum(abs(wrap(o[2] - q[2])) <= 12 for q in offs))
    inl = [(k, p, o) for k, p, o in offs if abs(wrap(o - best[2])) <= 12]
    if len({k for k, _, _ in inl}) < 2:
        return None, inl, None
    turn = math.degrees(math.atan2(np.mean([math.sin(math.radians(o)) for *_, o in inl]), np.mean([math.cos(math.radians(o)) for *_, o in inl])))
    fmap = None
    by_k = {}
    for k, p, _ in inl:
        by_k.setdefault(k, p)
    if len(by_k) >= 4:
        src = np.array([center] + [p for p in by_k.values()], float)
        dst = np.array([[0.0, 0.0]] + [[math.sin(math.radians(30 * k)), -math.cos(math.radians(30 * k))] for k in by_k], float)
        h = homography(src, dst)
        back = apply(h, src)
        err = np.median([abs(wrap(hand_angle(back[0], q) - 30 * k)) for q, k in zip(back[1:], by_k)])
        fmap = h if err <= 6 else None
    return turn, inl, fmap
