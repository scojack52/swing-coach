"""Small geometry helpers for 2D pose landmarks.

Distances are computed in pixels. Normalized image coordinates are not a
square space on a phone video (a 16:9 frame stretches x), so a stride measured
in 0-1 units would lie about the width of the step.
"""

from __future__ import annotations

import math
from enum import IntEnum

import numpy as np

# Visibility below this is treated as "the joint was not really seen".
VIS_MIN = 0.35


class Joint(IntEnum):
    """MediaPipe Pose landmark index. The names match the pose landmarker."""

    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32


# Left/right pairs used when mirroring a right-handed synthetic swing.
BODY_PAIRS: tuple[tuple[int, int], ...] = (
    (Joint.LEFT_EYE_INNER, Joint.RIGHT_EYE_INNER),
    (Joint.LEFT_EYE, Joint.RIGHT_EYE),
    (Joint.LEFT_EYE_OUTER, Joint.RIGHT_EYE_OUTER),
    (Joint.LEFT_EAR, Joint.RIGHT_EAR),
    (Joint.MOUTH_LEFT, Joint.MOUTH_RIGHT),
    (Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER),
    (Joint.LEFT_ELBOW, Joint.RIGHT_ELBOW),
    (Joint.LEFT_WRIST, Joint.RIGHT_WRIST),
    (Joint.LEFT_PINKY, Joint.RIGHT_PINKY),
    (Joint.LEFT_INDEX, Joint.RIGHT_INDEX),
    (Joint.LEFT_THUMB, Joint.RIGHT_THUMB),
    (Joint.LEFT_HIP, Joint.RIGHT_HIP),
    (Joint.LEFT_KNEE, Joint.RIGHT_KNEE),
    (Joint.LEFT_ANKLE, Joint.RIGHT_ANKLE),
    (Joint.LEFT_HEEL, Joint.RIGHT_HEEL),
    (Joint.LEFT_FOOT_INDEX, Joint.RIGHT_FOOT_INDEX),
)


def smooth_landmarks(landmarks: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average on x and y. Low-visibility samples are ignored.

    ``window`` of 1 returns a copy. Even windows are bumped up by one so the
    average stays centered on the frame it labels.
    """
    out = landmarks.astype(float, copy=True)
    if window <= 1:
        return out
    if window % 2 == 0:
        window += 1
    frames, joints, _ = out.shape
    for joint in range(joints):
        vis = out[:, joint, 2]
        xs = out[:, joint, 0].copy()
        ys = out[:, joint, 1].copy()
        hidden = vis < VIS_MIN
        xs[hidden] = np.nan
        ys[hidden] = np.nan
        xs = fill_small_gaps(xs, max_gap=4)
        ys = fill_small_gaps(ys, max_gap=4)
        out[:, joint, 0] = moving_average(xs, window)
        out[:, joint, 1] = moving_average(ys, window)
    bad = ~np.isfinite(out[:, :, 0]) | ~np.isfinite(out[:, :, 1])
    out[bad, 2] = 0.0
    return out


def fill_small_gaps(values: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear-fill NaN runs shorter than or equal to ``max_gap``."""
    filled = values.astype(float, copy=True)
    n = len(filled)
    index = 0
    while index < n:
        if np.isfinite(filled[index]):
            index += 1
            continue
        start = index
        while index < n and not np.isfinite(filled[index]):
            index += 1
        end = index
        gap = end - start
        left = start - 1
        right = end
        if (
            gap <= max_gap
            and left >= 0
            and right < n
            and np.isfinite(filled[left])
            and np.isfinite(filled[right])
        ):
            filled[start:end] = np.linspace(filled[left], filled[right], gap + 2)[1:-1]
    return filled


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """NaN-aware centered average. Empty windows stay NaN."""
    if window <= 1:
        return values.astype(float, copy=True)
    pad = window // 2
    source = values.astype(float, copy=False)
    averaged = np.empty(len(source), dtype=float)
    for index in range(len(source)):
        chunk = source[max(0, index - pad) : min(len(source), index + pad + 1)]
        finite = chunk[np.isfinite(chunk)]
        averaged[index] = float(finite.mean()) if len(finite) else np.nan
    return averaged


def pixel_points(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert normalized landmarks to pixel xy. Hidden joints become NaN.

    Returns an array of shape (frames, 33, 2).
    """
    points = landmarks[..., :2].astype(float, copy=True)
    points[..., 0] *= width
    points[..., 1] *= height
    visible = landmarks[..., 2] >= VIS_MIN
    finite = np.isfinite(points[..., 0]) & np.isfinite(points[..., 1])
    points[~(visible & finite)] = np.nan
    return points


def series_speed(points: np.ndarray) -> np.ndarray:
    """Per-frame travel of a single point. Frame 0 is 0."""
    speed = np.zeros(len(points), dtype=float)
    if len(points) < 2:
        return speed
    delta = np.diff(points, axis=0)
    speed[1:] = np.hypot(delta[:, 0], delta[:, 1])
    return speed


def midpoint(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Mean of two point tracks. One missing side still yields the other."""
    stacked = np.stack([np.asarray(left, dtype=float), np.asarray(right, dtype=float)], axis=0)
    count = np.sum(np.isfinite(stacked), axis=0)
    total = np.nansum(stacked, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
    return np.where(count > 0, mean, np.nan)


def dist(a: np.ndarray, b: np.ndarray) -> float:
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if not np.all(np.isfinite(delta)):
        return float("nan")
    return float(np.hypot(delta[0], delta[1]))


def point_line_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """Distance from a point to the infinite line through start and end."""
    origin = np.asarray(start, dtype=float)
    vector = np.asarray(end, dtype=float) - origin
    offset = np.asarray(point, dtype=float) - origin
    length = float(np.linalg.norm(vector))
    if length < 1e-6:
        return float(np.linalg.norm(offset))
    cross = vector[0] * offset[1] - vector[1] * offset[0]
    return float(abs(cross) / length)


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle at ``b`` in degrees. 180 is a straight line."""
    toward_a = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    toward_c = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    length_a = float(np.linalg.norm(toward_a))
    length_c = float(np.linalg.norm(toward_c))
    if length_a < 1e-6 or length_c < 1e-6:
        return float("nan")
    cosine = float(np.dot(toward_a, toward_c) / (length_a * length_c))
    cosine = min(1.0, max(-1.0, cosine))
    return math.degrees(math.acos(cosine))


def nanmedian(values: np.ndarray) -> np.ndarray | float:
    """Median of finite rows. Points with a NaN coordinate are dropped."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        finite = array[np.isfinite(array)]
        if len(finite) == 0:
            return float("nan")
        return float(np.median(finite))
    mask = np.all(np.isfinite(array), axis=1)
    finite = array[mask]
    if len(finite) == 0:
        return np.array([np.nan, np.nan], dtype=float)
    return np.median(finite, axis=0)
