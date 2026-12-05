"""Turn a pose sequence into a handful of swing measurements.

The torso (mid-shoulders to mid-hips, in pixels) is the ruler. A stride of
1.0 means the front foot traveled about one torso length. That cancels out
how far the phone was from the hitter, as long as the whole body is in frame.

Head movement is measured from the stance through contact, not through the
finish. A hitter is allowed to look up after the ball is gone. The question
is whether the head was quiet while they were seeing the ball.
"""

from __future__ import annotations

import math

import numpy as np

from swingcoach.errors import PoseError
from swingcoach.geometry import (
    Joint,
    angle_at,
    midpoint,
    nanmedian,
    pixel_points,
    point_line_distance,
    series_speed,
    smooth_landmarks,
)
from swingcoach.ideal import assess, catalog_keys
from swingcoach.models import PoseSequence, SwingMetrics
from swingcoach.phases import detect_phases, hip_lead_ms, separation_index


def measure(sequence: PoseSequence, smooth_window: int = 5) -> SwingMetrics:
    landmarks = np.asarray(sequence.landmarks, dtype=float)
    if landmarks.ndim != 3 or landmarks.shape[1:] != (33, 3):
        raise PoseError("The pose data was not in the expected shape.")
    if len(landmarks) < 8:
        raise PoseError("The clip is too short. Film the stance through the finish.")

    coverage = _pose_coverage(landmarks)
    if coverage <= 0:
        raise PoseError(
            "No batter was found. Keep one hitter in frame, helmet to back foot, "
            "with enough light to see the body."
        )

    smoothed = smooth_landmarks(landmarks, smooth_window)
    points = pixel_points(smoothed, sequence.width, sequence.height)
    torso = _median_torso(points)
    phases = detect_phases(points, sequence.fps, sequence.handedness, torso)

    stride = _stride_ratio(points, sequence.handedness, phases.setup_n, phases.stride, torso)
    separation = separation_index(points, phases.load, phases.contact)
    lead_ms = hip_lead_ms(phases, sequence.fps)
    head = _head_motion(
        points[:, Joint.NOSE], phases.setup_n, phases.contact, torso, phases.swing_sign
    )
    attack = _attack_angle(
        midpoint(points[:, Joint.LEFT_WRIST], points[:, Joint.RIGHT_WRIST]),
        phases.load,
        phases.contact,
        phases.swing_sign,
    )
    elbow = _back_elbow(points, phases.load, sequence.handedness)
    hands = _hand_distance(points, phases.stride, phases.contact, torso)
    hand_speed = _peak_hand_speed(points, phases.contact, torso, sequence.fps)

    values: dict[str, float | None] = {
        "stride_ratio": _clean(stride),
        "separation_index": _clean(separation),
        "hip_lead_ms": _clean(lead_ms),
        "head_drift_ratio": _clean(head["drift"]),
        "attack_angle_deg": _clean(attack),
        "back_elbow_deg": _clean(elbow),
        "hand_distance_ratio": _clean(hands),
    }
    direction = str(head["direction"])
    assessments = [
        assess(key, values[key], direction=direction) for key in catalog_keys() if key in values
    ]

    sequence_ok = phases.load <= phases.stride <= phases.contact <= phases.finish
    notes = _notes(
        coverage=coverage,
        sequence_ok=sequence_ok,
        contact=phases.contact,
        frame_count=len(points),
        separation=separation,
        lead_ms=lead_ms,
        view=sequence.view,
    )

    return SwingMetrics(
        handedness=sequence.handedness,
        view=sequence.view,
        fps=sequence.fps,
        frame_count=len(points),
        width=sequence.width,
        height=sequence.height,
        torso_px=torso,
        pose_coverage=coverage,
        phases=phases,
        values=values,
        extra={
            "head_direction": direction,
            "head_along_ratio": _clean(head["along"]),
            "head_drop_ratio": _clean(head["drop"]),
            "peak_hand_speed_torsos_per_s": _clean(hand_speed),
            "swing_sign": phases.swing_sign,
        },
        notes=notes,
        assessments=assessments,
        sequence_ok=sequence_ok,
    )


def _pose_coverage(landmarks: np.ndarray) -> float:
    joints = [
        Joint.LEFT_SHOULDER,
        Joint.RIGHT_SHOULDER,
        Joint.LEFT_HIP,
        Joint.RIGHT_HIP,
    ]
    visible = np.all(landmarks[:, joints, 2] >= 0.35, axis=1)
    return float(np.mean(visible))


def _median_torso(points: np.ndarray) -> float:
    shoulders = midpoint(points[:, Joint.LEFT_SHOULDER], points[:, Joint.RIGHT_SHOULDER])
    hips = midpoint(points[:, Joint.LEFT_HIP], points[:, Joint.RIGHT_HIP])
    lengths = np.hypot(shoulders[:, 0] - hips[:, 0], shoulders[:, 1] - hips[:, 1])
    finite = lengths[np.isfinite(lengths)]
    if len(finite) < 3:
        raise PoseError(
            "The shoulders and hips were not visible enough to measure the swing. "
            "Film from the open side with the whole body in frame."
        )
    torso = float(np.median(finite))
    if torso < 20:
        raise PoseError(
            "Step closer, or crop less. The hitter is too small in the frame to measure."
        )
    return torso


def _stride_ratio(
    points: np.ndarray,
    handedness: str,
    setup_n: int,
    plant: int,
    torso: float,
) -> float:
    lead = Joint.LEFT_ANKLE if handedness == "right" else Joint.RIGHT_ANKLE
    ankle = points[:, lead]
    setup = np.asarray(nanmedian(ankle[:setup_n]), dtype=float)
    landed = ankle[plant]
    if not np.all(np.isfinite(setup)) or not np.all(np.isfinite(landed)) or torso <= 0:
        return float("nan")
    return float(np.hypot(*(landed - setup)) / torso)


def _head_motion(
    nose: np.ndarray,
    setup_n: int,
    contact: int,
    torso: float,
    swing_sign: float,
) -> dict[str, float | str | None]:
    empty: dict[str, float | str | None] = {
        "drift": None,
        "direction": "unclear",
        "along": None,
        "drop": None,
    }
    setup = np.asarray(nanmedian(nose[:setup_n]), dtype=float)
    if not np.all(np.isfinite(setup)) or torso <= 0:
        return empty
    window = nose[: contact + 1]
    delta = window - setup
    distance = np.hypot(delta[:, 0], delta[:, 1])
    if not np.any(np.isfinite(distance)):
        return empty
    peak = int(np.nanargmax(distance))
    drift = float(distance[peak] / torso)
    along = float(swing_sign * delta[peak, 0] / torso)
    drop = float(delta[peak, 1] / torso)
    return {
        "drift": drift,
        "direction": _head_direction(drift, along, drop),
        "along": along,
        "drop": drop,
    }


def _head_direction(drift: float, along: float, drop: float) -> str:
    if drift < 0.05:
        return "steady"
    if abs(drop) >= abs(along):
        return "down" if drop > 0 else "up"
    if along > 0:
        return "toward the pitcher"
    return "back toward the catcher"


def _attack_angle(wrist: np.ndarray, load: int, contact: int, swing_sign: float) -> float:
    if contact < 2:
        return float("nan")
    start = max(load, contact - 5)
    if contact - start < 2:
        start = max(0, contact - 2)
    origin = wrist[start]
    landed = wrist[contact]
    if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(landed)):
        return float("nan")
    forward = float(swing_sign * (landed[0] - origin[0]))
    upward = float(-(landed[1] - origin[1]))
    # Less than a pixel of forward travel is not a path.
    if forward <= 1.0:
        return float("nan")
    return math.degrees(math.atan2(upward, forward))


def _back_elbow(points: np.ndarray, load: int, handedness: str) -> float:
    if handedness == "right":
        shoulder = points[load, Joint.RIGHT_SHOULDER]
        elbow = points[load, Joint.RIGHT_ELBOW]
        wrist = points[load, Joint.RIGHT_WRIST]
    else:
        shoulder = points[load, Joint.LEFT_SHOULDER]
        elbow = points[load, Joint.LEFT_ELBOW]
        wrist = points[load, Joint.LEFT_WRIST]
    if not np.all(np.isfinite(np.concatenate([shoulder, elbow, wrist]))):
        return float("nan")
    return angle_at(shoulder, elbow, wrist)


def _hand_distance(points: np.ndarray, stride_frame: int, contact: int, torso: float) -> float:
    slot = int(round((stride_frame + contact) / 2))
    slot = min(max(slot, 0), len(points) - 1)
    shoulders = midpoint(points[slot, Joint.LEFT_SHOULDER], points[slot, Joint.RIGHT_SHOULDER])
    hips = midpoint(points[slot, Joint.LEFT_HIP], points[slot, Joint.RIGHT_HIP])
    wrists = midpoint(points[slot, Joint.LEFT_WRIST], points[slot, Joint.RIGHT_WRIST])
    pieces = np.concatenate([shoulders, hips, wrists])
    if not np.all(np.isfinite(pieces)) or torso <= 0:
        return float("nan")
    return point_line_distance(wrists, shoulders, hips) / torso


def _peak_hand_speed(points: np.ndarray, contact: int, torso: float, fps: float) -> float:
    wrists = midpoint(points[:, Joint.LEFT_WRIST], points[:, Joint.RIGHT_WRIST])
    speed = series_speed(wrists)
    step = speed[contact]
    if not np.isfinite(step) or torso <= 0 or fps <= 0:
        return float("nan")
    return float(step / torso * fps)


def _clean(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), 3)


def _notes(
    *,
    coverage: float,
    sequence_ok: bool,
    contact: int,
    frame_count: int,
    separation: float | None,
    lead_ms: float | None,
    view: str,
) -> list[str]:
    notes: list[str] = []
    if coverage < 0.75:
        notes.append(
            "The body dropped out of view in part of the clip. Treat the numbers as a rough look."
        )
    if not sequence_ok:
        notes.append(
            "The phases came out of order. A clearer side view, with the whole swing in frame, "
            "reads more cleanly."
        )
    if contact >= frame_count - 2:
        notes.append(
            "The clip ends around contact. Hold the finish for a moment so that phase is on camera."
        )
    if separation is None and lead_ms is None:
        notes.append(
            "This angle did not show the hips and shoulders turning open. For a right-handed "
            "hitter, film from the first-base side. For a left-handed hitter, film from the third-base side."
        )
    if view == "front":
        notes.append(
            "A front view is a weaker read on stride direction and on who opens first. "
            "The open side is the better coaching angle."
        )
    return notes
