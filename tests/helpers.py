"""Build a small, square pose clip whose phases are obvious."""

from __future__ import annotations

import numpy as np

from swingcoach.geometry import Joint
from swingcoach.models import PoseSequence


def crafted_swing(handedness: str = "right") -> PoseSequence:
    """40 frames at 100x100. Contact is a single fast hand step at frame 20.

    The front foot lifts and lands at frame 10, one torso-length from where it
    started. Shoulders open later than the hips. The rear elbow at the load
    is a right angle.
    """
    frames = 40
    landmarks = np.zeros((frames, 33, 3), dtype=float)
    landmarks[:, :, 2] = 1.0

    def put(joint: int, x: np.ndarray | float, y: np.ndarray | float) -> None:
        landmarks[:, joint, 0] = np.asarray(x, dtype=float) / 100.0
        landmarks[:, joint, 1] = np.asarray(y, dtype=float) / 100.0

    put(Joint.NOSE, 50, 15)
    shoulders_left = np.full(frames, 40.0)
    shoulders_right = np.full(frames, 60.0)
    shoulders_left[16:] = 30
    shoulders_right[16:] = 70
    put(Joint.LEFT_SHOULDER, shoulders_left, 30)
    put(Joint.RIGHT_SHOULDER, shoulders_right, 30)
    put(Joint.LEFT_ELBOW, 38, 48)
    # Right angle at the rear elbow: shoulder above it, wrist straight out to the side.
    put(Joint.RIGHT_ELBOW, 60, 40)

    mid_x = np.zeros(frames)
    mid_x[0:9] = np.linspace(50, 38, 9)
    mid_x[8:20] = np.linspace(38, 50, 12)
    mid_x[20] = 90
    mid_x[21:] = np.linspace(92, 100, frames - 21)
    put(Joint.LEFT_WRIST, mid_x - 2, 40)
    put(Joint.RIGHT_WRIST, mid_x + 2, 40)

    hips_left = np.full(frames, 42.0)
    hips_right = np.full(frames, 58.0)
    hips_left[10:] = 30
    hips_right[10:] = 70
    put(Joint.LEFT_HIP, hips_left, 70)
    put(Joint.RIGHT_HIP, hips_right, 70)
    put(Joint.LEFT_KNEE, 40, 85)
    put(Joint.RIGHT_KNEE, 60, 85)

    lead_x = np.full(frames, 38.0)
    lead_y = np.full(frames, 95.0)
    lead_y[5:10] = [80, 70, 78, 88, 94]
    lead_x[10:] = 78
    if handedness == "right":
        put(Joint.LEFT_ANKLE, lead_x, lead_y)
        put(Joint.RIGHT_ANKLE, 62, 95)
    else:
        put(Joint.RIGHT_ANKLE, lead_x, lead_y)
        put(Joint.LEFT_ANKLE, 62, 95)

    return PoseSequence(
        landmarks=landmarks,
        fps=30.0,
        width=100,
        height=100,
        handedness=handedness,
        view="side",
        source="test",
    )
