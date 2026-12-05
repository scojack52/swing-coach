import numpy as np

from swingcoach.geometry import Joint
from swingcoach.overlay import draw_overlay


def test_overlay_draws_on_a_copy_of_the_frame():
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    landmarks = np.zeros((33, 3), dtype=float)
    landmarks[:, 2] = 1
    landmarks[Joint.NOSE, :2] = (0.5, 0.2)
    landmarks[Joint.LEFT_SHOULDER, :2] = (0.4, 0.35)
    landmarks[Joint.RIGHT_SHOULDER, :2] = (0.6, 0.35)
    landmarks[Joint.LEFT_HIP, :2] = (0.42, 0.6)
    landmarks[Joint.RIGHT_HIP, :2] = (0.58, 0.6)
    landmarks[Joint.LEFT_WRIST, :2] = (0.7, 0.4)
    landmarks[Joint.RIGHT_WRIST, :2] = (0.74, 0.42)
    drawn = draw_overlay(
        frame,
        landmarks,
        phase="Contact",
        callouts=["Stride: 0.70  In range"],
        guides={
            "kind": "head",
            "setup_nose": np.array([160.0, 36.0]),
            "current_nose": np.array([168.0, 40.0]),
            "radius_px": 28,
        },
        handedness="right",
    )
    assert drawn.shape == frame.shape
    assert not np.array_equal(drawn, frame)
    assert np.array_equal(frame, np.zeros_like(frame))
