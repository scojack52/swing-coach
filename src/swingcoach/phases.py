"""Find load, stride, contact, and finish from the hands and the front foot.

The rules are deliberate and a little blunt, so a test can hold them still:

- Contact is the frame where the hands travel farthest in a single frame.
- The swing direction is whichever way the hands moved from the stance to that frame.
- Load is the frame before contact where the hands are furthest back against that direction.
- Stride is the landing of the front foot: the low point after a real leg lift, or,
  if the foot never lifted, the frame of the longest step toward the pitcher.
- Finish is the first moment after contact where the hands have clearly slowed down.

Hip and shoulder "open" frames come from apparent width. A side view changes
that width as the body turns. A front view often does not, and then the timing
is left unknown instead of invented.
"""

from __future__ import annotations

import numpy as np

from swingcoach.errors import PoseError
from swingcoach.geometry import (
    Joint,
    dist,
    midpoint,
    nanmedian,
    series_speed,
)
from swingcoach.models import Phases


def detect_phases(
    points_px: np.ndarray,
    fps: float,
    handedness: str,
    torso_px: float,
) -> Phases:
    frame_count = len(points_px)
    if frame_count < 8:
        raise PoseError("The clip is too short. Film the stance through the finish.")

    wrists = midpoint(points_px[:, Joint.LEFT_WRIST], points_px[:, Joint.RIGHT_WRIST])
    speed = series_speed(wrists)
    if not np.any(np.isfinite(speed[1:])):
        raise PoseError("The hands were not visible enough to find contact.")

    contact = int(np.nanargmax(speed))
    setup_n = max(3, int(round(0.10 * frame_count)))
    setup_n = min(setup_n, max(1, contact))

    setup_x = float(nanmedian(wrists[:setup_n, 0]))
    contact_x = float(wrists[contact, 0])
    travel = contact_x - setup_x
    if not np.isfinite(travel) or abs(travel) < 1.0:
        swing_sign = 1.0
    else:
        swing_sign = 1.0 if travel > 0 else -1.0

    rearward = -swing_sign * (wrists[: contact + 1, 0] - setup_x)
    load = int(np.nanargmax(rearward)) if np.any(np.isfinite(rearward)) else 0

    lead = Joint.LEFT_ANKLE if handedness == "right" else Joint.RIGHT_ANKLE
    stride = _foot_plant(points_px[:, lead], contact, setup_n, swing_sign, torso_px)
    finish = _finish_frame(speed, contact)

    hip_width = _width(points_px[:, Joint.LEFT_HIP], points_px[:, Joint.RIGHT_HIP])
    shoulder_width = _width(points_px[:, Joint.LEFT_SHOULDER], points_px[:, Joint.RIGHT_SHOULDER])

    return Phases(
        load=load,
        stride=stride,
        contact=contact,
        finish=finish,
        hip_open=_first_open(hip_width),
        shoulder_open=_first_open(shoulder_width),
        swing_sign=swing_sign,
        setup_n=setup_n,
    )


def hip_lead_ms(phases: Phases, fps: float) -> float | None:
    if phases.hip_open is None or phases.shoulder_open is None or fps <= 0:
        return None
    return (phases.shoulder_open - phases.hip_open) / fps * 1000.0


def separation_index(points_px: np.ndarray, load: int, contact: int) -> float | None:
    """Peak amount the hips are more open than the shoulders, before contact.

    Each width is divided by its own 95th percentile, so a value of 0.2 means
    the hips had opened about 20 percent more of their full turn than the
    shoulders had. The sign is hips minus shoulders.
    """
    hip_width = _width(points_px[:, Joint.LEFT_HIP], points_px[:, Joint.RIGHT_HIP])
    shoulder_width = _width(points_px[:, Joint.LEFT_SHOULDER], points_px[:, Joint.RIGHT_SHOULDER])
    if not _width_is_usable(hip_width) or not _width_is_usable(shoulder_width):
        return None
    hip_scale = float(np.nanpercentile(hip_width, 95))
    shoulder_scale = float(np.nanpercentile(shoulder_width, 95))
    if hip_scale < 1e-3 or shoulder_scale < 1e-3:
        return None
    gap = hip_width / hip_scale - shoulder_width / shoulder_scale
    window = gap[load : contact + 1]
    if not np.any(np.isfinite(window)):
        return None
    return float(np.nanmax(window))


def _foot_plant(
    ankle_px: np.ndarray,
    contact: int,
    setup_n: int,
    swing_sign: float,
    torso_px: float,
) -> int:
    pre = ankle_px[: contact + 1]
    ys = pre[:, 1]
    xs = pre[:, 0]
    if not np.any(np.isfinite(ys)):
        return 0
    setup_y = float(nanmedian(ys[: max(1, setup_n)]))
    setup_x = float(nanmedian(xs[: max(1, setup_n)]))
    lift = int(np.nanargmin(ys))
    rise = 0.0
    if np.isfinite(setup_y) and np.isfinite(ys[lift]):
        rise = float(setup_y - ys[lift])
    # A real leg lift clears the ground by a visible fraction of the torso.
    # Jitter of a few pixels should not count as a stride.
    if rise >= 0.08 * torso_px:
        after = ys[lift:]
        return lift + int(np.nanargmax(after))
    along = swing_sign * (xs - setup_x)
    if not np.any(np.isfinite(along)):
        return 0
    return int(np.nanargmax(along))


def _finish_frame(speed: np.ndarray, contact: int) -> int:
    """First frame after contact where the hands stay under 35% of peak speed."""
    last = len(speed) - 1
    peak = speed[contact]
    if not np.isfinite(peak) or peak <= 1e-6 or contact >= last:
        return last
    threshold = 0.35 * float(peak)
    for index in range(contact + 1, max(contact + 1, last - 1)):
        window = speed[index : index + 3]
        if len(window) == 3 and np.all(np.isfinite(window)) and bool(np.all(window < threshold)):
            return index
    for index in range(contact + 1, len(speed)):
        if np.isfinite(speed[index]) and speed[index] < threshold:
            return index
    return last


def _width(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    widths = np.full(len(left), np.nan, dtype=float)
    for index in range(len(left)):
        widths[index] = dist(left[index], right[index])
    return widths


def _width_is_usable(widths: np.ndarray) -> bool:
    finite = widths[np.isfinite(widths)]
    if len(finite) < 5:
        return False
    low = float(np.percentile(finite, 10))
    high = float(np.percentile(finite, 90))
    median = float(np.median(finite))
    if median < 1.0:
        return False
    return (high - low) / median >= 0.12


def _first_open(widths: np.ndarray) -> int | None:
    """First frame where width has covered 65% of the trip from narrow to open."""
    if not _width_is_usable(widths):
        return None
    finite = widths[np.isfinite(widths)]
    low = float(np.percentile(finite, 10))
    high = float(np.percentile(finite, 90))
    level = low + 0.65 * (high - low)
    for index, value in enumerate(widths):
        if np.isfinite(value) and value >= level:
            return index
    return None
