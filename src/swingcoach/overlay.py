"""Draw the skeleton, the phase, and a simple comparison with the coaching bands.

The head circle is the usual limit on nose movement (0.22 of a torso) around
where the head started. A nose that stays inside it was quiet through contact.
The stride ticks mark the short end and the long end of the usual step. If the
front foot lands past the far tick, the stride is longer than the band.
"""

from __future__ import annotations

import cv2
import numpy as np

from swingcoach.geometry import VIS_MIN, Joint
from swingcoach.models import SwingMetrics

# BGR colors. The amber joints sit on top of a light bone so a phone video
# still reads in sunlight and on a dim screen.
_BONE = (232, 228, 220)
_JOINT = (46, 156, 214)
_LEAD = (110, 176, 126)
_INK = (32, 28, 24)
_CREAM = (236, 240, 244)
_STITCH = (64, 72, 186)
_TRAIL = (70, 150, 210)

_EDGES: tuple[tuple[int, int], ...] = (
    (Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER),
    (Joint.LEFT_SHOULDER, Joint.LEFT_ELBOW),
    (Joint.LEFT_ELBOW, Joint.LEFT_WRIST),
    (Joint.RIGHT_SHOULDER, Joint.RIGHT_ELBOW),
    (Joint.RIGHT_ELBOW, Joint.RIGHT_WRIST),
    (Joint.LEFT_SHOULDER, Joint.LEFT_HIP),
    (Joint.RIGHT_SHOULDER, Joint.RIGHT_HIP),
    (Joint.LEFT_HIP, Joint.RIGHT_HIP),
    (Joint.LEFT_HIP, Joint.LEFT_KNEE),
    (Joint.LEFT_KNEE, Joint.LEFT_ANKLE),
    (Joint.RIGHT_HIP, Joint.RIGHT_KNEE),
    (Joint.RIGHT_KNEE, Joint.RIGHT_ANKLE),
    (Joint.LEFT_ANKLE, Joint.LEFT_FOOT_INDEX),
    (Joint.RIGHT_ANKLE, Joint.RIGHT_FOOT_INDEX),
)

_LEAD_EDGES = {
    "right": {
        (Joint.LEFT_HIP, Joint.LEFT_KNEE),
        (Joint.LEFT_KNEE, Joint.LEFT_ANKLE),
        (Joint.LEFT_ANKLE, Joint.LEFT_FOOT_INDEX),
    },
    "left": {
        (Joint.RIGHT_HIP, Joint.RIGHT_KNEE),
        (Joint.RIGHT_KNEE, Joint.RIGHT_ANKLE),
        (Joint.RIGHT_ANKLE, Joint.RIGHT_FOOT_INDEX),
    },
}


def phase_label(frame_index: int, metrics: SwingMetrics) -> str:
    phases = metrics.phases
    # The still for a phase should wear that phase's name, even if the
    # ranges below would call the same frame something else.
    if frame_index == phases.contact:
        return "Contact"
    if frame_index == phases.finish:
        return "Finish"
    if frame_index == phases.stride:
        return "Stride"
    if frame_index == phases.load:
        return "Load"
    if frame_index < phases.load:
        return "Stance"
    if frame_index < phases.stride:
        return "Load"
    if frame_index < phases.contact:
        return "Swing"
    if frame_index < phases.finish:
        return "Through"
    return "Finish"


def callout_lines(metrics: SwingMetrics, limit: int = 3) -> list[str]:
    """Short lines for the stills. Out-of-range measurements come first."""
    ranked = sorted(
        metrics.assessments,
        key=lambda item: (item.status not in {"low", "high"}, item.label),
    )
    lines: list[str] = []
    for item in ranked:
        if item.value is None:
            continue
        lines.append(f"{item.short}: {item.display_value}  {item.status_label}")
        if len(lines) == limit:
            break
    return lines


def draw_overlay(
    frame_bgr: np.ndarray,
    landmarks: np.ndarray,
    *,
    phase: str | None = None,
    callouts: list[str] | None = None,
    guides: dict | None = None,
    wrist_trail: list[np.ndarray] | None = None,
    nose_trail: list[np.ndarray] | None = None,
    handedness: str = "right",
) -> np.ndarray:
    """Return a copy of ``frame_bgr`` with the skeleton drawn on it.

    ``landmarks`` is one frame, shape (33, 3), normalized x, y, visibility.
    Guide coordinates are in pixels.
    """
    image = frame_bgr.copy()
    height, width = image.shape[:2]
    _draw_trail(image, nose_trail, (170, 170, 170))
    _draw_trail(image, wrist_trail, _TRAIL)
    if guides:
        _draw_guides(image, guides)
    _draw_skeleton(image, landmarks, width, height, handedness)
    if phase:
        _draw_pill(image, phase)
    if callouts:
        _draw_panel(image, callouts)
    return image


def _draw_skeleton(
    image: np.ndarray,
    landmarks: np.ndarray,
    width: int,
    height: int,
    handedness: str,
) -> None:
    thickness = max(2, width // 280)
    lead = _LEAD_EDGES.get(handedness, set())

    def pixel(index: int) -> tuple[int, int] | None:
        if index >= len(landmarks):
            return None
        x, y, visibility = landmarks[index]
        if visibility < VIS_MIN or not np.isfinite(x) or not np.isfinite(y):
            return None
        return int(round(float(x) * width)), int(round(float(y) * height))

    for start, end in _EDGES:
        a = pixel(start)
        b = pixel(end)
        if a is None or b is None:
            continue
        color = _LEAD if (start, end) in lead else _BONE
        cv2.line(image, a, b, color, thickness, cv2.LINE_AA)
    nose = pixel(Joint.NOSE)
    left = pixel(Joint.LEFT_SHOULDER)
    right = pixel(Joint.RIGHT_SHOULDER)
    if nose is not None and left is not None and right is not None:
        neck = ((left[0] + right[0]) // 2, (left[1] + right[1]) // 2)
        cv2.line(image, nose, neck, _BONE, thickness, cv2.LINE_AA)
    for index in (
        Joint.NOSE,
        Joint.LEFT_SHOULDER,
        Joint.RIGHT_SHOULDER,
        Joint.LEFT_ELBOW,
        Joint.RIGHT_ELBOW,
        Joint.LEFT_WRIST,
        Joint.RIGHT_WRIST,
        Joint.LEFT_HIP,
        Joint.RIGHT_HIP,
        Joint.LEFT_KNEE,
        Joint.RIGHT_KNEE,
        Joint.LEFT_ANKLE,
        Joint.RIGHT_ANKLE,
    ):
        point = pixel(index)
        if point is not None:
            cv2.circle(image, point, thickness + 2, _JOINT, -1, cv2.LINE_AA)


def _draw_trail(
    image: np.ndarray, trail: list[np.ndarray] | None, color: tuple[int, int, int]
) -> None:
    if not trail or len(trail) < 2:
        return
    pts = np.array([[int(round(p[0])), int(round(p[1]))] for p in trail], dtype=np.int32)
    cv2.polylines(image, [pts], False, color, 2, cv2.LINE_AA)


def _draw_guides(image: np.ndarray, guides: dict) -> None:
    kind = guides.get("kind")
    if kind == "head":
        center = guides.get("setup_nose")
        radius = guides.get("radius_px")
        current = guides.get("current_nose")
        if center is not None and radius:
            cv2.circle(
                image,
                _ipt(center),
                max(4, int(round(radius))),
                _STITCH,
                2,
                cv2.LINE_AA,
            )
        if current is not None:
            cv2.circle(image, _ipt(current), 4, _JOINT, -1, cv2.LINE_AA)
    if kind == "stride":
        setup = guides.get("setup_ankle")
        plant = guides.get("plant_ankle")
        if setup is None or plant is None:
            return
        _stride_guide(image, np.asarray(setup, float), np.asarray(plant, float), guides)


def _stride_guide(image: np.ndarray, setup: np.ndarray, plant: np.ndarray, guides: dict) -> None:
    delta = plant - setup
    length = float(np.linalg.norm(delta))
    if length < 5:
        return
    unit = delta / length
    perpendicular = np.array([-unit[1], unit[0]])
    cv2.arrowedLine(image, _ipt(setup), _ipt(plant), _STITCH, 2, cv2.LINE_AA, tipLength=0.18)
    for key in ("short_px", "usual_px"):
        mark = guides.get(key)
        if not mark:
            continue
        center = setup + unit * float(mark)
        start = center - perpendicular * 9
        end = center + perpendicular * 9
        cv2.line(image, _ipt(start), _ipt(end), _INK, 2, cv2.LINE_AA)
    usual = guides.get("usual_px")
    if usual:
        label_at = setup + unit * float(usual) + perpendicular * 14
        cv2.putText(
            image,
            "usual",
            _ipt(label_at),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            _INK,
            1,
            cv2.LINE_AA,
        )


def _draw_pill(image: np.ndarray, text: str) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (text_width, text_height), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(image, (12, 12), (24 + text_width, 22 + text_height), _INK, -1)
    cv2.putText(image, text, (18, 16 + text_height), font, scale, _CREAM, thickness, cv2.LINE_AA)


def _draw_panel(image: np.ndarray, lines: list[str]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1
    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    width = max(size[0] for size in sizes) + 20
    line_height = max(size[1] for size in sizes) + 8
    height = line_height * len(lines) + 12
    x = 12
    y = image.shape[0] - height - 12
    cv2.rectangle(image, (x, y), (x + width, y + height), _CREAM, -1)
    cv2.rectangle(image, (x, y), (x + width, y + height), _INK, 1)
    for index, line in enumerate(lines):
        baseline = y + 8 + line_height * (index + 1) - 6
        cv2.putText(image, line, (x + 10, baseline), font, scale, _INK, thickness, cv2.LINE_AA)


def _ipt(point: np.ndarray) -> tuple[int, int]:
    return int(round(float(point[0]))), int(round(float(point[1])))
