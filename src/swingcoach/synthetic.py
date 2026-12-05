"""A drawn swing with known landmarks, so the demo needs no footage of a child.

The figure is a diagram, not a person. Landmarks are the source of truth for
the measurements. The picture is only there so the overlay has something to
sit on. A right-handed hitter is built facing +x (the pitcher is to the right).
A left-handed hitter is that same swing mirrored.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from swingcoach.errors import SwingCoachError
from swingcoach.geometry import BODY_PAIRS, Joint
from swingcoach.models import PoseSequence

REFERENCE_WIDTH = 640
REFERENCE_HEIGHT = 360
FRAME_COUNT = 60
DEMO_FPS = 30.0

_POINT_FIELDS = ("nose", "l_sh", "r_sh", "l_wr", "r_wr", "l_hip", "r_hip", "l_ank", "r_ank")


def make_demo(
    pattern: str = "steady",
    handedness: str = "right",
    *,
    width: int = REFERENCE_WIDTH,
    height: int = REFERENCE_HEIGHT,
    fps: float = DEMO_FPS,
) -> tuple[PoseSequence, list[np.ndarray]]:
    """Return a pose sequence and the diagram frames that match it."""
    if pattern not in {"steady", "lunging"}:
        raise SwingCoachError("Demo pattern must be 'steady' or 'lunging'.")
    if handedness not in {"right", "left"}:
        raise SwingCoachError("Handedness must be 'right' or 'left'.")
    if width < 64 or height < 64:
        raise SwingCoachError("Demo frames need to be at least 64 pixels on a side.")

    keys = _steady_keys() if pattern == "steady" else _lunging_keys()
    if handedness == "left":
        keys = [(frame, _mirror_pose(pose, REFERENCE_WIDTH)) for frame, pose in keys]
    face_sign = 1.0 if handedness == "right" else -1.0
    scale_x = width / REFERENCE_WIDTH
    scale_y = height / REFERENCE_HEIGHT

    cores = [_pose_at(keys, frame) for frame in range(FRAME_COUNT)]
    landmarks = np.zeros((FRAME_COUNT, 33, 3), dtype=float)
    frames: list[np.ndarray] = []
    contact_core = cores[34]
    tee = _tee_position(contact_core, face_sign, scale_x, scale_y)
    for index, core in enumerate(cores):
        scaled = _scale_pose(core, scale_x, scale_y)
        landmarks[index] = _to_landmarks(scaled, handedness, face_sign, width, height, scale_x)
        frames.append(_render(scaled, handedness, face_sign, width, height, tee, index))

    sequence = PoseSequence(
        landmarks=landmarks,
        fps=fps,
        width=width,
        height=height,
        handedness=handedness,
        view="side",
        source="synthetic",
    )
    return sequence, frames


def _pose(
    nose: tuple[float, float],
    l_sh: tuple[float, float],
    r_sh: tuple[float, float],
    l_wr: tuple[float, float],
    r_wr: tuple[float, float],
    l_hip: tuple[float, float],
    r_hip: tuple[float, float],
    l_ank: tuple[float, float],
    r_ank: tuple[float, float],
    back_elbow: float,
    lead_elbow: float,
) -> dict:
    raw = {
        "nose": nose,
        "l_sh": l_sh,
        "r_sh": r_sh,
        "l_wr": l_wr,
        "r_wr": r_wr,
        "l_hip": l_hip,
        "r_hip": r_hip,
        "l_ank": l_ank,
        "r_ank": r_ank,
    }
    pose = {name: np.array(raw[name], dtype=float) for name in _POINT_FIELDS}
    pose["back_elbow"] = float(back_elbow)
    pose["lead_elbow"] = float(lead_elbow)
    return pose


def _steady_keys() -> list[tuple[int, dict]]:
    # A short stride, a quiet head, hips that open before the shoulders.
    return [
        (
            0,
            _pose(
                (250, 68),
                (235, 100),
                (280, 104),
                (230, 118),
                (258, 114),
                (240, 180),
                (285, 184),
                (215, 312),
                (310, 314),
                105,
                120,
            ),
        ),
        (
            12,
            _pose(
                (248, 70),
                (228, 104),
                (268, 110),
                (198, 122),
                (226, 116),
                (236, 184),
                (274, 188),
                (214, 288),
                (318, 314),
                100,
                112,
            ),
        ),
        (
            22,
            _pose(
                (254, 72),
                (248, 100),
                (302, 108),
                (268, 116),
                (296, 114),
                (228, 180),
                (322, 186),
                (280, 314),
                (304, 314),
                108,
                130,
            ),
        ),
        (
            34,
            _pose(
                (258, 74),
                (272, 98),
                (338, 112),
                (388, 96),
                (412, 100),
                (218, 178),
                (344, 188),
                (280, 314),
                (298, 314),
                118,
                155,
            ),
        ),
        (
            48,
            _pose(
                (262, 78),
                (246, 96),
                (372, 118),
                (328, 64),
                (352, 60),
                (210, 180),
                (350, 190),
                (278, 314),
                (292, 316),
                90,
                140,
            ),
        ),
        (
            59,
            _pose(
                (262, 78),
                (246, 96),
                (372, 118),
                (328, 64),
                (352, 60),
                (210, 180),
                (350, 190),
                (278, 314),
                (292, 316),
                90,
                140,
            ),
        ),
    ]


def _lunging_keys() -> list[tuple[int, dict]]:
    # Same hitter, with a long front foot, a head that slides forward,
    # hands that chop down, and hips and shoulders that open together.
    # Widths stay in a human range so the figure still reads as a person.
    return [
        (
            0,
            _pose(
                (250, 68),
                (235, 100),
                (280, 104),
                (230, 118),
                (258, 114),
                (240, 180),
                (285, 184),
                (215, 312),
                (310, 314),
                110,
                120,
            ),
        ),
        (
            12,
            _pose(
                (258, 72),
                (226, 104),
                (300, 110),
                (190, 128),
                (220, 124),
                (230, 184),
                (310, 188),
                (214, 290),
                (318, 314),
                168,
                140,
            ),
        ),
        (
            22,
            _pose(
                (300, 70),
                (270, 100),
                (340, 108),
                (300, 130),
                (328, 134),
                (275, 178),
                (345, 184),
                (400, 316),
                (320, 316),
                155,
                148,
            ),
        ),
        (
            34,
            _pose(
                (340, 74),
                (300, 102),
                (372, 112),
                (430, 160),
                (452, 164),
                (305, 180),
                (378, 186),
                (430, 316),
                (325, 316),
                150,
                155,
            ),
        ),
        (
            48,
            _pose(
                (346, 78),
                (296, 100),
                (380, 116),
                (380, 100),
                (404, 96),
                (300, 180),
                (382, 188),
                (430, 316),
                (320, 318),
                110,
                140,
            ),
        ),
        (
            59,
            _pose(
                (346, 78),
                (296, 100),
                (380, 116),
                (380, 100),
                (404, 96),
                (300, 180),
                (382, 188),
                (430, 316),
                (320, 318),
                110,
                140,
            ),
        ),
    ]


def _mirror_pose(pose: dict, width: float) -> dict:
    def flip(point: np.ndarray) -> np.ndarray:
        return np.array([width - point[0], point[1]], dtype=float)

    return {
        "nose": flip(pose["nose"]),
        "l_sh": flip(pose["r_sh"]),
        "r_sh": flip(pose["l_sh"]),
        "l_wr": flip(pose["r_wr"]),
        "r_wr": flip(pose["l_wr"]),
        "l_hip": flip(pose["r_hip"]),
        "r_hip": flip(pose["l_hip"]),
        "l_ank": flip(pose["r_ank"]),
        "r_ank": flip(pose["l_ank"]),
        "back_elbow": pose["back_elbow"],
        "lead_elbow": pose["lead_elbow"],
    }


def _scale_pose(pose: dict, scale_x: float, scale_y: float) -> dict:
    scaled = {
        name: np.array([pose[name][0] * scale_x, pose[name][1] * scale_y], dtype=float)
        for name in _POINT_FIELDS
    }
    scaled["back_elbow"] = pose["back_elbow"]
    scaled["lead_elbow"] = pose["lead_elbow"]
    return scaled


def _pose_at(keys: list[tuple[int, dict]], frame: int) -> dict:
    if frame <= keys[0][0]:
        return keys[0][1]
    for index in range(len(keys) - 1):
        start_frame, start_pose = keys[index]
        end_frame, end_pose = keys[index + 1]
        if frame <= end_frame:
            span = end_frame - start_frame
            raw = 0.0 if span == 0 else (frame - start_frame) / span
            return _lerp_pose(start_pose, end_pose, _EASES[index](raw))
    return keys[-1][1]


def _lerp_pose(start: dict, end: dict, weight: float) -> dict:
    mixed = {name: start[name] * (1.0 - weight) + end[name] * weight for name in _POINT_FIELDS}
    mixed["back_elbow"] = start["back_elbow"] * (1.0 - weight) + end["back_elbow"] * weight
    mixed["lead_elbow"] = start["lead_elbow"] * (1.0 - weight) + end["lead_elbow"] * weight
    return mixed


def _to_landmarks(
    pose: dict,
    handedness: str,
    face_sign: float,
    width: int,
    height: int,
    scale_x: float,
) -> np.ndarray:
    landmarks = np.zeros((33, 3), dtype=float)
    points = _full_body(pose, handedness, face_sign, scale_x)

    def put(index: int, point: np.ndarray) -> None:
        landmarks[index, 0] = point[0] / width
        landmarks[index, 1] = point[1] / height
        landmarks[index, 2] = 1.0

    for index, point in points.items():
        put(index, point)
    return landmarks


def _full_body(
    pose: dict, handedness: str, face_sign: float, scale_x: float
) -> dict[int, np.ndarray]:
    nose = pose["nose"]
    l_sh, r_sh = pose["l_sh"], pose["r_sh"]
    l_wr, r_wr = pose["l_wr"], pose["r_wr"]
    l_hip, r_hip = pose["l_hip"], pose["r_hip"]
    l_ank, r_ank = pose["l_ank"], pose["r_ank"]
    if handedness == "right":
        back_sh, back_wr = r_sh, r_wr
        lead_sh, lead_wr = l_sh, l_wr
        back_elbow_index, lead_elbow_index = Joint.RIGHT_ELBOW, Joint.LEFT_ELBOW
    else:
        back_sh, back_wr = l_sh, l_wr
        lead_sh, lead_wr = r_sh, r_wr
        back_elbow_index, lead_elbow_index = Joint.LEFT_ELBOW, Joint.RIGHT_ELBOW
    back_el = _elbow_point(back_sh, back_wr, pose["back_elbow"])
    lead_el = _elbow_point(lead_sh, lead_wr, pose["lead_elbow"])
    bend = face_sign * 10.0 * scale_x
    l_knee = l_hip * 0.45 + l_ank * 0.55 + np.array([bend, 0.0])
    r_knee = r_hip * 0.45 + r_ank * 0.55 + np.array([bend, 0.0])
    points: dict[int, np.ndarray] = {
        Joint.NOSE: nose,
        Joint.LEFT_SHOULDER: l_sh,
        Joint.RIGHT_SHOULDER: r_sh,
        Joint.LEFT_WRIST: l_wr,
        Joint.RIGHT_WRIST: r_wr,
        Joint.LEFT_HIP: l_hip,
        Joint.RIGHT_HIP: r_hip,
        Joint.LEFT_ANKLE: l_ank,
        Joint.RIGHT_ANKLE: r_ank,
        Joint.LEFT_KNEE: l_knee,
        Joint.RIGHT_KNEE: r_knee,
        back_elbow_index: back_el,
        lead_elbow_index: lead_el,
    }
    points.update(_face(nose, scale_x))
    points.update(_hands(l_wr, r_wr, scale_x))
    points.update(_feet(l_ank, r_ank, face_sign, scale_x))
    return points


def _elbow_point(shoulder: np.ndarray, wrist: np.ndarray, bend_deg: float) -> np.ndarray:
    """Place the elbow so the interior angle is ``bend_deg`` and the point hangs down."""
    start = np.asarray(shoulder, dtype=float)
    end = np.asarray(wrist, dtype=float)
    chord = end - start
    length = float(np.linalg.norm(chord))
    if length < 1e-3:
        return (start + end) / 2
    theta = math.radians(min(175.0, max(20.0, bend_deg)))
    arm = length / math.sqrt(2 * (1 - math.cos(theta)))
    mid = (start + end) / 2
    height = math.sqrt(max(arm * arm - (length / 2) ** 2, 0.0))
    direction = chord / length
    perpendicular = np.array([-direction[1], direction[0]])
    lower = mid + perpendicular * height
    upper = mid - perpendicular * height
    return lower if lower[1] >= upper[1] else upper


def _face(nose: np.ndarray, scale_x: float) -> dict[int, np.ndarray]:
    x, y = float(nose[0]), float(nose[1])
    s = scale_x

    def p(dx: float, dy: float) -> np.ndarray:
        return np.array([x + dx * s, y + dy * s])

    return {
        Joint.LEFT_EYE_INNER: p(-4, -4),
        Joint.LEFT_EYE: p(-8, -5),
        Joint.LEFT_EYE_OUTER: p(-12, -4),
        Joint.RIGHT_EYE_INNER: p(4, -4),
        Joint.RIGHT_EYE: p(8, -5),
        Joint.RIGHT_EYE_OUTER: p(12, -4),
        Joint.LEFT_EAR: p(-16, 0),
        Joint.RIGHT_EAR: p(16, 0),
        Joint.MOUTH_LEFT: p(-5, 8),
        Joint.MOUTH_RIGHT: p(5, 8),
    }


def _hands(l_wr: np.ndarray, r_wr: np.ndarray, scale_x: float) -> dict[int, np.ndarray]:
    s = scale_x

    def fan(wrist: np.ndarray, sign: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            wrist + np.array([4 * s, 8 * s]) * sign,
            wrist + np.array([8 * s, 2 * s]),
            wrist + np.array([-4 * s, 6 * s]),
        )

    l_pinky, l_index, l_thumb = fan(l_wr, 1.0)
    r_pinky, r_index, r_thumb = fan(r_wr, 1.0)
    return {
        Joint.LEFT_PINKY: l_pinky,
        Joint.LEFT_INDEX: l_index,
        Joint.LEFT_THUMB: l_thumb,
        Joint.RIGHT_PINKY: r_pinky,
        Joint.RIGHT_INDEX: r_index,
        Joint.RIGHT_THUMB: r_thumb,
    }


def _feet(
    l_ank: np.ndarray,
    r_ank: np.ndarray,
    face_sign: float,
    scale_x: float,
) -> dict[int, np.ndarray]:
    def foot(ankle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        heel = ankle + np.array([-8 * face_sign * scale_x, 5 * scale_x])
        toe = ankle + np.array([16 * face_sign * scale_x, 6 * scale_x])
        return heel, toe

    l_heel, l_toe = foot(l_ank)
    r_heel, r_toe = foot(r_ank)
    return {
        Joint.LEFT_HEEL: l_heel,
        Joint.LEFT_FOOT_INDEX: l_toe,
        Joint.RIGHT_HEEL: r_heel,
        Joint.RIGHT_FOOT_INDEX: r_toe,
    }


def _tee_position(contact: dict, face_sign: float, scale_x: float, scale_y: float) -> np.ndarray:
    hands = (contact["l_wr"] + contact["r_wr"]) / 2
    return np.array(
        [
            (hands[0] + face_sign * 48) * scale_x,
            (hands[1] + 6) * scale_y,
        ]
    )


def _render(
    pose: dict,
    handedness: str,
    face_sign: float,
    width: int,
    height: int,
    tee: np.ndarray,
    frame_index: int,
) -> np.ndarray:
    image = _background(width, height)
    _draw_plate_and_tee(image, tee, face_sign, frame_index, height)
    body = _full_body(pose, handedness, face_sign, width / REFERENCE_WIDTH)
    _draw_body(image, body, height)
    _draw_bat(image, body, height)
    _watermark(image)
    return image


def _background(width: int, height: int) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    horizon = int(height * 0.78)
    ramp = np.linspace(0, 1, max(horizon, 1))[:, None]
    sky_top = np.array([214, 196, 168], dtype=float)
    sky_bottom = np.array([232, 226, 214], dtype=float)
    sky = sky_top * (1 - ramp) + sky_bottom * ramp
    image[:horizon] = sky.astype(np.uint8)[:, None, :]
    image[horizon:] = (110, 156, 186)
    cv2.ellipse(
        image,
        (int(width * 0.46), horizon + 4),
        (int(width * 0.24), max(8, int(height * 0.07))),
        0,
        0,
        360,
        (92, 132, 160),
        -1,
        cv2.LINE_AA,
    )
    return image


def _draw_plate_and_tee(
    image: np.ndarray,
    tee: np.ndarray,
    face_sign: float,
    frame_index: int,
    height: int,
) -> None:
    horizon = int(image.shape[0] * 0.78)
    plate_x = int(tee[0] - face_sign * image.shape[1] * 0.22)
    plate = np.array(
        [
            [plate_x - 16, horizon + 10],
            [plate_x + 16, horizon + 10],
            [plate_x + 16, horizon + 22],
            [plate_x, horizon + 34],
            [plate_x - 16, horizon + 22],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(image, [plate], (236, 236, 236), cv2.LINE_AA)
    foot = (int(round(tee[0])), horizon + 8)
    top = (int(round(tee[0])), int(round(tee[1])))
    cv2.line(image, foot, top, (42, 42, 46), max(2, height // 160), cv2.LINE_AA)
    ball_center = top
    if frame_index > 34:
        flown = frame_index - 34
        ball_center = (
            int(round(tee[0] + face_sign * 16 * flown)),
            int(round(tee[1] - 3 * flown)),
        )
    cv2.circle(image, ball_center, max(6, height // 52), (236, 236, 236), -1, cv2.LINE_AA)
    cv2.circle(image, ball_center, max(6, height // 52), (60, 70, 150), 1, cv2.LINE_AA)


def _draw_body(image: np.ndarray, body: dict[int, np.ndarray], height: int) -> None:
    thick = max(6, height // 48)
    skin = (144, 170, 206)
    shirt = (64, 96, 36)
    pants = (52, 48, 42)
    shirt_pts = np.array(
        [
            _ipt(body[Joint.LEFT_SHOULDER]),
            _ipt(body[Joint.RIGHT_SHOULDER]),
            _ipt(body[Joint.RIGHT_HIP]),
            _ipt(body[Joint.LEFT_HIP]),
        ]
    )
    cv2.fillPoly(image, [shirt_pts], shirt, cv2.LINE_AA)
    pairs = (
        (Joint.LEFT_HIP, Joint.LEFT_KNEE, pants),
        (Joint.LEFT_KNEE, Joint.LEFT_ANKLE, pants),
        (Joint.RIGHT_HIP, Joint.RIGHT_KNEE, pants),
        (Joint.RIGHT_KNEE, Joint.RIGHT_ANKLE, pants),
        (Joint.LEFT_SHOULDER, Joint.LEFT_ELBOW, skin),
        (Joint.LEFT_ELBOW, Joint.LEFT_WRIST, skin),
        (Joint.RIGHT_SHOULDER, Joint.RIGHT_ELBOW, skin),
        (Joint.RIGHT_ELBOW, Joint.RIGHT_WRIST, skin),
    )
    for start, end, color in pairs:
        _stroke(image, body[start], body[end], color, thick)
    nose = _ipt(body[Joint.NOSE])
    radius = max(12, height // 24)
    cv2.circle(image, nose, radius, (36, 32, 28), -1, cv2.LINE_AA)
    cv2.circle(image, (nose[0] + 2, nose[1] + 3), max(8, radius - 5), skin, -1, cv2.LINE_AA)
    for ankle, toe in (
        (Joint.LEFT_ANKLE, Joint.LEFT_FOOT_INDEX),
        (Joint.RIGHT_ANKLE, Joint.RIGHT_FOOT_INDEX),
    ):
        _stroke(image, body[ankle], body[toe], (40, 40, 44), max(3, thick // 2))


def _draw_bat(image: np.ndarray, body: dict[int, np.ndarray], height: int) -> None:
    shoulders = (body[Joint.LEFT_SHOULDER] + body[Joint.RIGHT_SHOULDER]) / 2
    hands = (body[Joint.LEFT_WRIST] + body[Joint.RIGHT_WRIST]) / 2
    direction = hands - shoulders
    length = float(np.linalg.norm(direction))
    if length < 1:
        return
    unit = direction / length
    knob = hands - unit * (12 * height / REFERENCE_HEIGHT)
    tip = hands + unit * (86 * height / REFERENCE_HEIGHT)
    _stroke(image, knob, tip, (54, 112, 168), max(4, height // 70))


def _watermark(image: np.ndarray) -> None:
    text = "Synthetic demo"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    (text_width, _), _ = cv2.getTextSize(text, font, scale, thickness)
    origin = (image.shape[1] - text_width - 12, image.shape[0] - 14)
    cv2.putText(image, text, origin, font, scale, (40, 48, 56), thickness, cv2.LINE_AA)


def _stroke(
    image: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    cv2.line(image, _ipt(start), _ipt(end), (28, 26, 24), thickness + 2, cv2.LINE_AA)
    cv2.line(image, _ipt(start), _ipt(end), color, thickness, cv2.LINE_AA)


def _ipt(point: np.ndarray) -> tuple[int, int]:
    return int(round(float(point[0]))), int(round(float(point[1])))


def _smooth(t: float) -> float:
    return t * t * (3 - 2 * t)


def _ease_in(t: float) -> float:
    return t * t


def _ease_out(t: float) -> float:
    return 1 - (1 - t) ** 2


def _linear(t: float) -> float:
    return t


_EASES = (_smooth, _smooth, _ease_in, _ease_out, _linear)


def mirror_landmarks(sequence: PoseSequence) -> PoseSequence:
    """Flip a sequence left-right and swap left/right joints. Used by tests."""
    flipped = sequence.landmarks.copy()
    flipped[:, :, 0] = 1.0 - flipped[:, :, 0]
    for left, right in BODY_PAIRS:
        flipped[:, [left, right], :] = flipped[:, [right, left], :]
    handedness = "left" if sequence.handedness == "right" else "right"
    return PoseSequence(
        landmarks=flipped,
        fps=sequence.fps,
        width=sequence.width,
        height=sequence.height,
        handedness=handedness,
        view=sequence.view,
        source=sequence.source,
    )
