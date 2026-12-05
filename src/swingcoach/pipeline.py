"""Run pose, measurements, overlay, and an optional Grok report as one pass."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from swingcoach.errors import GrokError, SwingCoachError
from swingcoach.geometry import VIS_MIN, Joint
from swingcoach.grok_coach import GrokCoach, GrokConfig
from swingcoach.metrics import measure
from swingcoach.models import Analysis, PoseSequence
from swingcoach.overlay import callout_lines, draw_overlay, phase_label
from swingcoach.pose import PoseEstimator
from swingcoach.report import local_report
from swingcoach.synthetic import make_demo
from swingcoach.video_io import encode_jpeg, read_video, transcode, write_mp4

_PHASE_NAMES = ("load", "stride", "contact", "finish")
# Head-drift band, in torsos. The circle on the contact still uses this.
_HEAD_LIMIT = 0.22
_STRIDE_SHORT = 0.40
_STRIDE_USUAL = 1.10


def analyze_video(
    path: Path,
    *,
    handedness: str,
    view: str,
    want_grok: bool,
    grok: GrokCoach | None = None,
    smooth_window: int = 5,
) -> Analysis:
    _check_choices(handedness, view)
    if not path.is_file():
        raise SwingCoachError(f"No video at {path}.")
    with tempfile.TemporaryDirectory(prefix="swingcoach-") as temp:
        normalized = Path(temp) / "normalized.mp4"
        transcode(path, normalized)
        frames, fps = read_video(normalized)
        sequence = PoseEstimator().estimate(frames, fps, handedness, view)
    return analyze_sequence(
        sequence, frames, want_grok=want_grok, grok=grok, smooth_window=smooth_window
    )


def analyze_demo(
    pattern: str = "steady",
    *,
    handedness: str = "right",
    want_grok: bool = False,
    grok: GrokCoach | None = None,
    smooth_window: int = 1,
) -> Analysis:
    sequence, frames = make_demo(pattern, handedness)
    return analyze_sequence(
        sequence,
        frames,
        want_grok=want_grok,
        grok=grok,
        smooth_window=smooth_window,
    )


def analyze_sequence(
    sequence: PoseSequence,
    frames: list[np.ndarray],
    *,
    want_grok: bool,
    grok: GrokCoach | None = None,
    smooth_window: int = 5,
) -> Analysis:
    if len(frames) != len(sequence.landmarks):
        raise SwingCoachError("The frames and the pose did not line up.")
    metrics = measure(sequence, smooth_window=smooth_window)
    overlay_frames = _overlay_frames(frames, sequence, metrics, smooth_window)
    key_jpegs = {
        name: encode_jpeg(overlay_frames[_phase_frame(metrics, name)], quality=85)
        for name in _PHASE_NAMES
    }
    report = _report(metrics, key_jpegs, want_grok=want_grok, grok=grok)
    return Analysis(
        metrics=metrics,
        report=report,
        overlay_frames=overlay_frames,
        key_jpegs=key_jpegs,
        fps=sequence.fps,
        pose_source=sequence.source,
    )


def write_outputs(analysis: Analysis, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(analysis.metrics.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "report.json").write_text(
        json.dumps(analysis.report.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    from swingcoach.report import render_markdown

    (output_dir / "report.md").write_text(render_markdown(analysis), encoding="utf-8")
    frame_dir = output_dir / "frames"
    frame_dir.mkdir(exist_ok=True)
    for name, blob in analysis.key_jpegs.items():
        (frame_dir / f"{name}.jpg").write_bytes(blob)
    write_mp4(output_dir / "overlay.mp4", analysis.overlay_frames, analysis.fps)


def resolve_grok(want_grok: bool, grok: GrokCoach | None) -> GrokCoach | None:
    if not want_grok or grok is not None:
        return grok
    config = GrokConfig.from_env()
    if config is None:
        return None
    return GrokCoach(api_key=config.api_key, model=config.model, base_url=config.base_url)


def _report(metrics, key_jpegs, *, want_grok: bool, grok: GrokCoach | None):
    coach = resolve_grok(want_grok, grok)
    if not want_grok:
        return local_report(
            metrics,
            notice="Grok was not asked. These notes come straight from the measurements.",
        )
    if coach is None:
        return local_report(metrics)
    try:
        return coach.write_report(metrics.to_dict(), key_jpegs)
    except GrokError as exc:
        return local_report(
            metrics,
            error=str(exc),
            notice="Grok could not write the report, so these notes come from the measurements instead.",
        )


def _overlay_frames(
    frames: list[np.ndarray],
    sequence: PoseSequence,
    metrics,
    smooth_window: int,
) -> list[np.ndarray]:
    from swingcoach.geometry import smooth_landmarks

    smoothed = smooth_landmarks(sequence.landmarks, smooth_window)
    drawn: list[np.ndarray] = []
    nose_trail: list[np.ndarray] = []
    wrist_trail: list[np.ndarray] = []
    lines = callout_lines(metrics)
    guides_for = _guide_frames(smoothed, sequence, metrics)
    for index, frame in enumerate(frames):
        landmarks = smoothed[index]
        _push_trail(nose_trail, landmarks, sequence, Joint.NOSE)
        wrist = _wrist_pixel(landmarks, sequence)
        if wrist is not None:
            wrist_trail.append(wrist)
        phase_name = phase_label(index, metrics)
        is_key = index in guides_for
        drawn.append(
            draw_overlay(
                frame,
                landmarks,
                phase=phase_name,
                callouts=lines if is_key else None,
                guides=guides_for.get(index),
                wrist_trail=wrist_trail[-12:],
                nose_trail=nose_trail[-12:],
                handedness=sequence.handedness,
            )
        )
    return drawn


def _guide_frames(points: np.ndarray, sequence: PoseSequence, metrics) -> dict[int, dict]:
    width, height = sequence.width, sequence.height
    setup_n = metrics.phases.setup_n
    nose = _median_pixel(points[:setup_n], Joint.NOSE, width, height)
    current_nose = _pixel_at(points, metrics.phases.contact, Joint.NOSE, width, height)
    lead = Joint.LEFT_ANKLE if sequence.handedness == "right" else Joint.RIGHT_ANKLE
    setup_ankle = _median_pixel(points[:setup_n], lead, width, height)
    plant = _pixel_at(points, metrics.phases.stride, lead, width, height)
    torso = metrics.torso_px
    guides: dict[int, dict] = {}
    contact = metrics.phases.contact
    stride = metrics.phases.stride
    guides[contact] = {
        "kind": "head",
        "setup_nose": nose,
        "current_nose": current_nose,
        "radius_px": _HEAD_LIMIT * torso,
    }
    guides[stride] = {
        "kind": "stride",
        "setup_ankle": setup_ankle,
        "plant_ankle": plant,
        "short_px": _STRIDE_SHORT * torso,
        "usual_px": _STRIDE_USUAL * torso,
    }
    if contact == stride:
        guides[contact] = {**guides[stride], **guides[contact], "kind": "head"}
    return guides


def _median_pixel(landmarks: np.ndarray, joint: int, width: int, height: int) -> np.ndarray | None:
    visible = landmarks[:, joint, 2] >= VIS_MIN
    if not np.any(visible):
        return None
    xs = landmarks[visible, joint, 0] * width
    ys = landmarks[visible, joint, 1] * height
    return np.array([float(np.median(xs)), float(np.median(ys))])


def _pixel_at(
    landmarks: np.ndarray,
    frame: int,
    joint: int,
    width: int,
    height: int,
) -> np.ndarray | None:
    sample = landmarks[frame, joint]
    if sample[2] < VIS_MIN or not np.isfinite(sample[0]) or not np.isfinite(sample[1]):
        return None
    return np.array([float(sample[0] * width), float(sample[1] * height)])


def _push_trail(
    trail: list[np.ndarray], landmarks: np.ndarray, sequence: PoseSequence, joint: int
) -> None:
    sample = landmarks[joint]
    if sample[2] < VIS_MIN or not np.isfinite(sample[0]) or not np.isfinite(sample[1]):
        return
    trail.append(np.array([float(sample[0] * sequence.width), float(sample[1] * sequence.height)]))


def _wrist_pixel(landmarks: np.ndarray, sequence: PoseSequence) -> np.ndarray | None:
    left = landmarks[Joint.LEFT_WRIST]
    right = landmarks[Joint.RIGHT_WRIST]
    usable = []
    for sample in (left, right):
        if sample[2] >= VIS_MIN and np.isfinite(sample[0]) and np.isfinite(sample[1]):
            usable.append(sample[:2])
    if not usable:
        return None
    mean = np.mean(np.stack(usable), axis=0)
    return np.array([mean[0] * sequence.width, mean[1] * sequence.height])


def _phase_frame(metrics, name: str) -> int:
    return int(getattr(metrics.phases, name))


def _check_choices(handedness: str, view: str) -> None:
    if handedness not in {"right", "left"}:
        raise SwingCoachError("Handedness must be right or left.")
    if view not in {"side", "front"}:
        raise SwingCoachError("Camera view must be side or front.")
