"""Dataclasses shared across measurement, overlay, and the coaching report."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PoseSequence:
    """One clip of 33 pose landmarks.

    ``landmarks`` has shape (frames, 33, 3): normalized x, normalized y, and
    visibility. y grows downward, matching the image. z from the pose model is
    dropped on purpose. A phone's depth guess is too noisy to coach from.
    """

    landmarks: np.ndarray
    fps: float
    width: int
    height: int
    handedness: str
    view: str
    source: str

    def __post_init__(self) -> None:
        if self.handedness not in {"right", "left"}:
            raise ValueError("handedness must be 'right' or 'left'.")
        if self.view not in {"side", "front"}:
            raise ValueError("view must be 'side' or 'front'.")
        if self.fps <= 0:
            raise ValueError("fps must be positive.")


@dataclass
class Phases:
    """Frame indexes for the four coaching phases, plus the hip/shoulder turn."""

    load: int
    stride: int
    contact: int
    finish: int
    hip_open: int | None
    shoulder_open: int | None
    swing_sign: float
    setup_n: int

    def as_dict(self, fps: float) -> dict[str, dict[str, float | int]]:
        marks = {
            "load": self.load,
            "stride": self.stride,
            "contact": self.contact,
            "finish": self.finish,
        }
        return {
            name: {"frame": frame, "time_s": round(frame / fps, 3)} for name, frame in marks.items()
        }


@dataclass
class Assessment:
    """One measurement compared with the coaching band in ``ideal.py``."""

    key: str
    label: str
    short: str
    value: float | None
    display_value: str
    unit: str
    low: float | None
    high: float | None
    display_min: float
    display_max: float
    status: str
    status_label: str
    summary: str

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "short": self.short,
            "value": self.value,
            "display_value": self.display_value,
            "unit": self.unit,
            "low": self.low,
            "high": self.high,
            "display_min": self.display_min,
            "display_max": self.display_max,
            "status": self.status,
            "status_label": self.status_label,
            "summary": self.summary,
        }


@dataclass
class SwingMetrics:
    handedness: str
    view: str
    fps: float
    frame_count: int
    width: int
    height: int
    torso_px: float
    pose_coverage: float
    phases: Phases
    values: dict[str, float | None]
    extra: dict[str, float | str | None]
    notes: list[str]
    assessments: list[Assessment]
    sequence_ok: bool

    def assessment(self, key: str) -> Assessment | None:
        for item in self.assessments:
            if item.key == key:
                return item
        return None

    def to_dict(self) -> dict:
        return {
            "handedness": self.handedness,
            "view": self.view,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
            "torso_px": round(self.torso_px, 1),
            "pose_coverage": round(self.pose_coverage, 3),
            "sequence_ok": self.sequence_ok,
            "phases": self.phases.as_dict(self.fps),
            "values": self.values,
            "extra": self.extra,
            "notes": list(self.notes),
            "assessments": [item.to_dict() for item in self.assessments],
        }


@dataclass
class Cue:
    priority: int
    title: str
    what_we_saw: str
    cue: str
    drill: str

    def to_dict(self) -> dict:
        return {
            "priority": self.priority,
            "title": self.title,
            "what_we_saw": self.what_we_saw,
            "cue": self.cue,
            "drill": self.drill,
        }


@dataclass
class CoachingReport:
    """Three cues. ``source`` is ``grok`` or ``local``.

    A local report is a fill-in from the measurement bands. It is not labeled
    as something Grok wrote.
    """

    source: str
    model: str | None
    summary: str
    cues: list[Cue]
    error: str | None = None
    notice: str | None = None

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "model": self.model,
            "summary": self.summary,
            "cues": [cue.to_dict() for cue in self.cues],
            "error": self.error,
            "notice": self.notice,
        }


@dataclass
class Analysis:
    metrics: SwingMetrics
    report: CoachingReport
    overlay_frames: list[np.ndarray] = field(repr=False)
    key_jpegs: dict[str, bytes] = field(repr=False)
    fps: float
    pose_source: str
