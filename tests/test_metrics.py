"""Metric math on hand-built poses, plus the two synthetic demo swings."""

from __future__ import annotations

import math

import numpy as np
import pytest
from tests.helpers import crafted_swing

from swingcoach.geometry import Joint, angle_at, pixel_points, point_line_distance
from swingcoach.ideal import assess
from swingcoach.metrics import measure
from swingcoach.pipeline import analyze_demo


def test_right_angle_and_straight_arm():
    assert angle_at((0, 1), (0, 0), (1, 0)) == pytest.approx(90)
    assert angle_at((0, 0), (1, 0), (2, 0)) == pytest.approx(180)


def test_point_line_distance_is_one_for_a_unit_offset():
    assert point_line_distance((1, 1), (0, 0), (2, 0)) == pytest.approx(1)


def test_pixel_points_scale_width_and_height_separately():
    landmarks = np.zeros((1, 33, 3))
    landmarks[0, Joint.LEFT_ANKLE, :2] = (0.5, 0.5)
    landmarks[0, Joint.LEFT_ANKLE, 2] = 1
    points = pixel_points(landmarks, width=200, height=100)
    assert points[0, Joint.LEFT_ANKLE, 0] == pytest.approx(100)
    assert points[0, Joint.LEFT_ANKLE, 1] == pytest.approx(50)


def test_crafted_swing_phases_and_stride():
    metrics = measure(crafted_swing("right"), smooth_window=1)
    assert metrics.phases.load == 8
    assert metrics.phases.stride == 10
    assert metrics.phases.contact == 20
    assert metrics.phases.finish > metrics.phases.contact
    assert metrics.sequence_ok
    assert metrics.values["stride_ratio"] == pytest.approx(1.0, abs=0.02)
    assert metrics.assessment("stride_ratio").status == "in_range"
    assert metrics.values["back_elbow_deg"] == pytest.approx(90, abs=1)
    assert metrics.values["attack_angle_deg"] == pytest.approx(0, abs=1)
    assert metrics.values["head_drift_ratio"] < 0.05
    assert metrics.assessment("head_drift_ratio").status == "in_range"
    assert metrics.values["hip_lead_ms"] == pytest.approx(200, abs=1)
    assert metrics.assessment("separation_index").status == "in_range"


def test_left_handed_swing_uses_the_front_foot():
    metrics = measure(crafted_swing("left"), smooth_window=1)
    assert metrics.values["stride_ratio"] == pytest.approx(1.0, abs=0.02)
    assert metrics.phases.stride == 10


def test_bands_are_inclusive():
    assert assess("stride_ratio", 1.10).status == "in_range"
    assert assess("stride_ratio", 1.11).status == "high"
    assert assess("stride_ratio", 0.40).status == "in_range"
    assert assess("stride_ratio", 0.39).status == "low"
    assert assess("head_drift_ratio", 0.22, direction="steady").status == "in_range"
    assert assess("head_drift_ratio", 0.23, direction="down").status == "high"
    assert assess("stride_ratio", None).status == "unknown"
    assert assess("stride_ratio", math.nan).status == "unknown"


def test_steady_demo_is_inside_the_main_bands():
    analysis = analyze_demo("steady")
    by_key = {item.key: item for item in analysis.metrics.assessments}
    assert analysis.metrics.sequence_ok
    assert by_key["stride_ratio"].status == "in_range"
    assert by_key["head_drift_ratio"].status == "in_range"
    assert analysis.report.source == "local"
    assert len(analysis.report.cues) == 3
    assert all(cue.drill for cue in analysis.report.cues)


def test_lunging_demo_flags_the_long_stride_and_busy_head():
    analysis = analyze_demo("lunging")
    by_key = {item.key: item for item in analysis.metrics.assessments}
    assert by_key["stride_ratio"].status == "high"
    assert by_key["head_drift_ratio"].status == "high"
    assert by_key["attack_angle_deg"].status == "low"
    titles = [cue.title for cue in analysis.report.cues]
    assert len(titles) == 3
    assert len(set(titles)) == 3
    assert analysis.report.summary.startswith("Start with the head")
