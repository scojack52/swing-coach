"""Coaching bands for a youth or high-school hitter.

These are not lab norms. They are the ranges a parent-coach can stand behind
when watching a phone video: a short stride, a quiet head, hips that start
before the shoulders, and hands that stay connected. Edit the numbers in this
file if you coach a different standard. Every card in the app reads from here.

Bands are inclusive. A value sitting on the boundary counts as in range.
"""

from __future__ import annotations

import math
from typing import Any

from swingcoach.models import Assessment

# Related measurements that should not both become a cue. They describe one feel.
PARTNERS: dict[str, str] = {
    "separation_index": "hip_lead_ms",
    "hip_lead_ms": "separation_index",
    "back_elbow_deg": "hand_distance_ratio",
    "hand_distance_ratio": "back_elbow_deg",
}


_CATALOG: dict[str, dict[str, Any]] = {
    "stride_ratio": {
        "label": "Stride length",
        "short": "Stride",
        "unit": "torsos",
        "kind": "ratio",
        "low": 0.40,
        "high": 1.10,
        "display_min": 0.0,
        "display_max": 2.0,
        "ok_label": "In range",
        "low_label": "Short",
        "high_label": "Long",
        "ok_text": "The front foot traveled {value} torsos, a short balanced step.",
        "low_text": (
            "The front foot only traveled {value} torsos. A small step helps you "
            "move forward without jumping at the ball."
        ),
        "high_text": (
            "The front foot traveled {value} torsos. That is a long stride, and a "
            "long stride often drags the head with it."
        ),
        "unknown_text": "The front foot was hard to see, so the stride was not measured.",
    },
    "separation_index": {
        "label": "Hips ahead of shoulders",
        "short": "Separation",
        "unit": "index",
        "kind": "ratio",
        "low": 0.08,
        "high": 0.55,
        "display_min": -0.2,
        "display_max": 0.9,
        "ok_label": "In range",
        "low_label": "Together",
        "high_label": "Late hands",
        "ok_text": "The hips opened ahead of the shoulders, which is the order a swing wants.",
        "low_text": "The hips and shoulders opened together. The swing wants the hips to start first.",
        "high_text": (
            "The gap between the hips and the shoulders got very large. The hands may have been late."
        ),
        "unknown_text": (
            "The picture did not show the hips and shoulders opening, so separation was not scored."
        ),
    },
    "hip_lead_ms": {
        "label": "Hip lead",
        "short": "Hip lead",
        "unit": "ms",
        "kind": "ms",
        "low": 0.0,
        "high": 340.0,
        "display_min": -80.0,
        "display_max": 1000.0,
        "ok_label": "In range",
        "low_label": "Shoulders first",
        "high_label": "Hands waited",
        "ok_text": "The hips started to open, then the shoulders followed about {value} later.",
        "low_text": "The shoulders opened before the hips. Let the back hip start the turn.",
        "high_text": (
            "The shoulders waited a long time after the hips, about {value}. The hands can get stuck."
        ),
        "unknown_text": "Hip-to-shoulder timing was not clear from this angle.",
    },
    "head_drift_ratio": {
        "label": "Head movement",
        "short": "Head",
        "unit": "torsos",
        "kind": "ratio",
        "low": None,
        "high": 0.22,
        "display_min": 0.0,
        "display_max": 0.8,
        "ok_label": "Quiet",
        "low_label": "Quiet",
        "high_label": "Busy",
        "ok_text": "The head stayed quiet through contact ({value}, {direction}).",
        "low_text": "The head stayed quiet through contact ({value}, {direction}).",
        "high_text": (
            "The head moved {direction} by {value} before contact. "
            "A busy head makes the ball harder to see."
        ),
        "unknown_text": "The head was not visible enough to measure.",
    },
    "attack_angle_deg": {
        "label": "Hand path",
        "short": "Hand path",
        "unit": "deg",
        "kind": "deg",
        "low": -8.0,
        "high": 22.0,
        "display_min": -40.0,
        "display_max": 45.0,
        "ok_label": "Level to slight up",
        "low_label": "Downhill",
        "high_label": "Steep up",
        "ok_text": "The hands worked level or slightly up into contact ({value}).",
        "low_text": (
            "The hands chopped downward into contact ({value}). "
            "Level, or a touch up, is easier to match to the ball."
        ),
        "high_text": "The hands took a steep upward path ({value}). A little up is plenty.",
        "unknown_text": "The hands did not travel far enough in the frame to read the path.",
    },
    "back_elbow_deg": {
        "label": "Rear elbow at load",
        "short": "Rear elbow",
        "unit": "deg",
        "kind": "deg",
        "low": 70.0,
        "high": 140.0,
        "display_min": 40.0,
        "display_max": 180.0,
        "ok_label": "In range",
        "low_label": "Cramped",
        "high_label": "Straight early",
        "ok_text": "The rear elbow stayed bent at the load ({value}), so the hands were still connected.",
        "low_text": (
            "The rear elbow was very bent at the load ({value}). "
            "The hands may be trapped behind the back shoulder."
        ),
        "high_text": (
            "The rear elbow was already straightening at the load ({value}). "
            "That usually means the hands cast early."
        ),
        "unknown_text": "The rear elbow was hard to see at the load.",
    },
    "hand_distance_ratio": {
        "label": "Hands at the slot",
        "short": "Hands",
        "unit": "torsos",
        "kind": "ratio",
        "low": 0.05,
        "high": 0.60,
        "display_min": 0.0,
        "display_max": 1.2,
        "ok_label": "In range",
        "low_label": "Stuck",
        "high_label": "Cast",
        "ok_text": "Halfway to contact, the hands were still reasonably close to the chest ({value} torsos).",
        "low_text": "The hands stayed glued to the chest halfway to contact ({value} torsos).",
        "high_text": (
            "Halfway to contact, the hands were far from the chest ({value} torsos). That is an early cast."
        ),
        "unknown_text": "The slot position of the hands was hard to see.",
    },
}


# Local cues used when Grok is not called. Each drill needs a bat, a ball or a
# tee, and a backyard or a cage. Reps are part of the sentence.
_CUES: dict[tuple[str, str], tuple[str, str, str]] = {
    ("stride_ratio", "high"): (
        "Shorten the step",
        "Land closer, like you are stepping on a hat.",
        "Put a hat one shoe-length in front of your back foot. Stride to the hat and freeze, "
        "8 times. Then hit 8 balls off a tee without landing past the hat.",
    ),
    ("stride_ratio", "low"): (
        "Take a small step",
        "Let the front foot go, just a little.",
        "Without a bat, take 8 soft steps toward the pitcher and freeze. Then 8 tee swings with that same small step.",
    ),
    ("stride_ratio", "in_range"): (
        "Keep the short step",
        "Same step you just made.",
        "Before you hit, take 5 stride-and-hold freezes so the short step stays the habit.",
    ),
    ("separation_index", "low"): (
        "Let the hips go first",
        "The back pocket starts the swing, then the hands.",
        'Hands on your hips, make 8 turns where the belt buckle faces the pitcher before the shoulders do. Then 8 tee swings saying "hips, then hands."',
    ),
    ("separation_index", "high"): (
        "Don't pause the hands",
        "Once the hips go, the hands go.",
        "Take 8 slow swings with a pause at the load, then one smooth move to contact. No second windup.",
    ),
    ("separation_index", "in_range"): (
        "Keep the hip lead",
        "Hips first, then the shoulders.",
        "Take 5 dry swings where you watch the belt buckle start, then hit.",
    ),
    ("hip_lead_ms", "low"): (
        "Back hip starts",
        "Start the turn with the back hip, not the front shoulder.",
        "Hit 8 balls off a tee thinking only about the back pocket clearing. The hands just come along.",
    ),
    ("hip_lead_ms", "high"): (
        "Hands don't wait",
        "When the hips start, the hands start too.",
        "Take 8 tee swings at three-quarter speed, one move from the load to contact, with no pause in the middle.",
    ),
    ("hip_lead_ms", "in_range"): (
        "Keep the timing",
        "Hips, then shoulders, one move.",
        "Take 5 dry swings at game speed just to feel that order, then hit.",
    ),
    ("head_drift_ratio", "high"): (
        "Quiet head",
        "See the ball with a head that stays put.",
        "Take 8 swings off a tee without the head sliding toward the pitcher. A partner can watch the helmet logo.",
    ),
    ("head_drift_ratio", "in_range"): (
        "Keep the quiet head",
        "The head stays where it started.",
        "Hit 5 balls off a tee and keep the head still until you hear the ball.",
    ),
    ("attack_angle_deg", "low"): (
        "Level the barrel",
        "Match the ball. Don't chop down at it.",
        "Set a tee at the middle of the strike zone. Hit 8 line drives, not ground balls. If you roll over, move the tee an inch higher and try again.",
    ),
    ("attack_angle_deg", "high"): (
        "Ease off the uppercut",
        "A little up is enough.",
        "Aim 8 swings at a spot on the net that is chest high. Line drives, not pop-ups.",
    ),
    ("attack_angle_deg", "in_range"): (
        "Keep the hand path",
        "Level, or a touch up, through the ball.",
        "Hit 8 balls off a tee at the middle of the net. Same path you just showed.",
    ),
    ("back_elbow_deg", "high"): (
        "Save the bend",
        "Keep the back elbow bent until the hips go.",
        "Freeze the load 8 times, with the back elbow pointing down. Then 8 swings where that bend is still there when the front foot lands.",
    ),
    ("back_elbow_deg", "low"): (
        "Free the hands",
        "Don't trap the hands behind the back shoulder.",
        "Take 8 dry swings that start with the hands near the back shoulder, not behind the head. Then 8 tee swings from that spot.",
    ),
    ("back_elbow_deg", "in_range"): (
        "Keep the bent elbow",
        "The back elbow stays bent in the load.",
        "Take 5 freezes at the load before the round, just to feel that bend.",
    ),
    ("hand_distance_ratio", "high"): (
        "Hands inside the ball",
        "The hands stay close until they go to the ball.",
        "Take 8 dry swings where the knob points at the catcher as the front foot lands. Then 8 tee swings with that same feeling.",
    ),
    ("hand_distance_ratio", "low"): (
        "Let the hands work",
        "The hands can leave the chest as the hips turn.",
        "Take 8 tee swings at half speed, letting the barrel work to the ball instead of staying stuck on the body.",
    ),
    ("hand_distance_ratio", "in_range"): (
        "Keep the hands connected",
        "Close to the chest, then out to the ball.",
        "Take 5 slow swings checking that the hands are still close when the front foot lands.",
    ),
}


def catalog_keys() -> list[str]:
    return list(_CATALOG)


def format_value(value: float | None, kind: str) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    if kind == "ratio":
        return f"{value:.2f}"
    if kind == "deg":
        return f"{value:.0f}°"
    if kind == "ms":
        return f"{value:.0f} ms"
    return f"{value:.2f}"


def status_of(value: float | None, low: float | None, high: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "unknown"
    if low is not None and value < low:
        return "low"
    if high is not None and value > high:
        return "high"
    return "in_range"


def assess(key: str, value: float | None, **tokens: str) -> Assessment:
    spec = _CATALOG[key]
    status = status_of(value, spec["low"], spec["high"])
    display = format_value(value, spec["kind"])
    text_key = {
        "in_range": "ok_text",
        "low": "low_text",
        "high": "high_text",
        "unknown": "unknown_text",
    }[status]
    text = spec[text_key].format(value=display, **tokens)
    label_key = {
        "in_range": "ok_label",
        "low": "low_label",
        "high": "high_label",
        "unknown": "ok_label",
    }[status]
    status_label = "Unclear" if status == "unknown" else spec[label_key]
    stored = None if value is None or not math.isfinite(value) else round(float(value), 3)
    return Assessment(
        key=key,
        label=spec["label"],
        short=spec["short"],
        value=stored,
        display_value=display,
        unit=spec["unit"],
        low=spec["low"],
        high=spec["high"],
        display_min=spec["display_min"],
        display_max=spec["display_max"],
        status=status,
        status_label=status_label,
        summary=text,
    )


def local_cue(key: str, status: str) -> tuple[str, str, str] | None:
    """Return (title, cue, drill) for a local note, if one is written."""
    if status == "unknown":
        return None
    return _CUES.get((key, status))


def band_glossary() -> str:
    """Plain-language glossary sent to Grok with the numbers."""
    lines = [
        "Units, and how to talk about them to a youth player:",
        "- stride_ratio: front-foot travel divided by torso length (shoulder line to hip line). "
        "Usual band 0.40 to 1.10. Say short or long.",
        "- separation_index: how far the hips opened ahead of the shoulders, from how their "
        "width changes in the picture. 0 means they opened together. Usual band 0.08 to 0.55. "
        "If the status is unknown, this camera angle could not see it. Do not coach it.",
        "- hip_lead_ms: milliseconds from the hips starting to open to the shoulders starting "
        "to open. Positive means the hips went first. Usual band 0 to 340. Unknown means the "
        "same as separation: do not coach it.",
        "- head_drift_ratio: how far the nose moved from its spot in the stance, through "
        "contact, divided by torso length. Usual is 0.22 or under. The direction is included.",
        "- attack_angle_deg: slope of the hand path into contact. Positive is up. Usual band "
        "-8 to 22 degrees, which is level to slightly up. The bat itself is not tracked. "
        "This is the hands.",
        "- back_elbow_deg: bend of the rear elbow at the load. 180 is straight. Usual band "
        "70 to 140.",
        "- hand_distance_ratio: how far the hands were from the chest line halfway from the "
        "stride landing to contact, divided by torso length. Usual band 0.05 to 0.60. High "
        "can mean the hands cast away from the body.",
        "These bands are coaching heuristics for a youth or high-school hitter, not a lab "
        "standard. Mention that only if you need to, and only in the summary.",
    ]
    return "\n".join(lines)
