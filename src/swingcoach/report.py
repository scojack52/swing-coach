"""Local fill-in cues, and the markdown file the CLI writes next to the overlay.

The local cues are templates. They exist so the app is useful with no API key,
and so a failed Grok call still leaves the player with something honest.
They are never described as a Grok report.
"""

from __future__ import annotations

from swingcoach.ideal import PARTNERS, local_cue
from swingcoach.models import Analysis, Assessment, CoachingReport, Cue, SwingMetrics

_LOCAL_NOTICE = (
    "These three notes were written on this machine from the measurements. "
    "They are not a Grok report. Add an xAI API key and ask again if you want Grok to write the cues."
)


def local_report(
    metrics: SwingMetrics, *, notice: str | None = None, error: str | None = None
) -> CoachingReport:
    chosen = _choose(metrics.assessments)
    cues: list[Cue] = []
    for item in chosen:
        written = local_cue(item.key, item.status)
        if written is None:
            continue
        title, cue, drill = written
        cues.append(
            Cue(
                priority=len(cues) + 1,
                title=title,
                what_we_saw=item.summary,
                cue=cue,
                drill=drill,
            )
        )
    if len(cues) < 3:
        cues.append(
            Cue(
                priority=len(cues) + 1,
                title="Get a clearer look",
                what_we_saw="Some of the measurements did not come through on this clip.",
                cue="Film the open side, helmet to back foot, one swing.",
                drill=(
                    "Set the phone at your waist, sideways, and record 3 swings. "
                    "Watch one back before you record more."
                ),
            )
        )
    cues = cues[:3]
    for index, cue in enumerate(cues, start=1):
        cue.priority = index
    return CoachingReport(
        source="local",
        model=None,
        summary=_summary(metrics.assessments),
        cues=cues,
        error=error,
        notice=notice or _LOCAL_NOTICE,
    )


def render_markdown(analysis: Analysis) -> str:
    metrics = analysis.metrics
    report = analysis.report
    side = "Right-handed" if metrics.handedness == "right" else "Left-handed"
    camera = "side view" if metrics.view == "side" else "front view"
    lines = [
        "# Swing Coach",
        "",
        f"{side} · {camera} · {analysis.pose_source}",
        "",
        "## Measurements",
        "",
        "| Measurement | Value | Read |",
        "| --- | --- | --- |",
    ]
    for item in metrics.assessments:
        lines.append(f"| {item.label} | {item.display_value} | {item.status_label} |")
    lines.extend(["", "### Phases", ""])
    for name, mark in metrics.phases.as_dict(metrics.fps).items():
        lines.append(f"- {name}: {mark['time_s']:.2f}s (frame {mark['frame']})")
    if metrics.notes:
        lines.extend(["", "### Notes", ""])
        lines.extend(f"- {note}" for note in metrics.notes)
    source = "Grok" if report.source == "grok" else "Local notes"
    if report.model:
        source = f"{source} ({report.model})"
    lines.extend(["", "## Report", "", f"Source: {source}", ""])
    if report.notice:
        lines.extend([report.notice, ""])
    if report.error:
        lines.extend([f"Grok could not finish the report: {report.error}", ""])
    lines.extend([report.summary, ""])
    for cue in report.cues:
        lines.extend(
            [
                f"### {cue.priority}. {cue.title}",
                "",
                f"**What we saw.** {cue.what_we_saw}",
                "",
                f"**Cue.** {cue.cue}",
                "",
                f"**Drill.** {cue.drill}",
                "",
            ]
        )
    lines.append(
        "The video stayed on this machine. A Grok report, when you ask for one, "
        "sends four still frames and these numbers to xAI."
    )
    lines.append("")
    return "\n".join(lines)


def one_line(metrics: SwingMetrics) -> str:
    parts: list[str] = []
    for key in ("stride_ratio", "head_drift_ratio", "separation_index", "attack_angle_deg"):
        item = metrics.assessment(key)
        if item is None or item.value is None:
            continue
        parts.append(f"{item.short} {item.display_value} ({item.status_label})")
    timing = " · ".join(
        f"{name} {mark['time_s']:.2f}s"
        for name, mark in metrics.phases.as_dict(metrics.fps).items()
    )
    return " · ".join(parts) + "\n" + timing


def _choose(assessments: list[Assessment]) -> list[Assessment]:
    problems = [item for item in assessments if item.status in {"low", "high"}]
    problems.sort(key=_severity, reverse=True)
    keeps = [item for item in assessments if item.status == "in_range"]
    ordered = problems + keeps
    chosen: list[Assessment] = []
    used: set[str] = set()
    for item in ordered:
        if item.key in used:
            continue
        partner = PARTNERS.get(item.key)
        if partner and partner in used and item.status in {"low", "high"}:
            # Skip a second way of saying the same leak. A "keep" can still fill a slot.
            continue
        chosen.append(item)
        used.add(item.key)
        if partner and item.status in {"low", "high"}:
            used.add(partner)
        if len(chosen) == 3:
            break
    return chosen


def _severity(item: Assessment) -> float:
    if item.value is None or item.status not in {"low", "high"}:
        return 0.0
    low, high = item.low, item.high
    if item.status == "low" and low is not None:
        span = abs(high - low) if high is not None else max(abs(low), 1e-6)
        return (low - item.value) / span
    if item.status == "high" and high is not None:
        span = abs(high - low) if low is not None else max(abs(high), 1e-6)
        return (item.value - high) / span
    return 1.0


def _summary(assessments: list[Assessment]) -> str:
    problems = [item for item in assessments if item.status in {"low", "high"}]
    problems.sort(key=_severity, reverse=True)
    if not problems:
        return (
            "Nothing here is outside the usual range. "
            "The notes below are reminders to keep what already looks sound."
        )
    if len(problems) == 1:
        return problems[0].summary
    return (
        f"Start with the {problems[0].short.lower()}, then the {problems[1].short.lower()}. "
        "The three notes below are in that order."
    )
