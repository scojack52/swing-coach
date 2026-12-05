"""Ask a vision-capable Grok model for exactly three coaching cues.

The call is OpenAI-compatible chat completions:

    POST {XAI_BASE_URL}/chat/completions

The body carries the measurements as text and four JPEG stills (load, stride,
contact, finish) as data URLs. The numbers are computed on this machine.
Grok's job is the words. If the reply is not three complete cues, we ask once
more. Tests pass an ``httpx.Client`` with a mock transport and never touch
the network.
"""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass

import httpx

from swingcoach.errors import GrokError
from swingcoach.ideal import band_glossary
from swingcoach.models import CoachingReport, Cue

DEFAULT_MODEL = "grok-4.7"
DEFAULT_BASE_URL = "https://api.x.ai/v1"
_PHASES = ("load", "stride", "contact", "finish")


@dataclass
class GrokConfig:
    api_key: str
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL

    @classmethod
    def from_env(cls) -> GrokConfig | None:
        key = os.environ.get("XAI_API_KEY", "").strip()
        if not key:
            return None
        model = os.environ.get("XAI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
        base_url = os.environ.get("XAI_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
        return cls(api_key=key, model=model, base_url=base_url.rstrip("/"))


class GrokCoach:
    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._client = client

    def write_report(self, metrics: dict, key_frames: dict[str, bytes]) -> CoachingReport:
        missing = [name for name in _PHASES if name not in key_frames]
        if missing:
            raise GrokError(f"Missing stills for: {', '.join(missing)}.")
        messages = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": build_user_content(metrics, key_frames)},
        ]
        reply = self._complete(messages)
        try:
            return _report_from_text(reply, self.model)
        except GrokError:
            messages.append({"role": "assistant", "content": reply[:1500]})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "That was not usable. Return only one JSON object with a summary "
                        "and exactly three cues. Each cue needs title, what_we_saw, cue, and drill."
                    ),
                }
            )
            second = self._complete(messages)
            return _report_from_text(second, self.model)

    def _complete(self, messages: list[dict]) -> str:
        payload = {"model": self.model, "messages": messages, "stream": False}
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=httpx.Timeout(180.0))
        try:
            try:
                response = client.post(url, json=payload, headers=headers)
            except httpx.TimeoutException as exc:
                raise GrokError(
                    "Grok took too long to answer. The measurements are still here."
                ) from exc
            except httpx.HTTPError as exc:
                raise GrokError(
                    "Could not reach the Grok API. The measurements are still here."
                ) from exc
        finally:
            if owns_client:
                client.close()
        if response.status_code == 401:
            raise GrokError("Grok rejected the API key (HTTP 401). Check XAI_API_KEY.")
        if response.status_code == 429:
            raise GrokError(
                "Grok is rate limiting requests right now (HTTP 429). Try again in a minute."
            )
        if response.status_code >= 400:
            detail = response.text[:240].replace("\n", " ")
            raise GrokError(f"Grok returned HTTP {response.status_code}. {detail}")
        try:
            body = response.json()
            message = body["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise GrokError("Grok's reply did not include a message.") from exc
        text = _message_text(message)
        if not text.strip():
            raise GrokError("Grok returned an empty message.")
        return text


def build_user_content(metrics: dict, key_frames: dict[str, bytes]) -> list[dict]:
    """The user message: measurements first, then the four labeled stills."""
    payload = {
        "handedness": metrics.get("handedness"),
        "view": metrics.get("view"),
        "fps": metrics.get("fps"),
        "pose_coverage": metrics.get("pose_coverage"),
        "sequence_ok": metrics.get("sequence_ok"),
        "phases": metrics.get("phases"),
        "values": metrics.get("values"),
        "extra": metrics.get("extra"),
        "notes": metrics.get("notes"),
        "assessments": [
            {
                "key": item.get("key"),
                "value": item.get("value"),
                "unit": item.get("unit"),
                "status": item.get("status"),
                "summary": item.get("summary"),
            }
            for item in metrics.get("assessments", [])
        ],
    }
    intro = (
        "Here is one swing from a youth or high-school player. "
        "The camera view and the numbers were measured on this machine from a phone video. "
        "Trust the numbers over a hunch from the pictures. Use the pictures to phrase the cue.\n\n"
        f"{band_glossary()}\n\n"
        "Measurements:\n"
        f"{json.dumps(payload, indent=2)}\n\n"
        "Write exactly three cues, ordered by priority. Each cue is about a different part of the swing. "
        "Priority 1 is the biggest leak. If nothing is outside the usual range, priority 1 protects "
        "the most important strength and the other two are small reminders still grounded in these "
        "numbers. Do not invent a flaw. Do not spend a cue on filming unless pose_coverage is under "
        "0.6 or a measurement you need is unknown.\n\n"
        "Return only JSON in this shape:\n"
        "{\n"
        '  "summary": "two sentences at most",\n'
        '  "cues": [\n'
        '    {"priority": 1, "title": "", "what_we_saw": "", "cue": "", "drill": ""},\n'
        '    {"priority": 2, "title": "", "what_we_saw": "", "cue": "", "drill": ""},\n'
        '    {"priority": 3, "title": "", "what_we_saw": "", "cue": "", "drill": ""}\n'
        "  ]\n"
        "}\n"
        "what_we_saw ties the cue to one measurement, in plain language. "
        "cue is one sentence the player can say to themselves. "
        "drill uses a bat and a ball or a tee, in a backyard or a cage, and includes a rep count. "
        "No jargon (no X-factor, pelvis, kinematic sequence, rotational velocity). "
        "Do not comment on body size, clothes, or the room. Do not diagnose pain or injury."
    )
    content: list[dict] = [{"type": "text", "text": intro}]
    for name in _PHASES:
        content.append({"type": "text", "text": f"This still is the {name} frame."})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _data_url(key_frames[name]), "detail": "auto"},
            }
        )
    content.append({"type": "text", "text": "Return only the JSON object."})
    return content


def parse_coaching_report(text: str, model: str | None) -> CoachingReport:
    payload = _extract_json(text)
    summary = str(payload.get("summary", "")).strip()
    cues_raw = payload.get("cues")
    if not summary:
        raise GrokError("Grok's report was missing the summary.")
    if not isinstance(cues_raw, list) or len(cues_raw) != 3:
        raise GrokError("Grok's report did not contain exactly three cues.")
    cues: list[Cue] = []
    for index, raw in enumerate(cues_raw, start=1):
        if not isinstance(raw, dict):
            raise GrokError(f"Cue {index} was not an object.")
        fields = {
            "title": str(raw.get("title", "")).strip(),
            "what_we_saw": str(raw.get("what_we_saw", "")).strip(),
            "cue": str(raw.get("cue", "")).strip(),
            "drill": str(raw.get("drill", "")).strip(),
        }
        missing = [name for name, value in fields.items() if not value]
        if missing:
            raise GrokError(f"Cue {index} is missing {', '.join(missing)}.")
        cues.append(Cue(priority=index, **fields))
    return CoachingReport(source="grok", model=model, summary=summary, cues=cues)


def _report_from_text(text: str, model: str) -> CoachingReport:
    try:
        return parse_coaching_report(text, model)
    except GrokError:
        raise
    except (TypeError, ValueError) as exc:
        raise GrokError("Grok's reply was not the JSON report we asked for.") from exc


def _extract_json(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise GrokError("Grok's reply was not JSON.") from None
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise GrokError("Grok's reply was not JSON.") from exc
    if not isinstance(payload, dict):
        raise GrokError("Grok's reply was not a JSON object.")
    return payload


def _message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
        return "\n".join(part for part in parts if part)
    return ""


def _data_url(jpeg: bytes) -> str:
    encoded = base64.b64encode(jpeg).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


_SYSTEM = (
    "You are a youth baseball hitting coach writing to a player who is about 10 to 18. "
    "You explain things in plain words they can use at the next practice. "
    "You are encouraging and specific. You never diagnose injuries, never comment on "
    "body size or appearance, and never invent a flaw the measurements do not support. "
    "If a measurement is in range, treat it as a strength. The numbers were computed "
    "on the coach's machine from a phone video. They are coaching estimates from a "
    "2D camera, not a lab test."
)
