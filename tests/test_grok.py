"""The Grok client is tested with a fake HTTP transport. No network."""

from __future__ import annotations

import json

import httpx
import pytest

from swingcoach.errors import GrokError
from swingcoach.grok_coach import (
    GrokCoach,
    GrokConfig,
    build_user_content,
    parse_coaching_report,
)

GOOD = {
    "summary": "The stride got long and the head went with it. The finish still turns through.",
    "cues": [
        {
            "priority": 9,
            "title": "Shorten the step",
            "what_we_saw": "The front foot traveled a long way.",
            "cue": "Land closer.",
            "drill": "8 freezes, then 8 tee swings.",
        },
        {
            "title": "Quiet head",
            "what_we_saw": "The head slid toward the pitcher.",
            "cue": "Keep the head still.",
            "drill": "8 tee swings with a still helmet.",
        },
        {
            "title": "Level the barrel",
            "what_we_saw": "The hands chopped down.",
            "cue": "Match the ball.",
            "drill": "8 line drives off a tee.",
        },
    ],
}

METRICS = {
    "handedness": "right",
    "view": "side",
    "fps": 30,
    "pose_coverage": 1,
    "sequence_ok": True,
    "phases": {},
    "values": {"stride_ratio": 1.62},
    "extra": {},
    "notes": [],
    "assessments": [
        {
            "key": "stride_ratio",
            "value": 1.62,
            "unit": "torsos",
            "status": "high",
            "summary": "The stride got long.",
        }
    ],
}
FRAMES = {name: b"\xff\xd8\xff\xd9" for name in ("load", "stride", "contact", "finish")}


def _response(payload) -> httpx.Response:
    if isinstance(payload, str):
        content = payload
    else:
        content = json.dumps(payload)
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_config_ignores_a_blank_key(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "   ")
    assert GrokConfig.from_env() is None


def test_build_user_content_sends_four_stills_and_the_numbers():
    content = build_user_content(METRICS, FRAMES)
    images = [part for part in content if part["type"] == "image_url"]
    assert len(images) == 4
    assert images[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    text = " ".join(part["text"] for part in content if part["type"] == "text")
    assert "exactly three" in text
    assert "1.62" in text
    assert "XAI_API_KEY" not in text


def test_parse_fenced_json_and_renumbers_priorities():
    fenced = "Sure.\n```json\n" + json.dumps(GOOD) + "\n```"
    report = parse_coaching_report(fenced, "grok-4.7")
    assert report.source == "grok"
    assert [cue.priority for cue in report.cues] == [1, 2, 3]
    assert report.cues[0].drill.startswith("8 freezes")


def test_parse_rejects_two_cues():
    payload = dict(GOOD)
    payload["cues"] = GOOD["cues"][:2]
    with pytest.raises(GrokError, match="exactly three"):
        parse_coaching_report(json.dumps(payload), "grok-4.7")


def test_write_report_posts_chat_completions_and_retries(monkeypatch):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["model"] == "grok-4.7"
        assert "super-secret" not in request.content.decode()
        if calls["n"] == 1:
            return _response("I would rather chat.")
        return _response(GOOD)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    coach = GrokCoach(
        api_key="test-key",
        model="grok-4.7",
        base_url="https://api.x.ai/v1",
        client=client,
    )
    report = coach.write_report(METRICS, FRAMES)
    assert calls["n"] == 2
    assert report.model == "grok-4.7"
    assert len(report.cues) == 3
    client.close()


def test_unauthorized_does_not_echo_the_key():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="bad key")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    coach = GrokCoach(api_key="super-secret-value", client=client)
    with pytest.raises(GrokError, match="401") as caught:
        coach.write_report(METRICS, FRAMES)
    assert "super-secret-value" not in str(caught.value)
    client.close()
