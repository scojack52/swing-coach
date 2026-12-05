"""A small local page. The video stays on this machine."""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from swingcoach.env import load_dotenv
from swingcoach.errors import SwingCoachError
from swingcoach.grok_coach import GrokConfig
from swingcoach.models import Analysis
from swingcoach.pipeline import analyze_demo, analyze_video
from swingcoach.video_io import write_mp4

load_dotenv()

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 40 * 1024 * 1024
_VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".webm", ".avi"}

app = FastAPI(title="Swing Coach")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    config = GrokConfig.from_env()
    return {
        "ok": True,
        "grok_configured": config is not None,
        "model": config.model if config is not None else None,
    }


@app.post("/api/demo")
def demo(
    pattern: str = Form("steady"),
    handedness: str = Form("right"),
    use_grok: bool = Form(False),
) -> JSONResponse:
    analysis = analyze_demo(pattern, handedness=handedness, want_grok=use_grok)
    return JSONResponse(_payload(analysis))


@app.post("/api/analyze")
def analyze(
    file: UploadFile = File(...),
    handedness: str = Form("right"),
    view: str = Form("side"),
    use_grok: bool = Form(False),
) -> JSONResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in _VIDEO_SUFFIXES:
        raise SwingCoachError("Use an mp4, mov, or webm from the phone.")
    raw = file.file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise SwingCoachError("That video is larger than 40 MB. Trim it to the swing.")
    if not raw:
        raise SwingCoachError("That upload was empty.")
    with tempfile.TemporaryDirectory(prefix="swingcoach-upload-") as temp:
        source = Path(temp) / f"upload{suffix}"
        source.write_bytes(raw)
        analysis = analyze_video(
            source,
            handedness=handedness,
            view=view,
            want_grok=use_grok,
        )
    return JSONResponse(_payload(analysis))


@app.exception_handler(SwingCoachError)
def handle_swing_error(_request, exc: SwingCoachError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def _payload(analysis: Analysis) -> dict:
    with tempfile.TemporaryDirectory(prefix="swingcoach-out-") as temp:
        video_path = Path(temp) / "overlay.mp4"
        write_mp4(video_path, analysis.overlay_frames, analysis.fps)
        video_b64 = base64.b64encode(video_path.read_bytes()).decode("ascii")
    return {
        "pose_source": analysis.pose_source,
        "metrics": analysis.metrics.to_dict(),
        "report": analysis.report.to_dict(),
        "key_frames": {
            name: base64.b64encode(blob).decode("ascii")
            for name, blob in analysis.key_jpegs.items()
        },
        "overlay_video_base64": video_b64,
    }
