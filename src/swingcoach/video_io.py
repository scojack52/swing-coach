"""Read and write video through ffmpeg so phone clips and browser playback both work.

OpenCV's default mp4 writer often produces a file Chrome will not play. ffmpeg's
H.264 in yuv420p will. Phone movies are also run through ffmpeg first so rotation
is applied and the pose model sees a reasonable size.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from swingcoach.errors import VideoError


def require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise VideoError(
            "ffmpeg is not installed. Swing Coach uses it to read phone video and to write the overlay."
        )
    return path


def transcode(
    source: Path,
    dest: Path,
    *,
    max_width: int = 640,
    fps: int = 15,
    max_seconds: float = 8,
) -> None:
    """Make a short, upright, even-sized H.264 clip the pose model can walk."""
    ffmpeg = require_ffmpeg()
    # min(width) keeps small clips from being upscaled. -2 keeps the height even.
    video_filter = f"scale='min({max_width},iw)':-2,fps={fps}"
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-t",
        str(max_seconds),
        "-vf",
        video_filter,
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    _run(command, "Could not read that video. Try an mp4 or mov export from the phone.")


def read_video(path: Path, max_frames: int = 150) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoError(f"Could not open {path.name}.")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise VideoError("That video had no frames.")
    if fps <= 1:
        fps = 30.0
    return frames, fps


def write_mp4(path: Path, frames: list[np.ndarray], fps: float) -> None:
    if not frames:
        raise VideoError("There were no frames to write.")
    ffmpeg = require_ffmpeg()
    height, width = frames[0].shape[:2]
    width -= width % 2
    height -= height % 2
    if width < 2 or height < 2:
        raise VideoError("The frames were too small to write a video.")
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.4f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    payload = b"".join(frame[:height, :width].tobytes() for frame in frames)
    _run(command, "Could not write the overlay video.", ffmpeg_input=payload)


def encode_jpeg(frame_bgr: np.ndarray, quality: int = 85) -> bytes:
    ok, encoded = cv2.imencode(
        ".jpg",
        frame_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise VideoError("Could not encode a still frame.")
    return encoded.tobytes()


def _run(command: list[str], fallback: str, ffmpeg_input: bytes | None = None) -> None:
    try:
        completed = subprocess.run(
            command,
            input=ffmpeg_input,
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise VideoError(fallback) from exc
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip().splitlines()
        tail = detail[-1] if detail else fallback
        raise VideoError(f"{fallback} {tail}")
