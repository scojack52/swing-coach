"""Pose estimation with MediaPipe's Pose Landmarker.

The lite model is downloaded on first use into the user cache (about 6 MB).
It is Apache-2.0, the same license as MediaPipe, and it is not committed here.
A video is walked in VIDEO mode so the tracker can hold the hitter across frames.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from swingcoach.errors import PoseError
from swingcoach.models import PoseSequence

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_NAME = "pose_landmarker_lite.task"


def model_cache_path() -> Path:
    return Path.home() / ".cache" / "swingcoach" / MODEL_NAME


def ensure_model(dest: Path | None = None) -> Path:
    """Return a local copy of the pose landmarker, downloading it if needed."""
    path = dest if dest is not None else model_cache_path()
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, temporary)
    except OSError as exc:
        raise PoseError(
            "Could not download the pose model. Check the network, or set the file aside "
            f"and pass it in. The model lives at {MODEL_URL}"
        ) from exc
    temporary.replace(path)
    return path


class PoseEstimator:
    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path

    def estimate(
        self,
        frames: list[np.ndarray],
        fps: float,
        handedness: str,
        view: str,
    ) -> PoseSequence:
        if not frames:
            raise PoseError("There were no frames to look at.")
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import (
                PoseLandmarker,
                PoseLandmarkerOptions,
                RunningMode,
            )
        except ImportError as exc:
            raise PoseError(
                "MediaPipe is not installed, so a real video cannot be read. "
                "The synthetic demo still runs without it."
            ) from exc

        model_path = self.model_path or ensure_model()
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        height, width = frames[0].shape[:2]
        landmarks = np.zeros((len(frames), 33, 3), dtype=float)
        try:
            landmarker = PoseLandmarker.create_from_options(options)
        except OSError as exc:
            raise PoseError(
                "MediaPipe could not load a system graphics library. "
                "On Ubuntu or Debian, install them with: sudo apt install libegl1 libgl1"
            ) from exc
        last_timestamp = -1
        try:
            for index, frame in enumerate(frames):
                timestamp = int(round(index * 1000.0 / fps))
                if timestamp <= last_timestamp:
                    timestamp = last_timestamp + 1
                last_timestamp = timestamp
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, timestamp)
                if not result.pose_landmarks:
                    continue
                pose = result.pose_landmarks[0]
                for joint, landmark in enumerate(pose):
                    landmarks[index, joint, 0] = landmark.x
                    landmarks[index, joint, 1] = landmark.y
                    landmarks[index, joint, 2] = landmark.visibility
        finally:
            landmarker.close()

        return PoseSequence(
            landmarks=landmarks,
            fps=fps,
            width=width,
            height=height,
            handedness=handedness,
            view=view,
            source="mediapipe",
        )
