"""Guards for a repo that must not hold secrets or footage of kids."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {
    ".git",
    ".venv",
    "venv",
    "swingcoach-out",
    ".models",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
}
VIDEO = {".mp4", ".mov", ".m4v", ".avi", ".webm", ".mkv"}


def test_no_video_files_in_the_tree():
    found = [
        path
        for path in ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO and not _skipped(path)
    ]
    assert found == []


def test_no_api_keys_in_the_tree():
    pattern = re.compile(r"xai-[A-Za-z0-9]{16,}")
    hits = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or _skipped(path):
            continue
        if path.suffix.lower() not in {
            ".py",
            ".md",
            ".toml",
            ".yml",
            ".yaml",
            ".example",
            ".txt",
            ".json",
        }:
            if path.name not in {".env.example", ".gitignore"}:
                continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if pattern.search(text):
            hits.append(path)
    assert hits == []


def test_env_example_is_blank():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("XAI_API_KEY="):
            assert line.strip() == "XAI_API_KEY="
            return
    raise AssertionError("XAI_API_KEY is missing from .env.example")


def test_license_is_mit():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in text
    assert "Scott Jackson" in text


def _skipped(path: Path) -> bool:
    return any(part in SKIP for part in path.parts)
