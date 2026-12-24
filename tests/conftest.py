from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import av
import numpy as np
import pytest

SYNTHETIC_FPS = 30
SYNTHETIC_FRAMES = 45
SYNTHETIC_WIDTH = 64
SYNTHETIC_HEIGHT = 48
SYNTHETIC_GOP = 10


def level_for_frame(index: int) -> int:
    return 4 + index * 5


def encode_synthetic_video(
    path: Path, frames: int = SYNTHETIC_FRAMES, gop: int = SYNTHETIC_GOP
) -> Path:
    container = av.open(str(path), mode="w")
    try:
        stream = container.add_stream("mpeg4", rate=SYNTHETIC_FPS)
        stream.width = SYNTHETIC_WIDTH
        stream.height = SYNTHETIC_HEIGHT
        stream.pix_fmt = "yuv420p"
        stream.options = {"g": str(gop), "qscale": "2"}
        for index in range(frames):
            level = level_for_frame(index)
            image = np.full((SYNTHETIC_HEIGHT, SYNTHETIC_WIDTH, 3), level, dtype=np.uint8)
            video_frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            video_frame.pts = index
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    finally:
        container.close()
    return path


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    return encode_synthetic_video(tmp_path / "synthetic.mp4")


@pytest.fixture(autouse=True)
def isolated_shortcuts_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "shortcuts.json"
    monkeypatch.setattr("app.main_window.SHORTCUTS_PATH", path)
    return path


@pytest.fixture(autouse=True)
def isolated_match_library_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "match_queue_library.json"
    monkeypatch.setattr("app.main_window.MATCH_LIBRARY_SETTINGS_PATH", path)
    return path
