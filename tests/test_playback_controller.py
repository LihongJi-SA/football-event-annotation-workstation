from __future__ import annotations

import os
from pathlib import Path

import pytest
from PySide6.QtCore import QThread

from app.video.playback_controller import FramePresentation, PlaybackController
from app.video.time_mapping import HalfTimeline
from tests.conftest import (
    SYNTHETIC_FPS,
    SYNTHETIC_FRAMES,
    SYNTHETIC_HEIGHT,
    SYNTHETIC_WIDTH,
    level_for_frame,
)


def test_decode_thread_runs_at_low_priority() -> None:
    controller = PlaybackController()
    try:
        assert controller._thread.priority() == QThread.Priority.LowPriority
    finally:
        controller.shutdown()


def test_open_emits_metadata_and_first_frame(qtbot, synthetic_video: Path) -> None:
    controller = PlaybackController()
    frames: list[FramePresentation] = []
    errors: list[str] = []
    controller.frameDisplayed.connect(frames.append)
    controller.errorOccurred.connect(errors.append)
    try:
        controller.open_video(str(synthetic_video))
        qtbot.waitUntil(lambda: controller.metadata is not None and len(frames) >= 1, timeout=5000)
        assert errors == []
        metadata = controller.metadata
        assert metadata is not None
        assert metadata.frame_count == SYNTHETIC_FRAMES
        assert metadata.width == SYNTHETIC_WIDTH
        assert metadata.height == SYNTHETIC_HEIGHT
        assert frames[0].frame.index == 0
        assert frames[0].elapsed_ms == 0
        assert frames[0].match_ms == 0
        assert frames[0].half == 1
        assert frames[0].frame.rgb.shape == (SYNTHETIC_HEIGHT, SYNTHETIC_WIDTH, 3)
        assert controller.last_frame is frames[0].frame
    finally:
        controller.shutdown()


def test_open_missing_video_reports_error(qtbot, tmp_path: Path) -> None:
    controller = PlaybackController()
    errors: list[str] = []
    controller.errorOccurred.connect(errors.append)
    try:
        controller.open_video(str(tmp_path / "missing.mp4"))
        qtbot.waitUntil(lambda: len(errors) >= 1, timeout=3000)
        assert "not found" in errors[0].lower()
        assert controller.metadata is None
    finally:
        controller.shutdown()


def test_seek_stale_requests_and_frame_stepping(qtbot, synthetic_video: Path) -> None:
    controller = PlaybackController()
    frames: list[FramePresentation] = []
    controller.frameDisplayed.connect(frames.append)
    try:
        controller.open_video(str(synthetic_video))
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)

        frames.clear()
        controller.seek_to_frame(30)
        controller.seek_to_frame(5)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        qtbot.wait(100)
        assert frames[-1].frame.index == 5
        assert all(p.frame.index != 30 for p in frames)
        assert float(frames[-1].frame.rgb.mean()) == pytest.approx(level_for_frame(5), abs=15)
        assert frames[-1].elapsed_ms == pytest.approx(round(5 / SYNTHETIC_FPS * 1000), abs=1)

        frames.clear()
        controller.seek_to_frame(10)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        assert frames[-1].frame.index == 10
        assert float(frames[-1].frame.rgb.mean()) == pytest.approx(level_for_frame(10), abs=15)

        frames.clear()
        controller.step_frames(1)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        assert frames[-1].frame.index == 11
        assert float(frames[-1].frame.rgb.mean()) == pytest.approx(level_for_frame(11), abs=15)

        frames.clear()
        controller.step_frames(-1)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        assert frames[-1].frame.index == 10

        frames.clear()
        controller.step_frames(-4)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        assert frames[-1].frame.index == 6
        assert float(frames[-1].frame.rgb.mean()) == pytest.approx(level_for_frame(6), abs=15)

        frames.clear()
        controller.seek_to_frame(0)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        frames.clear()
        controller.step_frames(-1)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        assert frames[-1].frame.index == 0
    finally:
        controller.shutdown()


def test_stale_timestamp_seek_is_ignored(qtbot, synthetic_video: Path) -> None:
    controller = PlaybackController()
    frames: list[FramePresentation] = []
    controller.frameDisplayed.connect(frames.append)
    try:
        controller.open_video(str(synthetic_video))
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        frames.clear()
        controller.seek_to_timestamp(1.4)
        controller.seek_to_timestamp(0.5)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        qtbot.wait(100)
        assert frames[-1].frame.index == 15
        assert all(p.frame.index != 42 for p in frames)
    finally:
        controller.shutdown()


def test_match_time_mapping_with_halves_and_anchor(qtbot, synthetic_video: Path) -> None:
    controller = PlaybackController()
    frames: list[FramePresentation] = []
    controller.frameDisplayed.connect(frames.append)
    try:
        controller.set_timeline(HalfTimeline.default_for_half(2))
        controller.open_video(str(synthetic_video))
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        assert frames[-1].half == 2
        assert frames[-1].match_ms == 45 * 60 * 1000

        frames.clear()
        target_match_ms = 45 * 60 * 1000 + 500
        controller.seek_to_match_time(target_match_ms)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        assert frames[-1].frame.index == 15
        assert frames[-1].elapsed_ms == 500
        assert frames[-1].match_ms == target_match_ms

        controller.set_timeline(HalfTimeline(half=1, anchor_ms=-3000))
        frames.clear()
        controller.seek_to_timestamp(0.5)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        assert frames[-1].half == 1
        assert frames[-1].match_ms == -2500

        frames.clear()
        controller.seek_to_match_time(-60_000)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        assert frames[-1].frame.index == 0
        assert frames[-1].match_ms == -3000
    finally:
        controller.shutdown()


def test_playback_advances_sequentially_and_pauses(qtbot, synthetic_video: Path) -> None:
    controller = PlaybackController()
    frames: list[FramePresentation] = []
    states: list[bool] = []
    speeds: list[float] = []
    controller.frameDisplayed.connect(frames.append)
    controller.playbackStateChanged.connect(states.append)
    controller.speedChanged.connect(speeds.append)
    try:
        controller.open_video(str(synthetic_video))
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        frames.clear()

        controller.set_speed(2.0)
        qtbot.waitUntil(lambda: bool(speeds) and speeds[-1] == pytest.approx(2.0), timeout=3000)
        controller.play()
        qtbot.waitUntil(lambda: len(frames) >= 8, timeout=5000)
        indices = [p.frame.index for p in frames]
        assert indices == list(range(1, len(frames) + 1))
        assert all(b > a for a, b in zip(indices, indices[1:], strict=False))
        assert states[0] is True
        assert controller.playing is True

        controller.pause()
        qtbot.waitUntil(lambda: not controller.playing, timeout=3000)
        assert states[-1] is False
        count = len(frames)
        qtbot.wait(100)
        assert len(frames) == count
    finally:
        controller.shutdown()


def test_playback_stops_at_end_and_restarts_from_start(qtbot, synthetic_video: Path) -> None:
    controller = PlaybackController()
    frames: list[FramePresentation] = []
    states: list[bool] = []
    controller.frameDisplayed.connect(frames.append)
    controller.playbackStateChanged.connect(states.append)
    try:
        controller.open_video(str(synthetic_video))
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        frames.clear()
        controller.set_speed(8.0)
        controller.play()
        qtbot.waitUntil(
            lambda: len(states) >= 2 and states[-1] is False and not controller.playing,
            timeout=8000,
        )
        assert states[0] is True
        assert [p.frame.index for p in frames] == list(range(1, SYNTHETIC_FRAMES))
        assert frames[-1].frame.index == SYNTHETIC_FRAMES - 1

        frames.clear()
        states.clear()
        controller.play()
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
        assert frames[0].frame.index == 0
        controller.pause()
        qtbot.waitUntil(lambda: not controller.playing, timeout=3000)
    finally:
        controller.shutdown()


def test_shutdown_is_idempotent_and_blocks_further_work(qtbot) -> None:
    controller = PlaybackController()
    controller.shutdown()
    controller.shutdown()
    controller.open_video("ignored.mp4")
    controller.seek_to_frame(0)
    controller.seek_to_timestamp(0.0)
    controller.seek_to_match_time(0)
    controller.step_frames(1)
    controller.play()
    controller.pause()
    controller.set_speed(2.0)


@pytest.mark.skipif(
    not os.environ.get("FOOTBALL_TEST_VIDEO"),
    reason="set FOOTBALL_TEST_VIDEO to a real match video to run this integration test",
)
def test_real_match_video_playback_integration(qtbot) -> None:
    video_path = os.environ["FOOTBALL_TEST_VIDEO"]
    controller = PlaybackController()
    frames: list[FramePresentation] = []
    states: list[bool] = []
    errors: list[str] = []
    controller.frameDisplayed.connect(frames.append)
    controller.playbackStateChanged.connect(states.append)
    controller.errorOccurred.connect(errors.append)
    try:
        controller.open_video(video_path)
        qtbot.waitUntil(lambda: controller.metadata is not None and len(frames) >= 1, timeout=15000)
        metadata = controller.metadata
        assert metadata is not None
        assert metadata.width > 0 and metadata.height > 0
        assert frames[-1].frame.index == 0
        assert errors == []

        target = min(1000, (metadata.frame_count or 1001) - 1)
        frames.clear()
        controller.seek_to_frame(target)
        qtbot.waitUntil(lambda: bool(frames) and frames[-1].frame.index == target, timeout=10000)
        assert frames[-1].frame.rgb.shape[:2] == (metadata.height, metadata.width)
        assert frames[-1].frame.rgb.nbytes <= 1920 * 1080 * 3

        frames.clear()
        controller.step_frames(1)
        qtbot.waitUntil(
            lambda: bool(frames) and frames[-1].frame.index == target + 1, timeout=10000
        )
        frames.clear()
        controller.step_frames(-1)
        qtbot.waitUntil(lambda: bool(frames) and frames[-1].frame.index == target, timeout=10000)

        controller.set_timeline(HalfTimeline.default_for_half(2))
        frames.clear()
        controller.seek_to_match_time(45 * 60 * 1000 + 10_000)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=10000)
        assert frames[-1].half == 2
        assert frames[-1].match_ms == 45 * 60 * 1000 + 10_000
        assert frames[-1].frame.index > 0

        frames.clear()
        states.clear()
        controller.play()
        qtbot.waitUntil(lambda: len(frames) >= 3, timeout=10000)
        controller.pause()
        qtbot.waitUntil(lambda: not controller.playing, timeout=5000)
        assert states[0] is True
        assert states[-1] is False
        indices = [p.frame.index for p in frames]
        assert indices == sorted(indices)
        assert len(set(indices)) == len(indices)
    finally:
        controller.shutdown()
