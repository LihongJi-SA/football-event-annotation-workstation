from __future__ import annotations

import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from app.video import PyAVVideoDecoder, VideoDecodeError, elapsed_seconds
from app.video.decoder import DEFAULT_DECODER_THREAD_LIMIT, decoder_thread_count
from tests.conftest import (
    SYNTHETIC_FPS,
    SYNTHETIC_FRAMES,
    SYNTHETIC_HEIGHT,
    SYNTHETIC_WIDTH,
    level_for_frame,
)

TICKS_PER_FRAME = 15360 // SYNTHETIC_FPS


def test_decoder_thread_count_is_bounded_to_reserve_cpu_for_processing() -> None:
    assert decoder_thread_count(1) == 1
    assert decoder_thread_count(2) == 2
    assert decoder_thread_count(DEFAULT_DECODER_THREAD_LIMIT) == DEFAULT_DECODER_THREAD_LIMIT
    assert decoder_thread_count(64) == DEFAULT_DECODER_THREAD_LIMIT


def frame_level(frame) -> float:
    return float(frame.rgb.mean())


def test_metadata_matches_synthetic_video(synthetic_video: Path) -> None:
    with PyAVVideoDecoder() as decoder:
        decoder.open(synthetic_video)
        metadata = decoder.metadata()

    assert metadata.width == SYNTHETIC_WIDTH
    assert metadata.height == SYNTHETIC_HEIGHT
    assert metadata.codec == "mpeg4"
    assert metadata.frame_rate == Fraction(SYNTHETIC_FPS, 1)
    assert metadata.time_base == Fraction(1, 15360)
    assert metadata.first_frame_pts == 0
    assert metadata.first_frame_time == 0.0
    assert metadata.start_time == 0.0
    assert metadata.frame_count == SYNTHETIC_FRAMES
    assert metadata.has_audio is False
    assert metadata.duration == pytest.approx(SYNTHETIC_FRAMES / SYNTHETIC_FPS, abs=1e-3)


def test_read_next_frame_walks_all_frames(synthetic_video: Path) -> None:
    with PyAVVideoDecoder() as decoder:
        decoder.open(synthetic_video)
        frames = []
        while (frame := decoder.read_next_frame()) is not None:
            frames.append(frame)
        assert decoder.read_next_frame() is None

    assert len(frames) == SYNTHETIC_FRAMES
    assert [frame.index for frame in frames] == list(range(SYNTHETIC_FRAMES))
    assert frames[0].elapsed == 0.0
    assert frames[0].pts == 0
    assert frames[0].rgb.shape == (SYNTHETIC_HEIGHT, SYNTHETIC_WIDTH, 3)
    assert frames[0].rgb.dtype == np.uint8
    for index in (1, 15, 44):
        assert frames[index].elapsed == pytest.approx(index / SYNTHETIC_FPS, abs=1e-6)
    assert frame_level(frames[30]) == pytest.approx(level_for_frame(30), abs=15)


def test_seek_to_frame_lands_on_exact_frame_across_keyframes(synthetic_video: Path) -> None:
    targets = [0, 5, 10, 11, 14, 15, 29, 30, 39, 44]
    with PyAVVideoDecoder() as decoder:
        decoder.open(synthetic_video)
        for target in targets:
            frame = decoder.seek_to_frame(target)
            assert frame is not None
            assert frame.index == target
            assert frame.pts == target * TICKS_PER_FRAME
            assert frame.elapsed == pytest.approx(target / SYNTHETIC_FPS, abs=1e-6)
            assert frame_level(frame) == pytest.approx(level_for_frame(target), abs=15)
            assert decoder.current_frame_index == target


def test_seek_to_frame_then_read_next(synthetic_video: Path) -> None:
    with PyAVVideoDecoder() as decoder:
        decoder.open(synthetic_video)
        assert decoder.seek_to_frame(20).index == 20
        assert decoder.read_next_frame().index == 21
        assert decoder.read_next_frame().index == 22
        assert decoder.seek_to_frame(3).index == 3
        assert decoder.read_next_frame().index == 4


def test_seek_to_timestamp_returns_first_frame_at_or_after_timestamp(synthetic_video: Path) -> None:
    with PyAVVideoDecoder() as decoder:
        decoder.open(synthetic_video)
        assert decoder.seek_to_timestamp(0.0).index == 0
        assert decoder.seek_to_timestamp(0.5).index == 15
        assert decoder.seek_to_timestamp(0.51).index == 16
        assert decoder.seek_to_timestamp(1.4).index == 42
        assert decoder.seek_to_timestamp(1.5) is None
        assert decoder.seek_to_timestamp(10.0) is None


def test_seek_bounds_raise(synthetic_video: Path) -> None:
    with PyAVVideoDecoder() as decoder:
        decoder.open(synthetic_video)
        with pytest.raises(IndexError):
            decoder.seek_to_frame(-1)
        with pytest.raises(IndexError):
            decoder.seek_to_frame(SYNTHETIC_FRAMES)
        with pytest.raises(ValueError):
            decoder.seek_to_timestamp(-0.1)


def test_close_is_idempotent_and_invalidates_decoder(synthetic_video: Path) -> None:
    decoder = PyAVVideoDecoder()
    decoder.open(synthetic_video)
    decoder.close()
    decoder.close()
    with pytest.raises(VideoDecodeError):
        decoder.metadata()
    with pytest.raises(VideoDecodeError):
        decoder.read_next_frame()


def test_open_missing_or_non_video_raises(tmp_path: Path) -> None:
    decoder = PyAVVideoDecoder()
    with pytest.raises(VideoDecodeError):
        decoder.open(tmp_path / "missing.mp4")
    text_file = tmp_path / "not_video.mp4"
    text_file.write_text("not a video", encoding="utf-8")
    with pytest.raises(VideoDecodeError):
        decoder.open(text_file)


def test_reopen_after_failure_and_after_success(synthetic_video: Path, tmp_path: Path) -> None:
    decoder = PyAVVideoDecoder()
    decoder.open(synthetic_video)
    assert decoder.read_next_frame().index == 0
    decoder.open(synthetic_video)
    assert decoder.metadata().frame_count == SYNTHETIC_FRAMES
    assert decoder.read_next_frame().index == 0
    decoder.close()
    with pytest.raises(VideoDecodeError):
        decoder.open(tmp_path / "missing.mp4")
    decoder.open(synthetic_video)
    assert decoder.seek_to_frame(12).index == 12
    decoder.close()


def test_elapsed_seconds_handles_nonzero_and_negative_first_pts() -> None:
    time_base = Fraction(1, 15360)
    assert elapsed_seconds(2560, 2560, time_base) == 0.0
    assert elapsed_seconds(2560 + 512 * 15, 2560, time_base) == pytest.approx(0.5)
    assert elapsed_seconds(-3072 + 512 * 30, -3072, time_base) == pytest.approx(1.0)
    assert elapsed_seconds(-3072, -3072, time_base) == 0.0


@pytest.mark.skipif(
    not os.environ.get("FOOTBALL_TEST_VIDEO"),
    reason="set FOOTBALL_TEST_VIDEO to a real match video for integration checks",
)
def test_real_match_video_integration() -> None:
    video_path = Path(os.environ["FOOTBALL_TEST_VIDEO"])
    with PyAVVideoDecoder() as decoder:
        decoder.open(video_path)
        metadata = decoder.metadata()
        assert metadata.width > 0 and metadata.height > 0
        assert metadata.frame_count and metadata.frame_count > 1000
        first = decoder.read_next_frame()
        assert first is not None
        assert first.index == 0
        assert first.elapsed == 0.0
        target = min(1000, metadata.frame_count - 1)
        sought = decoder.seek_to_frame(target)
        assert sought is not None
        assert sought.index == target
        assert sought.pts == metadata.first_frame_pts + round(
            target * (1 / metadata.frame_rate / metadata.time_base)
        )
        second = decoder.read_next_frame()
        assert second is not None and second.index == target + 1
        by_time = decoder.seek_to_timestamp(10.0)
        assert by_time is not None
        assert by_time.elapsed >= 10.0
        assert by_time.elapsed < 10.0 + float(1 / metadata.frame_rate) + 1e-6
