from __future__ import annotations

import numpy as np
import pytest

from app.video.decoder import DecodedFrame
from app.video.frame_cache import FrameCache


def make_frame(index: int, width: int = 4, height: int = 3) -> DecodedFrame:
    rgb = np.full((height, width, 3), index, dtype=np.uint8)
    return DecodedFrame(
        index=index,
        pts=index,
        pts_time=index / 30.0,
        elapsed=index / 30.0,
        width=width,
        height=height,
        rgb=rgb,
    )


def test_cache_evicts_least_recently_used_by_count() -> None:
    cache = FrameCache(max_frames=2, max_bytes=1024 * 1024)
    frame_bytes = make_frame(0).rgb.nbytes
    cache.put(make_frame(0))
    cache.put(make_frame(1))
    assert cache.indices() == [0, 1]
    cache.put(make_frame(2))
    assert cache.indices() == [1, 2]
    assert cache.bytes_used == 2 * frame_bytes

    assert cache.get(1) is not None
    cache.put(make_frame(3))
    assert cache.indices() == [1, 3]
    assert 2 not in cache
    assert cache.get(2) is None
    assert cache.bytes_used == 2 * frame_bytes


def test_cache_evicts_by_byte_budget() -> None:
    frame_bytes = make_frame(0).rgb.nbytes
    cache = FrameCache(max_frames=10, max_bytes=frame_bytes * 2)
    cache.put(make_frame(0))
    cache.put(make_frame(1))
    cache.put(make_frame(2))
    assert cache.indices() == [1, 2]
    assert cache.bytes_used == frame_bytes * 2

    cache.put(make_frame(2))
    assert len(cache) == 2
    assert cache.bytes_used == frame_bytes * 2


def test_cache_rejects_frame_larger_than_byte_budget() -> None:
    frame_bytes = make_frame(0).rgb.nbytes
    cache = FrameCache(max_frames=4, max_bytes=frame_bytes - 1)
    cache.put(make_frame(0))
    assert len(cache) == 0
    assert cache.bytes_used == 0


def test_cache_clear_and_validation() -> None:
    cache = FrameCache(max_frames=2)
    cache.put(make_frame(0))
    cache.clear()
    assert len(cache) == 0
    assert cache.bytes_used == 0

    with pytest.raises(ValueError):
        FrameCache(max_frames=0)
    with pytest.raises(ValueError):
        FrameCache(max_bytes=0)
