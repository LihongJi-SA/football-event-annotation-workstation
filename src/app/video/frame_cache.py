from __future__ import annotations

import threading
from collections import OrderedDict

from .decoder import DecodedFrame

DEFAULT_MAX_FRAMES = 12
DEFAULT_MAX_BYTES = 128 * 1024 * 1024


def frame_nbytes(frame: DecodedFrame) -> int:
    return int(frame.rgb.nbytes)


class FrameCache:
    def __init__(
        self,
        max_frames: int = DEFAULT_MAX_FRAMES,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        if max_frames < 1:
            raise ValueError("max_frames must be at least 1")
        if max_bytes < 1:
            raise ValueError("max_bytes must be at least 1")
        self.max_frames = max_frames
        self.max_bytes = max_bytes
        self._items: OrderedDict[int, DecodedFrame] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    @property
    def bytes_used(self) -> int:
        with self._lock:
            return self._bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __contains__(self, index: object) -> bool:
        with self._lock:
            return index in self._items

    def indices(self) -> list[int]:
        with self._lock:
            return list(self._items.keys())

    def get(self, index: int) -> DecodedFrame | None:
        with self._lock:
            frame = self._items.get(index)
            if frame is not None:
                self._items.move_to_end(index)
            return frame

    def put(self, frame: DecodedFrame) -> None:
        size = frame_nbytes(frame)
        with self._lock:
            existing = self._items.pop(frame.index, None)
            if existing is not None:
                self._bytes -= frame_nbytes(existing)
            self._items[frame.index] = frame
            self._bytes += size
            self._items.move_to_end(frame.index)
            while self._items and (
                len(self._items) > self.max_frames or self._bytes > self.max_bytes
            ):
                _, evicted = self._items.popitem(last=False)
                self._bytes -= frame_nbytes(evicted)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0
