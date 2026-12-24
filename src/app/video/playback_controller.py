from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot

from .decoder import DecodedFrame, PyAVVideoDecoder, VideoDecodeError, VideoMetadata
from .frame_cache import FrameCache
from .time_mapping import HalfTimeline

PLAYBACK_FRAME_REQUEST_ID = 0


@dataclass(frozen=True)
class FramePresentation:
    frame: DecodedFrame
    elapsed_ms: int
    match_ms: int
    half: int


class _RequestGate:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest = 0

    def set(self, request_id: int) -> None:
        with self._lock:
            self._latest = request_id

    def latest(self) -> int:
        with self._lock:
            return self._latest

    def is_current(self, request_id: int) -> bool:
        with self._lock:
            return request_id == self._latest


class _DecodeWorker(QObject):
    opened = Signal(object)
    openFailed = Signal(str)
    frameReady = Signal(int, object)
    requestFinished = Signal(int)
    errorOccurred = Signal(str)
    playbackStateChanged = Signal(bool)
    speedChanged = Signal(float)

    def __init__(self, gate: _RequestGate, cache: FrameCache) -> None:
        super().__init__()
        self._gate = gate
        self._cache = cache
        self._decoder = PyAVVideoDecoder()
        self._metadata: VideoMetadata | None = None
        self._current_frame: DecodedFrame | None = None
        self._current_index: int | None = None
        self._decoder_ready_index: int | None = None
        self._playing = False
        self._speed = 1.0
        self._timer: QTimer | None = None
        self._play_anchor_wall = 0.0
        self._play_anchor_elapsed = 0.0
        self._pending_play_frame: DecodedFrame | None = None
        self._pending_play_due = 0.0

    @Slot(str)
    def open_video(self, path: str) -> None:
        self._pause_internal(notify=True)
        self._decoder.close()
        self._cache.clear()
        self._metadata = None
        self._current_frame = None
        self._current_index = None
        self._decoder_ready_index = None
        try:
            self._decoder.open(path)
            metadata = self._decoder.metadata()
        except Exception as exc:
            self.openFailed.emit(str(exc))
            return
        self._metadata = metadata
        self.opened.emit(metadata)

    @Slot()
    def shutdown(self) -> None:
        self._pause_internal(notify=False)
        self._timer = None
        self._decoder.close()
        self._cache.clear()
        self._metadata = None
        self._current_frame = None
        self._current_index = None
        self._decoder_ready_index = None

    @Slot(int, int)
    def seek_frame(self, request_id: int, frame_index: int) -> None:
        try:
            if not self._gate.is_current(request_id) or self._metadata is None:
                return
            self._pause_internal(notify=True)
            try:
                frame = self._load_frame_for_display(frame_index)
            except Exception as exc:
                self.errorOccurred.emit(str(exc))
                return
            if frame is None or not self._gate.is_current(request_id):
                return
            self._current_frame = frame
            self._current_index = frame.index
            self.frameReady.emit(request_id, frame)
        finally:
            self.requestFinished.emit(request_id)

    @Slot(int, int)
    def step_frames(self, request_id: int, delta: int) -> None:
        try:
            if not self._gate.is_current(request_id) or self._metadata is None:
                return
            self._pause_internal(notify=True)
            base = self._current_index if self._current_index is not None else 0
            target = base + int(delta)
            target = max(0, target)
            if self._metadata.frame_count is not None:
                target = min(target, self._metadata.frame_count - 1)
            try:
                if target == self._current_index and self._current_frame is not None:
                    frame = self._current_frame
                else:
                    frame = self._load_frame_for_display(target)
            except Exception as exc:
                self.errorOccurred.emit(str(exc))
                return
            if frame is None or not self._gate.is_current(request_id):
                return
            self._current_frame = frame
            self._current_index = frame.index
            self.frameReady.emit(request_id, frame)
        finally:
            self.requestFinished.emit(request_id)

    @Slot(int, float)
    def seek_time(self, request_id: int, timestamp: float) -> None:
        try:
            if not self._gate.is_current(request_id) or self._metadata is None:
                return
            self._pause_internal(notify=True)
            target_timestamp = max(0.0, float(timestamp))
            try:
                frame = self._cached_frame_for_timestamp(target_timestamp)
                if frame is not None:
                    if self._decoder_ready_index != frame.index:
                        self._decoder_ready_index = None
                else:
                    frame = self._decoder.seek_to_timestamp(target_timestamp)
                    if frame is None:
                        return
                    self._decoder_ready_index = frame.index
            except Exception as exc:
                self.errorOccurred.emit(str(exc))
                return
            self._cache.put(frame)
            self._current_frame = frame
            self._current_index = frame.index
            if not self._gate.is_current(request_id):
                return
            self.frameReady.emit(request_id, frame)
        finally:
            self.requestFinished.emit(request_id)

    def _cached_frame_for_timestamp(self, timestamp: float) -> DecodedFrame | None:
        if self._metadata is None or self._metadata.frame_rate is None:
            return None
        fps = float(self._metadata.frame_rate)
        if fps <= 0:
            return None
        index = max(0, math.ceil((timestamp - 1e-6) * fps - 1e-9))
        if self._metadata.frame_count is not None and index >= self._metadata.frame_count:
            return None
        frame = self._cache.get(index)
        if frame is None or frame.elapsed < timestamp - 1e-6:
            return None
        return frame

    def _load_frame_for_display(self, frame_index: int) -> DecodedFrame | None:
        cached = self._cache.get(frame_index)
        if cached is not None:
            if self._decoder_ready_index != frame_index:
                self._decoder_ready_index = None
            return cached
        frame = self._decoder.seek_to_frame(frame_index)
        if frame is None:
            return None
        self._decoder_ready_index = frame.index
        self._cache.put(frame)
        return frame

    @Slot()
    def play(self) -> None:
        if self._metadata is None or self._playing:
            return
        if self._current_frame is None or self._is_at_last_frame():
            try:
                frame = self._load_frame_for_display(0)
            except Exception as exc:
                self.errorOccurred.emit(str(exc))
                return
            if frame is None:
                return
            self._current_frame = frame
            self._current_index = frame.index
            self.frameReady.emit(PLAYBACK_FRAME_REQUEST_ID, frame)
        self._playing = True
        self._play_anchor_wall = time.monotonic()
        self._play_anchor_elapsed = self._current_frame.elapsed
        self._pending_play_frame = None
        self._ensure_timer()
        assert self._timer is not None
        self.playbackStateChanged.emit(True)
        self._timer.start(0)

    @Slot()
    def pause(self) -> None:
        self._pause_internal(notify=True)

    @Slot(float)
    def set_speed(self, factor: float) -> None:
        if factor <= 0:
            return
        self._speed = float(factor)
        if self._playing:
            self._play_anchor_wall = time.monotonic()
            self._play_anchor_elapsed = (
                self._current_frame.elapsed if self._current_frame is not None else 0.0
            )
            if self._pending_play_frame is not None:
                self._pending_play_due = self._play_anchor_wall + (
                    (self._pending_play_frame.elapsed - self._play_anchor_elapsed) / self._speed
                )
            if self._timer is not None:
                self._timer.stop()
                self._timer.start(0)
        self.speedChanged.emit(self._speed)

    def _is_at_last_frame(self) -> bool:
        if self._metadata is None or self._current_index is None:
            return False
        if self._metadata.frame_count is not None:
            return self._current_index >= self._metadata.frame_count - 1
        return False

    def _pause_internal(self, notify: bool) -> None:
        was_playing = self._playing
        self._playing = False
        if self._timer is not None:
            self._timer.stop()
        self._pending_play_frame = None
        if was_playing and notify:
            self.playbackStateChanged.emit(False)

    def _ensure_timer(self) -> None:
        if self._timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._on_play_tick)
            self._timer = timer

    def _ensure_decoder_aligned(self) -> None:
        if self._current_index is None:
            return
        if self._decoder_ready_index != self._current_index:
            frame = self._decoder.seek_to_frame(self._current_index)
            if frame is None:
                raise VideoDecodeError("Cannot position decoder at current frame")
            self._decoder_ready_index = self._current_index

    def _read_next_playback_frame(self) -> DecodedFrame | None:
        self._ensure_decoder_aligned()
        frame = self._decoder.read_next_frame()
        if frame is None:
            return None
        self._decoder_ready_index = frame.index
        self._cache.put(frame)
        return frame

    def _on_play_tick(self) -> None:
        if not self._playing:
            return
        now = time.monotonic()
        if self._pending_play_frame is None:
            try:
                frame = self._read_next_playback_frame()
            except Exception as exc:
                self._pause_internal(notify=True)
                self.errorOccurred.emit(str(exc))
                return
            if frame is None:
                self._pause_internal(notify=True)
                return
            self._pending_play_frame = frame
            self._pending_play_due = self._play_anchor_wall + (
                (frame.elapsed - self._play_anchor_elapsed) / self._speed
            )
        remaining = self._pending_play_due - now
        if remaining > 0.001:
            assert self._timer is not None
            self._timer.start(max(1, int(remaining * 1000)))
            return
        frame = self._pending_play_frame
        self._pending_play_frame = None
        self._current_frame = frame
        self._current_index = frame.index
        self.frameReady.emit(PLAYBACK_FRAME_REQUEST_ID, frame)
        if self._playing and self._timer is not None:
            self._timer.start(0)


class PlaybackController(QObject):
    videoOpened = Signal(object)
    frameDisplayed = Signal(object)
    navigationFinished = Signal(int)
    playbackStateChanged = Signal(bool)
    speedChanged = Signal(float)
    errorOccurred = Signal(str)

    openVideoRequested = Signal(str)
    seekFrameRequested = Signal(int, int)
    seekTimeRequested = Signal(int, float)
    stepRequested = Signal(int, int)
    playRequested = Signal()
    pauseRequested = Signal()
    speedRequested = Signal(float)
    shutdownRequested = Signal()

    def __init__(
        self,
        cache: FrameCache | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._gate = _RequestGate()
        self._thread = QThread()
        self._cache = cache or FrameCache()
        self._worker = _DecodeWorker(self._gate, self._cache)
        self._worker.moveToThread(self._thread)

        self.openVideoRequested.connect(self._worker.open_video)
        self.seekFrameRequested.connect(self._worker.seek_frame)
        self.seekTimeRequested.connect(self._worker.seek_time)
        self.stepRequested.connect(self._worker.step_frames)
        self.playRequested.connect(self._worker.play)
        self.pauseRequested.connect(self._worker.pause)
        self.speedRequested.connect(self._worker.set_speed)
        self.shutdownRequested.connect(
            self._worker.shutdown, Qt.ConnectionType.BlockingQueuedConnection
        )

        self._worker.opened.connect(self._on_worker_opened)
        self._worker.openFailed.connect(self._on_worker_open_failed)
        self._worker.frameReady.connect(self._on_worker_frame_ready)
        self._worker.requestFinished.connect(self._on_worker_request_finished)
        self._worker.errorOccurred.connect(self.errorOccurred)
        self._worker.playbackStateChanged.connect(self._on_worker_playback_state)
        self._worker.speedChanged.connect(self._on_worker_speed)

        self._metadata: VideoMetadata | None = None
        self._timeline = HalfTimeline.default_for_half(1)
        self._latest_seek_id = 0
        self._playing = False
        self._speed = 1.0
        self._last_frame: DecodedFrame | None = None
        self._shutdown = False
        self._thread.start(QThread.Priority.LowPriority)

    @property
    def metadata(self) -> VideoMetadata | None:
        return self._metadata

    @property
    def timeline(self) -> HalfTimeline:
        return self._timeline

    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def last_frame(self) -> DecodedFrame | None:
        return self._last_frame

    @property
    def frame_cache(self) -> FrameCache:
        return self._cache

    def open_video(self, path: str) -> None:
        if self._shutdown:
            return
        self.openVideoRequested.emit(str(path))

    def seek_to_frame(self, frame_index: int) -> int | None:
        if self._shutdown or self._metadata is None:
            return None
        target = max(0, int(frame_index))
        if self._metadata.frame_count is not None:
            target = min(target, self._metadata.frame_count - 1)
        request_id = self._next_request_id()
        self.seekFrameRequested.emit(request_id, target)
        return request_id

    def seek_to_timestamp(self, timestamp: float) -> int | None:
        if self._shutdown or self._metadata is None:
            return None
        request_id = self._next_request_id()
        self.seekTimeRequested.emit(request_id, max(0.0, float(timestamp)))
        return request_id

    def seek_to_match_time(self, match_ms: int) -> int | None:
        elapsed_ms = self._timeline.elapsed_ms_from_match_ms(match_ms)
        return self.seek_to_timestamp(max(0, elapsed_ms) / 1000.0)

    def step_frames(self, delta: int) -> int | None:
        if self._shutdown or self._metadata is None:
            return None
        request_id = self._next_request_id()
        self.stepRequested.emit(request_id, int(delta))
        return request_id

    def play(self) -> None:
        if self._shutdown or self._metadata is None:
            return
        self.playRequested.emit()

    def pause(self) -> None:
        if self._shutdown:
            return
        self.pauseRequested.emit()

    def set_speed(self, factor: float) -> None:
        if self._shutdown or factor <= 0:
            return
        self._speed = float(factor)
        self.speedRequested.emit(float(factor))

    def set_timeline(self, timeline: HalfTimeline) -> None:
        self._timeline = timeline

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        if self._thread.isRunning():
            self.shutdownRequested.emit()
            self._thread.quit()
            self._thread.wait(5000)

    def _next_request_id(self) -> int:
        self._latest_seek_id += 1
        self._gate.set(self._latest_seek_id)
        return self._latest_seek_id

    @Slot(object)
    def _on_worker_opened(self, metadata: object) -> None:
        if self._shutdown or not isinstance(metadata, VideoMetadata):
            return
        self._metadata = metadata
        self._last_frame = None
        self.videoOpened.emit(metadata)
        self.seek_to_frame(0)

    @Slot(str)
    def _on_worker_open_failed(self, message: str) -> None:
        if self._shutdown:
            return
        self._metadata = None
        self.errorOccurred.emit(message)

    @Slot(int)
    def _on_worker_request_finished(self, request_id: int) -> None:
        if self._shutdown:
            return
        self.navigationFinished.emit(request_id)

    @Slot(int, object)
    def _on_worker_frame_ready(self, request_id: int, frame: object) -> None:
        if self._shutdown or not isinstance(frame, DecodedFrame):
            return
        if request_id != PLAYBACK_FRAME_REQUEST_ID and request_id != self._latest_seek_id:
            return
        self._last_frame = frame
        elapsed_ms = int(round(frame.elapsed * 1000))
        match_ms = self._timeline.match_ms_from_elapsed_ms(elapsed_ms)
        self.frameDisplayed.emit(
            FramePresentation(
                frame=frame,
                elapsed_ms=elapsed_ms,
                match_ms=match_ms,
                half=self._timeline.half,
            )
        )

    @Slot(bool)
    def _on_worker_playback_state(self, playing: bool) -> None:
        self._playing = playing
        self.playbackStateChanged.emit(playing)

    @Slot(float)
    def _on_worker_speed(self, speed: float) -> None:
        self._speed = speed
        self.speedChanged.emit(speed)
