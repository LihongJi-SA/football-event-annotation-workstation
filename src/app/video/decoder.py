from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import TracebackType

import av
import numpy as np

DEFAULT_DECODER_THREAD_LIMIT = 4


def decoder_thread_count(cpu_count: int | None = None) -> int:
    count = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    return max(1, min(DEFAULT_DECODER_THREAD_LIMIT, int(count)))


class VideoDecodeError(RuntimeError):
    pass


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    width: int
    height: int
    codec: str
    pix_fmt: str | None
    frame_rate: Fraction | None
    time_base: Fraction
    start_time: float
    first_frame_pts: int
    first_frame_time: float
    duration: float
    frame_count: int | None
    has_audio: bool


@dataclass(frozen=True)
class DecodedFrame:
    index: int
    pts: int
    pts_time: float
    elapsed: float
    width: int
    height: int
    rgb: np.ndarray


def elapsed_seconds(pts: int, first_pts: int, time_base: Fraction) -> float:
    return float(Fraction(pts - first_pts, 1) * time_base)


class VideoDecoder(ABC):
    @abstractmethod
    def open(self, path: str | Path) -> None: ...

    @abstractmethod
    def metadata(self) -> VideoMetadata: ...

    @abstractmethod
    def seek_to_frame(self, frame_index: int) -> DecodedFrame | None: ...

    @abstractmethod
    def seek_to_timestamp(self, timestamp: float) -> DecodedFrame | None: ...

    @abstractmethod
    def read_next_frame(self) -> DecodedFrame | None: ...

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> VideoDecoder:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _stream_fps(stream: av.video.stream.VideoStream) -> Fraction | None:
    for rate in (stream.average_rate, stream.guessed_rate, stream.base_rate):
        if rate is not None and rate > 0:
            return Fraction(rate)
    return None


class PyAVVideoDecoder(VideoDecoder):
    def __init__(self) -> None:
        self._container: av.container.InputContainer | None = None
        self._stream: av.video.stream.VideoStream | None = None
        self._metadata: VideoMetadata | None = None
        self._iterator: Iterator[av.VideoFrame] | None = None
        self._pending_first_raw: av.VideoFrame | None = None
        self._frame_ticks: Fraction | None = None
        self._current_index: int | None = None
        self._current_elapsed: float | None = None

    def open(self, path: str | Path) -> None:
        self.close()
        video_path = Path(path)
        if not video_path.is_file():
            raise VideoDecodeError(f"Video file not found: {video_path}")

        try:
            container = av.open(str(video_path))
        except Exception as exc:
            raise VideoDecodeError(f"Cannot open video {video_path}: {exc}") from exc

        try:
            if not container.streams.video:
                raise VideoDecodeError(f"No video stream in {video_path}")
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            stream.thread_count = decoder_thread_count()
            time_base = Fraction(stream.time_base)
            fps = _stream_fps(stream)
            has_audio = bool(container.streams.audio)

            iterator = container.decode(stream)
            try:
                first_raw = next(iterator)
            except StopIteration as exc:
                raise VideoDecodeError(f"No decodable video frames in {video_path}") from exc

            if first_raw.pts is None:
                raise VideoDecodeError(f"First video frame has no PTS in {video_path}")
            first_pts = int(first_raw.pts)

            if stream.frames and stream.frames > 0:
                frame_count: int | None = int(stream.frames)
            else:
                frame_count = None

            if stream.duration is not None and stream.duration > 0:
                duration = float(Fraction(int(stream.duration), 1) * time_base)
            elif container.duration is not None and container.duration > 0:
                duration = float(container.duration) / av.time_base
            elif frame_count is not None and fps is not None:
                duration = float(Fraction(frame_count) / fps)
            else:
                duration = 0.0

            start_time = (
                float(Fraction(int(stream.start_time), 1) * time_base)
                if stream.start_time is not None
                else float(Fraction(first_pts, 1) * time_base)
            )

            self._container = container
            self._stream = stream
            self._iterator = iterator
            self._pending_first_raw = first_raw
            self._frame_ticks = (Fraction(1, 1) / fps / time_base) if fps is not None else None
            self._current_index = None
            self._current_elapsed = None

            self._metadata = VideoMetadata(
                path=str(video_path),
                width=int(first_raw.width),
                height=int(first_raw.height),
                codec=stream.codec_context.name,
                pix_fmt=stream.codec_context.pix_fmt,
                frame_rate=fps,
                time_base=time_base,
                start_time=start_time,
                first_frame_pts=first_pts,
                first_frame_time=float(Fraction(first_pts, 1) * time_base),
                duration=duration,
                frame_count=frame_count,
                has_audio=has_audio,
            )
        except Exception:
            container.close()
            self.close()
            raise

    def close(self) -> None:
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
        self._container = None
        self._stream = None
        self._metadata = None
        self._iterator = None
        self._pending_first_raw = None
        self._frame_ticks = None
        self._current_index = None
        self._current_elapsed = None

    def metadata(self) -> VideoMetadata:
        self._ensure_open()
        assert self._metadata is not None
        return self._metadata

    @property
    def current_frame_index(self) -> int | None:
        return self._current_index

    def read_next_frame(self) -> DecodedFrame | None:
        self._ensure_open()
        assert self._metadata is not None
        assert self._stream is not None

        if self._pending_first_raw is not None:
            raw = self._pending_first_raw
            self._pending_first_raw = None
            index = 0 if self._frame_ticks is not None else 0
            self._current_index = index
            return self._build_frame(raw, index)

        if self._iterator is None:
            return None
        try:
            raw = next(self._iterator)
        except StopIteration:
            self._iterator = None
            return None

        index = self._index_from_pts(raw)
        if index is None:
            index = (self._current_index + 1) if self._current_index is not None else 0
        self._current_index = index
        return self._build_frame(raw, index)

    def seek_to_frame(self, frame_index: int) -> DecodedFrame | None:
        self._ensure_open()
        assert self._metadata is not None
        if frame_index < 0:
            raise IndexError("frame_index must be non-negative")
        if self._metadata.frame_count is not None and frame_index >= self._metadata.frame_count:
            raise IndexError(
                f"frame_index {frame_index} outside 0..{self._metadata.frame_count - 1}"
            )

        if self._frame_ticks is None:
            return self._seek_sequential(frame_index)

        if self._can_decode_forward_to_frame(frame_index):
            frame = self._read_forward_until(
                lambda raw: self._index_from_pts(raw) >= frame_index,
                frame_index - (self._current_index or 0) + 8,
            )
            if frame is not None:
                return frame

        target_pts = self._metadata.first_frame_pts + int(
            round(Fraction(frame_index) * self._frame_ticks)
        )
        return self._seek_and_decode(
            target_pts, lambda raw: self._index_from_pts(raw) >= frame_index
        )

    def seek_to_timestamp(self, timestamp: float) -> DecodedFrame | None:
        self._ensure_open()
        assert self._metadata is not None
        if timestamp < 0:
            raise ValueError("timestamp must be non-negative")
        time_base = self._metadata.time_base
        if self._can_decode_forward_to_timestamp(timestamp):
            assert self._metadata.frame_rate is not None
            delta_seconds = timestamp - (self._current_elapsed or 0.0)
            limit = max(1, int(delta_seconds * float(self._metadata.frame_rate) + 0.5) + 8)
            frame = self._read_forward_until(
                lambda raw: (
                    raw.pts is not None
                    and elapsed_seconds(int(raw.pts), self._metadata.first_frame_pts, time_base)
                    >= timestamp - 1e-6
                ),
                limit,
            )
            if frame is not None:
                return frame
        target_ticks = self._metadata.first_frame_pts + int(round(timestamp / float(time_base)))
        return self._seek_and_decode(
            target_ticks,
            lambda raw: (
                raw.pts is not None
                and elapsed_seconds(int(raw.pts), self._metadata.first_frame_pts, time_base)
                >= timestamp - 1e-6
            ),
        )

    def _ensure_open(self) -> None:
        if self._container is None or self._stream is None or self._metadata is None:
            raise VideoDecodeError("Decoder is not open")

    def _forward_decode_window(self) -> int:
        if self._metadata is None or self._metadata.frame_rate is None:
            return 0
        return max(1, int(self._metadata.frame_rate * 2))

    def _can_decode_forward_to_frame(self, frame_index: int) -> bool:
        if self._current_index is None:
            return False
        if frame_index <= self._current_index:
            return False
        if self._pending_first_raw is not None or self._iterator is None:
            return False
        return frame_index - self._current_index <= self._forward_decode_window()

    def _can_decode_forward_to_timestamp(self, timestamp: float) -> bool:
        if self._current_elapsed is None or self._metadata is None:
            return False
        if self._metadata.frame_rate is None:
            return False
        if self._pending_first_raw is not None or self._iterator is None:
            return False
        delta_seconds = timestamp - self._current_elapsed
        if delta_seconds <= 1e-6:
            return False
        return delta_seconds <= 2.0

    def _index_from_pts(self, raw: av.VideoFrame) -> int | None:
        if raw.pts is None or self._metadata is None or self._frame_ticks is None:
            return None
        delta = Fraction(int(raw.pts) - self._metadata.first_frame_pts, 1)
        return int(round(delta / self._frame_ticks))

    def _build_frame(self, raw: av.VideoFrame, index: int) -> DecodedFrame:
        assert self._metadata is not None
        if raw.pts is None:
            raise VideoDecodeError("Decoded frame has no PTS")
        pts = int(raw.pts)
        time_base = self._metadata.time_base
        elapsed = elapsed_seconds(pts, self._metadata.first_frame_pts, time_base)
        self._current_elapsed = elapsed
        return DecodedFrame(
            index=index,
            pts=pts,
            pts_time=float(Fraction(pts, 1) * time_base),
            elapsed=elapsed,
            width=int(raw.width),
            height=int(raw.height),
            rgb=raw.to_ndarray(format="rgb24"),
        )

    def _seek_ticks(self, ticks: int) -> None:
        assert self._container is not None and self._stream is not None
        self._container.seek(int(ticks), stream=self._stream, backward=True, any_frame=False)
        self._iterator = self._container.decode(self._stream)
        self._pending_first_raw = None

    def _read_forward_until(self, done, limit: int) -> DecodedFrame | None:
        if self._iterator is None:
            return None
        for _ in range(max(1, limit)):
            try:
                raw = next(self._iterator)
            except StopIteration:
                self._iterator = None
                return None
            if raw.pts is None:
                continue
            if done(raw):
                index = self._index_from_pts(raw)
                if index is None:
                    index = (self._current_index + 1) if self._current_index is not None else 0
                self._current_index = index
                return self._build_frame(raw, index)
        return None

    def _seek_and_decode(self, target_pts: int, done) -> DecodedFrame | None:
        assert self._stream is not None
        self._seek_ticks(target_pts)
        assert self._iterator is not None
        for raw in self._iterator:
            if raw.pts is None:
                continue
            if done(raw):
                index = self._index_from_pts(raw)
                if index is None:
                    index = 0
                self._current_index = index
                return self._build_frame(raw, index)
        self._iterator = None
        return None

    def _seek_sequential(self, frame_index: int) -> DecodedFrame | None:
        assert self._metadata is not None
        self._seek_ticks(self._metadata.first_frame_pts)
        assert self._iterator is not None
        for ordinal, raw in enumerate(self._iterator):
            if ordinal == frame_index:
                if raw.pts is None:
                    raise VideoDecodeError("Decoded frame has no PTS")
                self._current_index = ordinal
                return self._build_frame(raw, ordinal)
        self._iterator = None
        return None
