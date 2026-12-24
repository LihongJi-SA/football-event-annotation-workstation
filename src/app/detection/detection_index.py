from __future__ import annotations

import math
from collections import OrderedDict

from app.detection.detection_loader import (
    DetectionDataset,
    DetectionRecord,
    FrameDetections,
    StoredFrame,
)


class DetectionIndex:
    def __init__(
        self,
        dataset: DetectionDataset,
        *,
        native_fps: float | None = None,
        frame_count: int | None = None,
        view_cache_size: int = 8,
    ) -> None:
        self.dataset = dataset
        self.native_fps = float(native_fps) if native_fps is not None and native_fps > 0 else None
        self.frame_count = int(frame_count) if frame_count is not None else None
        self._view_cache: OrderedDict[int, FrameDetections] = OrderedDict()
        self._view_cache_size = max(0, int(view_cache_size))
        self._by_frame: dict[int, StoredFrame] = {}
        mapping_warnings: list[str] = []
        source_fps = dataset.source_fps

        if source_fps is None:
            self.mapping_mode = "identity_unknown_sampling_fps"
            self.frame_skip: int | None = 1
            mapping_warnings.append(
                "Detection sampling fps is unknown; assuming detection sample indices map "
                "1:1 to native video frames."
            )

            def to_native(sample_index: int) -> int:
                return sample_index

        elif self.native_fps is None:
            self.mapping_mode = "identity_unknown_video_fps"
            self.frame_skip = 1
            mapping_warnings.append(
                "Video frame rate is unknown; detection sample frames are indexed 1:1 "
                "until video metadata is bound."
            )

            def to_native(sample_index: int) -> int:
                return sample_index

        else:
            ratio = self.native_fps / source_fps
            rounded = round(ratio)
            if rounded >= 1 and math.isclose(ratio, rounded, rel_tol=1e-6, abs_tol=1e-6):
                self.mapping_mode = "skip"
                self.frame_skip = int(rounded)

                def to_native(sample_index: int) -> int:
                    return sample_index * int(rounded)

            else:
                self.mapping_mode = "rounded"
                self.frame_skip = None
                if ratio < 1.0:
                    mapping_warnings.append(
                        f"Detection sampling rate ({source_fps:g} fps) exceeds video frame "
                        f"rate ({self.native_fps:g} fps); multiple detection frames may map "
                        "to the same video frame. Using rounded frame mapping and keeping "
                        "the first mapped detection frame."
                    )
                else:
                    mapping_warnings.append(
                        f"Detection sampling rate ({source_fps:g} fps) does not evenly divide "
                        f"video frame rate ({self.native_fps:g} fps); using rounded native "
                        "frame mapping. Frame-specific lookup may not match the sampling "
                        "grid exactly."
                    )

                def to_native(sample_index: int) -> int:
                    return int(round(sample_index * ratio))

        beyond = 0
        duplicates = 0
        negative = 0
        for sample_index, stored in dataset.frames.items():
            native_index = to_native(sample_index)
            if native_index < 0:
                negative += 1
                continue
            if self.frame_count is not None and native_index >= self.frame_count:
                beyond += 1
                continue
            if native_index in self._by_frame:
                duplicates += 1
                continue
            self._by_frame[native_index] = stored

        if negative:
            mapping_warnings.append(
                f"Ignored {negative} detection frame(s) that mapped to a negative native frame."
            )
        if beyond:
            range_text = f"0..{self.frame_count - 1}" if self.frame_count else "the video range"
            mapping_warnings.append(
                f"{beyond} detection frame(s) map beyond the video frame range "
                f"({range_text}) and were ignored."
            )
        if duplicates:
            mapping_warnings.append(
                f"{duplicates} detection frame(s) mapped to the same native frame as an "
                "earlier frame and were ignored (first mapped frame kept)."
            )

        self.warnings: tuple[str, ...] = tuple(mapping_warnings)
        self.mapped_frame_count = len(self._by_frame)

    @property
    def source_fps(self) -> float | None:
        return self.dataset.source_fps

    def __contains__(self, frame_index: int) -> bool:
        return frame_index in self._by_frame

    def __len__(self) -> int:
        return len(self._by_frame)

    def clear_cache(self) -> None:
        self._view_cache.clear()

    def mapped_frame_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self._by_frame))

    def frame(self, frame_index: int) -> FrameDetections | None:
        cached = self._view_cache.get(frame_index)
        if cached is not None:
            self._view_cache.move_to_end(frame_index)
            return cached
        stored = self._by_frame.get(frame_index)
        if stored is None:
            return None
        view = self._materialize(frame_index, stored)
        if self._view_cache_size > 0:
            self._view_cache[frame_index] = view
            if len(self._view_cache) > self._view_cache_size:
                self._view_cache.popitem(last=False)
        return view

    def detections_for_frame(self, frame_index: int) -> tuple[DetectionRecord, ...]:
        view = self.frame(frame_index)
        return () if view is None else view.detections

    def _materialize(self, frame_index: int, stored: StoredFrame) -> FrameDetections:
        records: list[DetectionRecord] = []
        for i in range(stored.count):
            bbox = (
                float(stored.bboxes[i, 0]),
                float(stored.bboxes[i, 1]),
                float(stored.bboxes[i, 2]),
                float(stored.bboxes[i, 3]),
            )
            confidence_value = float(stored.confidences[i])
            confidence = None if math.isnan(confidence_value) else confidence_value
            px = float(stored.pitch[i, 0])
            py = float(stored.pitch[i, 1])
            pitch = None if math.isnan(px) or math.isnan(py) else (px, py)
            bx = float(stored.bottom_centers[i, 0])
            by = float(stored.bottom_centers[i, 1])
            bottom = None if math.isnan(bx) or math.isnan(by) else (bx, by)
            kind = stored.kinds[i]
            source_id = stored.source_ids[i]
            records.append(
                DetectionRecord(
                    detection_id=f"{kind}:{source_id}",
                    kind=kind,
                    source_id=source_id,
                    bbox=bbox,
                    confidence=confidence,
                    pitch_coordinates=pitch,
                    image_bottom_center=bottom,
                )
            )
        source_fps = self.dataset.source_fps
        timestamp_ms = int(round(stored.sample_index / source_fps * 1000)) if source_fps else None
        return FrameDetections(
            frame_index=frame_index,
            source_frame_index=stored.sample_index,
            timestamp_ms=timestamp_ms,
            time_text=stored.time_text,
            detections=tuple(records),
            homography=stored.homography,
            keypoints=stored.keypoints,
        )
