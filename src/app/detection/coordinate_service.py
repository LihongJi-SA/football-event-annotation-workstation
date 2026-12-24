from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from app.detection.detection_loader import DetectionRecord, FrameDetections

DETECTION_MIME_TYPE = "application/x-football-detection"
DETECTION_PAYLOAD_SCHEMA = "football-detection-drag/v1"

_KIND_RANK = {"ball": 0, "goalkeeper": 1, "player": 2}


class DetectionPayloadError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class HitTestResult:
    pixel: tuple[float, float]
    candidates: tuple[DetectionRecord, ...]

    @property
    def is_empty(self) -> bool:
        return not self.candidates

    @property
    def is_ambiguous(self) -> bool:
        return len(self.candidates) > 1

    @property
    def single(self) -> DetectionRecord | None:
        return self.candidates[0] if len(self.candidates) == 1 else None


def bbox_contains(bbox: tuple[float, float, float, float], x: float, y: float) -> bool:
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def bbox_bottom_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, _, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)


def _source_id_sort_key(source_id: str) -> tuple[int, int | str]:
    try:
        return (0, int(source_id))
    except ValueError:
        return (1, source_id)


def _candidate_sort_key(
    record: DetectionRecord, click_x: float, click_y: float
) -> tuple[float, float, int, tuple[int, int | str], str]:
    bottom_x, bottom_y = record.bottom_center
    distance_sq = (bottom_x - click_x) ** 2 + (bottom_y - click_y) ** 2
    return (
        record.area,
        distance_sq,
        _KIND_RANK.get(record.kind, 99),
        _source_id_sort_key(record.source_id),
        record.detection_id,
    )


def hit_test(
    detections: tuple[DetectionRecord, ...] | list[DetectionRecord],
    x: float,
    y: float,
) -> HitTestResult:
    candidates = [record for record in detections if bbox_contains(record.bbox, x, y)]
    candidates.sort(key=lambda record: _candidate_sort_key(record, x, y))
    return HitTestResult(pixel=(x, y), candidates=tuple(candidates))


def format_detection_name(record: DetectionRecord) -> str:
    return f"{record.kind.title()} {record.source_id}"


def format_short_name(record: DetectionRecord) -> str:
    prefix = {"player": "P", "goalkeeper": "GK", "ball": "B"}.get(record.kind, record.kind[:2])
    return f"{prefix}{record.source_id}"


def format_pitch_coordinates(pitch: tuple[float, float] | None) -> str:
    if pitch is None:
        return "unavailable"
    return f"({pitch[0]:.1f}, {pitch[1]:.1f}) m"


def format_bbox(bbox: tuple[float, float, float, float]) -> str:
    return f"[{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}] px"


@dataclass(frozen=True, slots=True)
class DetectionDragPayload:
    frame_index: int
    detection_id: str
    kind: str
    source_id: str
    bbox: tuple[float, float, float, float]
    confidence: float | None
    pitch_coordinates: tuple[float, float] | None
    image_bottom_center: tuple[float, float] | None
    half: int | None = None
    match_time_ms: int | None = None
    schema: str = DETECTION_PAYLOAD_SCHEMA

    @property
    def has_pitch_coordinates(self) -> bool:
        return self.pitch_coordinates is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "frame_index": self.frame_index,
            "detection_id": self.detection_id,
            "kind": self.kind,
            "source_id": self.source_id,
            "bbox": list(self.bbox),
            "confidence": self.confidence,
            "pitch_coordinates": (
                list(self.pitch_coordinates) if self.pitch_coordinates is not None else None
            ),
            "image_bottom_center": (
                list(self.image_bottom_center) if self.image_bottom_center is not None else None
            ),
            "half": self.half,
            "match_time_ms": self.match_time_ms,
        }

    def to_json_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def to_mime_text(self) -> str:
        name = f"{self.kind.title()} {self.source_id}"
        coords = format_pitch_coordinates(self.pitch_coordinates)
        return f"{name} — pitch {coords}"


def build_detection_payload(
    record: DetectionRecord,
    frame_detections: FrameDetections,
    *,
    half: int | None = None,
    match_time_ms: int | None = None,
) -> DetectionDragPayload:
    return DetectionDragPayload(
        frame_index=frame_detections.frame_index,
        detection_id=record.detection_id,
        kind=record.kind,
        source_id=record.source_id,
        bbox=record.bbox,
        confidence=record.confidence,
        pitch_coordinates=record.pitch_coordinates,
        image_bottom_center=record.image_bottom_center,
        half=half,
        match_time_ms=match_time_ms,
    )


def _number_or_none(value: Any, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DetectionPayloadError(f"Detection payload field {field!r} must be a number or null")
    result = float(value)
    if not math.isfinite(result):
        raise DetectionPayloadError(f"Detection payload field {field!r} must be finite")
    return result


def _pair_or_none(value: Any, field: str) -> tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise DetectionPayloadError(f"Detection payload field {field!r} must be [x, y] or null")
    x = _number_or_none(value[0], f"{field}[0]")
    y = _number_or_none(value[1], f"{field}[1]")
    if x is None or y is None:
        raise DetectionPayloadError(f"Detection payload field {field!r} must contain two numbers")
    return (x, y)


def parse_detection_payload(raw: bytes | str | dict[str, Any]) -> DetectionDragPayload:
    if isinstance(raw, bytes):
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DetectionPayloadError(f"Invalid detection payload JSON: {exc}") from exc
    elif isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise DetectionPayloadError(f"Invalid detection payload JSON: {exc}") from exc
    else:
        data = raw
    if not isinstance(data, dict):
        raise DetectionPayloadError("Detection payload must be a JSON object")
    schema = data.get("schema")
    if schema != DETECTION_PAYLOAD_SCHEMA:
        raise DetectionPayloadError(f"Unsupported detection payload schema: {schema!r}")
    bbox_value = data.get("bbox")
    if not isinstance(bbox_value, (list, tuple)) or len(bbox_value) != 4:
        raise DetectionPayloadError("Detection payload field 'bbox' must have four numbers")
    bbox_numbers = [_number_or_none(item, "bbox") for item in bbox_value]
    if any(item is None for item in bbox_numbers):
        raise DetectionPayloadError("Detection payload field 'bbox' must have four numbers")
    x1, y1, x2, y2 = (float(item) for item in bbox_numbers if item is not None)

    frame_index = data.get("frame_index")
    if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
        raise DetectionPayloadError(
            "Detection payload field 'frame_index' must be a non-negative int"
        )
    detection_id = data.get("detection_id")
    kind = data.get("kind")
    source_id = data.get("source_id")
    if (
        not isinstance(detection_id, str)
        or not isinstance(kind, str)
        or not isinstance(source_id, str)
    ):
        raise DetectionPayloadError(
            "Detection payload fields 'detection_id', 'kind' and 'source_id' must be strings"
        )
    half = data.get("half")
    if half is not None and (
        isinstance(half, bool) or not isinstance(half, int) or half not in (1, 2)
    ):
        raise DetectionPayloadError("Detection payload field 'half' must be 1, 2, or null")
    match_time_ms = data.get("match_time_ms")
    if match_time_ms is not None and (
        isinstance(match_time_ms, bool) or not isinstance(match_time_ms, int)
    ):
        raise DetectionPayloadError(
            "Detection payload field 'match_time_ms' must be an int or null"
        )

    return DetectionDragPayload(
        schema=schema,
        frame_index=frame_index,
        detection_id=detection_id,
        kind=kind,
        source_id=source_id,
        bbox=(x1, y1, x2, y2),
        confidence=_number_or_none(data.get("confidence"), "confidence"),
        pitch_coordinates=_pair_or_none(data.get("pitch_coordinates"), "pitch_coordinates"),
        image_bottom_center=_pair_or_none(data.get("image_bottom_center"), "image_bottom_center"),
        half=half,
        match_time_ms=match_time_ms,
    )
