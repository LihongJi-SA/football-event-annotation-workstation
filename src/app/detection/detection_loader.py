from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.detection.pitch_homography import (
    PITCH_HEIGHT_M,
    PITCH_WIDTH_M,
    PitchHomography,
    keypoint_image_points,
)
from app.detection.pitch_stabilizer import PitchStabilizer

CLASS_NAME_MAP: dict[str, str] = {
    "Player": "player",
    "Goalkeeper": "goalkeeper",
    "Ball": "ball",
}

_PITCH_EPSILON = 1e-6
MAX_PERSON_DETECTION_ID = 22


class DetectionLoadError(ValueError):
    pass


class DetectionLoadCancelled(Exception):
    pass


@dataclass(frozen=True, slots=True)
class DetectionRecord:
    detection_id: str
    kind: str
    source_id: str
    bbox: tuple[float, float, float, float]
    confidence: float | None
    pitch_coordinates: tuple[float, float] | None
    image_bottom_center: tuple[float, float] | None

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        if self.image_bottom_center is not None:
            return self.image_bottom_center
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)

    def contains(self, x: float, y: float) -> bool:
        x1, y1, x2, y2 = self.bbox
        return x1 <= x <= x2 and y1 <= y <= y2


@dataclass(frozen=True, slots=True)
class FrameDetections:
    frame_index: int
    source_frame_index: int
    timestamp_ms: int | None
    time_text: str | None
    detections: tuple[DetectionRecord, ...]
    homography: PitchHomography | None = None
    keypoints: tuple[tuple[str, float, float], ...] = ()

    def __len__(self) -> int:
        return len(self.detections)

    def find(self, detection_id: str) -> DetectionRecord | None:
        for record in self.detections:
            if record.detection_id == detection_id:
                return record
        return None


@dataclass(frozen=True, slots=True)
class StoredFrame:
    sample_index: int
    time_text: str | None
    kinds: tuple[str, ...]
    source_ids: tuple[str, ...]
    bboxes: np.ndarray
    confidences: np.ndarray
    pitch: np.ndarray
    bottom_centers: np.ndarray
    homography: PitchHomography | None = None
    keypoints: tuple[tuple[str, float, float], ...] = ()

    @property
    def count(self) -> int:
        return len(self.kinds)


@dataclass(frozen=True, slots=True)
class DetectionLoadStats:
    frame_count: int
    detection_count: int
    player_count: int
    goalkeeper_count: int
    ball_count: int
    uncalibrated_count: int
    skipped_frame_count: int
    skipped_record_count: int
    invalid_confidence_count: int
    invalid_pitch_coordinate_count: int
    warning_count: int


@dataclass(frozen=True)
class DetectionDataset:
    source_path: str
    metadata_path: str | None
    metadata: Mapping[str, Any]
    source_fps: float | None
    frames: Mapping[int, StoredFrame]
    stats: DetectionLoadStats
    warnings: tuple[str, ...]
    pitch_stabilized: bool = True

    @property
    def detection_fps(self) -> float | None:
        return self.source_fps

    @property
    def estimated_array_bytes(self) -> int:
        total = 0
        for frame in self.frames.values():
            total += (
                frame.bboxes.nbytes
                + frame.confidences.nbytes
                + frame.pitch.nbytes
                + frame.bottom_centers.nbytes
            )
        return total


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    if not math.isfinite(result):
        return None
    return result


def _parse_bbox(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    numbers = [_finite_number(item) for item in value]
    if any(item is None for item in numbers):
        return None
    x1, y1, x2, y2 = (float(item) for item in numbers if item is not None)
    if x2 < x1 or y2 < y1:
        return None
    return (x1, y1, x2, y2)


def _parse_pair(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    x = _finite_number(value[0])
    y = _finite_number(value[1])
    if x is None or y is None:
        return None
    return (x, y)


def _parse_homography(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 9:
        return None
    numbers = [_finite_number(item) for item in value]
    if any(item is None for item in numbers):
        return None
    matrix = np.asarray(numbers, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(matrix).all():
        return None
    scale = float(np.max(np.abs(matrix)))
    if scale <= 1e-12:
        return None
    matrix = matrix / scale
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(inverse).all():
        return None
    return matrix


def _supplied_homography(matrix: np.ndarray | None, keypoint_count: int) -> PitchHomography | None:
    if matrix is None:
        return None
    image_to_pitch = np.array(matrix, dtype=np.float64, copy=True)
    try:
        pitch_to_image = np.linalg.inv(image_to_pitch)
    except np.linalg.LinAlgError:
        return None
    scale = float(np.max(np.abs(pitch_to_image)))
    if not math.isfinite(scale) or scale <= 1e-12:
        return None
    pitch_to_image = pitch_to_image / scale
    if not np.isfinite(pitch_to_image).all():
        return None
    denominator = float(
        pitch_to_image[2, 0] * 52.5 + pitch_to_image[2, 1] * 34.0 + pitch_to_image[2, 2]
    )
    front_sign = 1 if denominator >= 0.0 else -1
    image_to_pitch.setflags(write=False)
    pitch_to_image.setflags(write=False)
    return PitchHomography(
        image_to_pitch=image_to_pitch,
        pitch_to_image=pitch_to_image,
        keypoint_count=int(keypoint_count),
        front_sign=front_sign,
    )


def _parse_pitch(value: Any) -> tuple[tuple[float, float] | None, bool]:
    if value is None:
        return (None, False)
    pair = _parse_pair(value)
    if pair is None:
        return (None, True)
    x, y = pair
    if (
        x < -_PITCH_EPSILON
        or x > PITCH_WIDTH_M + _PITCH_EPSILON
        or y < -_PITCH_EPSILON
        or y > PITCH_HEIGHT_M + _PITCH_EPSILON
    ):
        return (None, True)
    return ((min(max(x, 0.0), PITCH_WIDTH_M), min(max(y, 0.0), PITCH_HEIGHT_M)), False)


def _candidate_metadata_paths(json_path: Path) -> list[Path]:
    name = json_path.name
    if name == "raw_coordinates.json":
        return [json_path.with_name("metadata.json")]
    if name.endswith("_raw_coordinates.json"):
        prefix = name[: -len("raw_coordinates.json")]
        return [json_path.with_name(f"{prefix}metadata.json")]
    return [
        json_path.with_name(f"{json_path.stem}_metadata.json"),
        json_path.with_name("metadata.json"),
    ]


def find_detection_metadata_path(json_path: str | Path) -> Path | None:
    path = Path(json_path)
    return next(
        (candidate for candidate in _candidate_metadata_paths(path) if candidate.is_file()),
        None,
    )


def _resolve_metadata(
    json_path: Path, explicit_metadata_path: str | Path | None
) -> tuple[Path | None, dict[str, Any], float | None, list[str]]:
    warnings: list[str] = []
    if explicit_metadata_path is not None:
        path = Path(explicit_metadata_path)
        if not path.is_file():
            raise DetectionLoadError(f"Detection metadata file not found: {path}")
    else:
        path = find_detection_metadata_path(json_path)
        if path is None:
            warnings.append(
                "metadata.json was not found next to the detection file; the detection "
                "sampling fps is unknown, so sample frames will be assumed to align 1:1 "
                "with native video frames."
            )
            return (None, {}, None, warnings)
    try:
        with path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        warnings.append(f"Could not read detection metadata {path.name}: {exc}")
        return (path, {}, None, warnings)
    if not isinstance(metadata, dict):
        warnings.append(
            f"Detection metadata {path.name} is not a JSON object; ignoring it and "
            "assuming sample frames align 1:1 with native video frames."
        )
        return (path, {}, None, warnings)
    raw_fps = metadata.get("fps")
    fps = _finite_number(raw_fps)
    if fps is None or fps <= 0:
        warnings.append(
            f"Detection metadata {path.name} has no valid positive 'fps'; assuming "
            "sample frames align 1:1 with native video frames."
        )
        fps = None
    return (path, metadata, fps, warnings)


def _project_pitch_array(
    homography: PitchHomography, bottom_points: list[tuple[float, float]], count: int
) -> np.ndarray:
    result = np.full((count, 2), np.nan, dtype=np.float64)
    if count == 0:
        return result
    points = np.asarray(bottom_points, dtype=np.float64).reshape(count, 2)
    x = points[:, 0]
    y = points[:, 1]
    matrix = homography.image_to_pitch
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        denominator = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
        terms = np.abs(matrix[2, 0] * x) + np.abs(matrix[2, 1] * y) + np.abs(matrix[2, 2])
        valid = (
            np.isfinite(x)
            & np.isfinite(y)
            & np.isfinite(denominator)
            & np.isfinite(terms)
            & (terms > 0.0)
            & (np.abs(denominator) > 1e-10 * terms)
        )
        if not valid.any():
            return result
        xv = x[valid]
        yv = y[valid]
        dv = denominator[valid]
        projected_x = (matrix[0, 0] * xv + matrix[0, 1] * yv + matrix[0, 2]) / dv
        projected_y = (matrix[1, 0] * xv + matrix[1, 1] * yv + matrix[1, 2]) / dv
        finite = np.isfinite(projected_x) & np.isfinite(projected_y)
        indices = np.flatnonzero(valid)[finite]
        result[indices, 0] = projected_x[finite]
        result[indices, 1] = projected_y[finite]
    return result


def load_reference_detections(
    json_path: str | Path,
    *,
    metadata_path: str | Path | None = None,
    detection_fps: float | None = None,
    on_partial: Callable[[DetectionDataset], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> DetectionDataset:
    path = Path(json_path)
    if not path.is_file():
        raise DetectionLoadError(f"Detection file not found: {path}")

    metadata_file, metadata, metadata_fps, warnings = _resolve_metadata(path, metadata_path)
    if detection_fps is not None:
        fps = _finite_number(detection_fps)
        if fps is None or fps <= 0:
            raise DetectionLoadError("detection_fps must be a positive finite number")
    else:
        fps = metadata_fps

    try:
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DetectionLoadError(f"Cannot read detection JSON {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise DetectionLoadError(
            "Unsupported detection JSON: expected a top-level object keyed by sampled "
            f"frame index, got {type(raw).__name__}"
        )

    parsed: dict[int, dict[str, Any]] = {}
    invalid_frame_keys = 0
    invalid_key_examples: list[str] = []
    duplicate_frame_keys = 0
    invalid_frame_records = 0
    invalid_class_containers = 0
    unknown_classes: set[str] = set()
    invalid_bbox_records = 0
    invalid_confidence = 0
    invalid_pitch = 0
    invalid_bottom = 0
    truncated_person_records = 0

    total_detections = 0
    per_kind = {"player": 0, "goalkeeper": 0, "ball": 0}
    uncalibrated = 0

    for raw_key, frame_obj in raw.items():
        try:
            sample_index = int(str(raw_key).strip())
        except (TypeError, ValueError):
            invalid_frame_keys += 1
            if len(invalid_key_examples) < 5:
                invalid_key_examples.append(str(raw_key))
            continue
        if sample_index < 0:
            invalid_frame_keys += 1
            if len(invalid_key_examples) < 5:
                invalid_key_examples.append(str(raw_key))
            continue
        if sample_index in parsed:
            duplicate_frame_keys += 1
            continue
        if not isinstance(frame_obj, dict):
            invalid_frame_records += 1
            continue
        coordinates = frame_obj.get("Coordinates")
        if not isinstance(coordinates, dict):
            invalid_frame_records += 1
            continue

        raw_time = frame_obj.get("Time")
        time_text = raw_time if isinstance(raw_time, str) else None

        kinds: list[str] = []
        source_ids: list[str] = []
        bboxes: list[tuple[float, float, float, float]] = []
        confidences: list[float] = []
        pitches: list[tuple[float, float]] = []
        bottoms: list[tuple[float, float]] = []
        bottom_points: list[tuple[float, float]] = []
        probes: list[tuple[float, float]] = []
        player_pairs: list[tuple[float, float, float, float]] = []
        next_person_id = 0
        next_ball_id = 0

        for source_class, class_obj in coordinates.items():
            kind = CLASS_NAME_MAP.get(source_class)
            if kind is None:
                unknown_classes.add(str(source_class))
                continue
            if not isinstance(class_obj, dict):
                invalid_class_containers += 1
                continue
            for _raw_id, entry in class_obj.items():
                if not isinstance(entry, dict):
                    invalid_bbox_records += 1
                    continue
                bbox = _parse_bbox(entry.get("BBox"))
                if bbox is None:
                    invalid_bbox_records += 1
                    continue

                confidence: float | None = None
                raw_confidence = entry.get("Confidence")
                if raw_confidence is None:
                    invalid_confidence += 1
                else:
                    confidence = _finite_number(raw_confidence)
                    if confidence is None:
                        invalid_confidence += 1

                pitch, pitch_invalid = _parse_pitch(entry.get("Transformed_Coordinates"))
                if pitch_invalid:
                    invalid_pitch += 1

                bottom: tuple[float, float] | None = None
                raw_bottom = entry.get("Image_Bottom_center")
                if raw_bottom is not None:
                    bottom = _parse_pair(raw_bottom)
                    if bottom is None:
                        invalid_bottom += 1

                if kind in ("player", "goalkeeper"):
                    if next_person_id > MAX_PERSON_DETECTION_ID:
                        truncated_person_records += 1
                        continue
                    assigned_source_id = str(next_person_id)
                    next_person_id += 1
                else:
                    assigned_source_id = str(next_ball_id)
                    next_ball_id += 1

                x1, _, x2, y2 = bbox
                bottom_center = bottom if bottom is not None else ((x1 + x2) / 2.0, y2)
                kinds.append(kind)
                source_ids.append(assigned_source_id)
                bboxes.append(bbox)
                confidences.append(float("nan") if confidence is None else confidence)
                pitches.append(pitch if pitch is not None else (float("nan"), float("nan")))
                bottoms.append(bottom if bottom is not None else (float("nan"), float("nan")))
                bottom_points.append(bottom_center)
                if kind in ("player", "goalkeeper"):
                    probes.append(bottom_center)
                    if pitch is not None:
                        player_pairs.append(
                            (bottom_center[0], bottom_center[1], pitch[0], pitch[1])
                        )
                if pitch is None:
                    uncalibrated += 1
                per_kind[kind] += 1

        n = len(kinds)
        total_detections += n
        raw_keypoints = frame_obj.get("Keypoints")

        has_homography = isinstance(frame_obj, dict) and "Homography" in frame_obj
        parsed[sample_index] = {
            "time_text": time_text,
            "kinds": tuple(kinds),
            "source_ids": tuple(source_ids),
            "bboxes": np.asarray(bboxes, dtype=np.float64).reshape(n, 4),
            "confidences": np.asarray(confidences, dtype=np.float64).reshape(n),
            "raw_pitch": np.asarray(pitches, dtype=np.float64).reshape(n, 2),
            "bottom_centers": np.asarray(bottoms, dtype=np.float64).reshape(n, 2),
            "bottom_points": bottom_points,
            "keypoints": raw_keypoints,
            "keypoint_points": tuple(keypoint_image_points(raw_keypoints)),
            "probes": probes,
            "player_pairs": player_pairs,
            "has_homography": has_homography,
            "homography": _parse_homography(frame_obj.get("Homography"))
            if has_homography
            else None,
        }

    if invalid_frame_keys:
        examples = ", ".join(invalid_key_examples)
        warnings.append(
            f"Skipped {invalid_frame_keys} detection frame(s) with invalid or negative "
            f"frame indices (examples: {examples})."
        )
    if invalid_frame_records:
        warnings.append(
            f"Skipped {invalid_frame_records} detection frame(s) with invalid structure "
            "(expected an object containing a 'Coordinates' object)."
        )
    if duplicate_frame_keys:
        warnings.append(
            f"Skipped {duplicate_frame_keys} duplicate detection frame key(s) after "
            "integer normalization."
        )
    if unknown_classes:
        warnings.append(
            "Ignored unknown detection class(es): " + ", ".join(sorted(unknown_classes)) + "."
        )
    if invalid_class_containers:
        warnings.append(
            f"Ignored {invalid_class_containers} detection class entr(y/ies) that were not objects."
        )
    if invalid_bbox_records:
        warnings.append(
            f"Skipped {invalid_bbox_records} detection record(s) with an invalid BBox "
            "(expected [x1, y1, x2, y2] with finite numbers and x2 >= x1, y2 >= y1)."
        )
    if invalid_confidence:
        warnings.append(
            f"{invalid_confidence} detection record(s) had a missing or invalid Confidence; "
            "stored without a confidence value."
        )
    if invalid_pitch:
        warnings.append(
            f"{invalid_pitch} detection record(s) had invalid or out-of-range "
            "Transformed_Coordinates (expected [x, y] metres within 105 x 68); stored "
            "without pitch coordinates."
        )
    if invalid_bottom:
        warnings.append(
            f"{invalid_bottom} detection record(s) had an invalid Image_Bottom_center; "
            "stored without an image bottom-center point."
        )
    if truncated_person_records:
        warnings.append(
            f"Skipped {truncated_person_records} person detection record(s) beyond the "
            f"per-frame ID limit {MAX_PERSON_DETECTION_ID} (IDs 0-{MAX_PERSON_DETECTION_ID})."
        )

    skipped_frames = invalid_frame_keys + invalid_frame_records + duplicate_frame_keys
    skipped_records = invalid_bbox_records + invalid_class_containers + truncated_person_records
    stats = DetectionLoadStats(
        frame_count=len(parsed),
        detection_count=total_detections,
        player_count=per_kind.get("player", 0),
        goalkeeper_count=per_kind.get("goalkeeper", 0),
        ball_count=per_kind.get("ball", 0),
        uncalibrated_count=uncalibrated,
        skipped_frame_count=skipped_frames,
        skipped_record_count=skipped_records,
        invalid_confidence_count=invalid_confidence,
        invalid_pitch_coordinate_count=invalid_pitch,
        warning_count=len(warnings),
    )
    sorted_keys = sorted(parsed)
    base_frames: dict[int, StoredFrame] = {}
    for sample_index in sorted_keys:
        frame = parsed[sample_index]
        base_frames[sample_index] = StoredFrame(
            sample_index=sample_index,
            time_text=frame["time_text"],
            kinds=frame["kinds"],
            source_ids=frame["source_ids"],
            bboxes=frame["bboxes"],
            confidences=frame["confidences"],
            pitch=frame["raw_pitch"],
            bottom_centers=frame["bottom_centers"],
            homography=None,
            keypoints=frame["keypoint_points"],
        )
    common = {
        "source_path": str(path),
        "metadata_path": str(metadata_file) if metadata_file is not None else None,
        "metadata": metadata,
        "source_fps": fps,
        "stats": stats,
        "warnings": tuple(warnings),
    }
    if on_partial is not None:
        on_partial(
            DetectionDataset(
                frames=base_frames,
                pitch_stabilized=False,
                **common,
            )
        )
    if should_cancel is not None and should_cancel():
        raise DetectionLoadCancelled()

    homographies: dict[int, PitchHomography | None] = {}
    supplied = any(parsed[index]["has_homography"] for index in sorted_keys)
    if supplied:
        for sample_index in sorted_keys:
            frame = parsed[sample_index]
            homographies[sample_index] = _supplied_homography(
                frame["homography"], len(frame["keypoint_points"])
            )
    else:
        stabilizer = PitchStabilizer(detection_fps=fps)
        for position, sample_index in enumerate(sorted_keys):
            if should_cancel is not None and position % 128 == 0 and should_cancel():
                raise DetectionLoadCancelled()
            frame = parsed[sample_index]
            homographies[sample_index] = stabilizer.update(
                sample_index,
                keypoints=frame["keypoints"],
                probes=frame["probes"],
                player_pairs=frame["player_pairs"],
                keypoint_points=frame["keypoint_points"],
            )
        homographies.update(stabilizer.backfilled())

    frames: dict[int, StoredFrame] = {}
    for sample_index in sorted_keys:
        frame = parsed[sample_index]
        homography = homographies.get(sample_index)
        if homography is None:
            frames[sample_index] = base_frames[sample_index]
            continue
        pitch_arr = _project_pitch_array(homography, frame["bottom_points"], len(frame["kinds"]))
        frames[sample_index] = StoredFrame(
            sample_index=sample_index,
            time_text=frame["time_text"],
            kinds=frame["kinds"],
            source_ids=frame["source_ids"],
            bboxes=frame["bboxes"],
            confidences=frame["confidences"],
            pitch=pitch_arr,
            bottom_centers=frame["bottom_centers"],
            homography=homography,
            keypoints=frame["keypoint_points"],
        )
    return DetectionDataset(
        frames=frames,
        pitch_stabilized=True,
        **common,
    )
