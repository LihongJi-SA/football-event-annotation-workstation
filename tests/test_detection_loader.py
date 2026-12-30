from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from app.detection.detection_index import DetectionIndex
from app.detection.detection_loader import (
    DetectionLoadCancelled,
    DetectionLoadError,
    load_reference_detections,
)
from tests.detection_fixtures import (
    detection_entry,
    reference_frame,
    sample_reference_frames,
    write_detection_file,
)
from tests.test_pitch_homography import affine_keypoints


def test_loads_reference_raw_coordinates_schema(tmp_path: Path) -> None:
    json_path, metadata_path = write_detection_file(tmp_path, sample_reference_frames())

    dataset = load_reference_detections(json_path)

    assert dataset.source_path == str(json_path)
    assert dataset.metadata_path == str(metadata_path)
    assert dataset.source_fps == 30.0
    assert dataset.metadata["tracking"] is True
    assert dataset.warnings == ()
    stats = dataset.stats
    assert stats.frame_count == 3
    assert stats.detection_count == 5
    assert stats.player_count == 3
    assert stats.goalkeeper_count == 1
    assert stats.ball_count == 1
    assert stats.uncalibrated_count == 1
    assert stats.skipped_frame_count == 0
    assert stats.skipped_record_count == 0
    assert stats.warning_count == 0
    assert dataset.estimated_array_bytes > 0
    assert sorted(dataset.frames) == [0, 2, 10]

    index = DetectionIndex(dataset, native_fps=30.0, frame_count=45)
    assert index.mapping_mode == "skip"
    assert index.frame_skip == 1
    frame_zero = index.frame(0)
    assert frame_zero is not None
    assert frame_zero.frame_index == 0
    assert frame_zero.source_frame_index == 0
    assert frame_zero.timestamp_ms == 0
    assert frame_zero.time_text == "00:00"
    assert [record.detection_id for record in frame_zero.detections] == [
        "player:0",
        "player:1",
        "goalkeeper:2",
        "ball:0",
    ]
    player_first, player_second, keeper, ball = frame_zero.detections
    assert player_first.kind == "player"
    assert player_first.source_id == "0"
    assert player_first.bbox == (100.0, 200.0, 140.0, 300.0)
    assert player_first.confidence == pytest.approx(0.91)
    assert player_first.pitch_coordinates == pytest.approx((52.4, 31.8))
    assert player_first.image_bottom_center is None
    assert player_second.pitch_coordinates is None
    assert player_second.image_bottom_center == pytest.approx((20.0, 60.0))
    assert keeper.pitch_coordinates == pytest.approx((98.5, 34.0))
    assert ball.kind == "ball"

    empty_frame = index.frame(2)
    assert empty_frame is not None
    assert empty_frame.detections == ()
    assert index.frame(1) is None
    assert index.frame(3) is None
    assert index.frame(10).time_text == "00:01"
    assert index.frame(10).timestamp_ms == 333


def test_prefixed_detection_file_discovers_prefixed_metadata(tmp_path: Path) -> None:
    json_path, metadata_path = write_detection_file(
        tmp_path,
        sample_reference_frames(),
        filename="match_raw_coordinates.json",
        metadata_filename="match_metadata.json",
        metadata={"fps": 25, "team_mapping": {"A": 1}, "tracking": False, "teams": True},
    )

    dataset = load_reference_detections(json_path)

    assert dataset.source_fps == 25.0
    assert dataset.metadata_path == str(metadata_path)
    assert dataset.metadata["tracking"] is False
    assert dataset.warnings == ()


def test_missing_and_invalid_metadata_reports_warnings(tmp_path: Path) -> None:
    json_path, _ = write_detection_file(
        tmp_path / "no_meta", sample_reference_frames(), include_metadata=False
    )
    dataset = load_reference_detections(json_path)
    assert dataset.source_fps is None
    assert dataset.metadata_path is None
    assert any("metadata.json was not found" in warning for warning in dataset.warnings)

    bad_json_dir = tmp_path / "bad_meta_json"
    bad_json_dir.mkdir()
    (bad_json_dir / "metadata.json").write_text("{not json", encoding="utf-8")
    json_bad, _ = write_detection_file(
        bad_json_dir, sample_reference_frames(), include_metadata=False
    )
    dataset = load_reference_detections(json_bad)
    assert dataset.source_fps is None
    assert any("Could not read detection metadata" in warning for warning in dataset.warnings)

    bad_fps_dir = tmp_path / "bad_fps"
    json_bad_fps, _ = write_detection_file(
        bad_fps_dir,
        sample_reference_frames(),
        metadata={"fps": "fast", "tracking": True},
    )
    dataset = load_reference_detections(json_bad_fps)
    assert dataset.source_fps is None
    assert any("no valid positive 'fps'" in warning for warning in dataset.warnings)

    not_object_dir = tmp_path / "metadata_list"
    not_object_dir.mkdir()
    (not_object_dir / "metadata.json").write_text("[1, 2]", encoding="utf-8")
    json_not_object, _ = write_detection_file(
        not_object_dir, sample_reference_frames(), include_metadata=False
    )
    dataset = load_reference_detections(json_not_object)
    assert dataset.source_fps is None
    assert any("not a JSON object" in warning for warning in dataset.warnings)


def test_detection_fps_override_and_explicit_metadata(tmp_path: Path) -> None:
    json_path, _ = write_detection_file(
        tmp_path,
        sample_reference_frames(),
        metadata={"fps": "invalid"},
    )
    dataset = load_reference_detections(json_path, detection_fps=24)
    assert dataset.source_fps == 24.0

    with pytest.raises(DetectionLoadError, match="positive finite number"):
        load_reference_detections(json_path, detection_fps=0)
    with pytest.raises(DetectionLoadError, match="positive finite number"):
        load_reference_detections(json_path, detection_fps=float("nan"))

    explicit = tmp_path / "explicit_meta.json"
    explicit.write_text(json.dumps({"fps": 60}), encoding="utf-8")
    dataset = load_reference_detections(json_path, metadata_path=explicit)
    assert dataset.source_fps == 60.0
    assert dataset.metadata_path == str(explicit)

    with pytest.raises(DetectionLoadError, match="metadata file not found"):
        load_reference_detections(json_path, metadata_path=tmp_path / "missing_meta.json")


def test_missing_or_unsupported_detection_files_raise(tmp_path: Path) -> None:
    with pytest.raises(DetectionLoadError, match="not found"):
        load_reference_detections(tmp_path / "missing.json")

    invalid = tmp_path / "invalid.json"
    invalid.write_text("{broken", encoding="utf-8")
    with pytest.raises(DetectionLoadError, match="Cannot read detection JSON"):
        load_reference_detections(invalid)

    for payload in ([], "frame", 4):
        path = tmp_path / "wrong_shape.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(DetectionLoadError, match="Unsupported detection JSON"):
            load_reference_detections(path)


def test_invalid_frames_classes_and_records_are_reported(tmp_path: Path) -> None:
    raw = {
        "bad-key": reference_frame(),
        "-1": reference_frame(),
        "0": "not-an-object",
        "1": {"Time": "00:00"},
        "3": {"Coordinates": []},
        "2": {
            "Coordinates": {
                "Player": {
                    "5": {
                        "BBox": [10, 20, 30, 40],
                        "Confidence": "bad",
                        "Transformed_Coordinates": [10, 20],
                    },
                    "6": {
                        "BBox": [11, 21, 31, 41],
                        "Transformed_Coordinates": [200, 20],
                        "Image_Bottom_center": ["x", 1],
                    },
                    "7": {
                        "BBox": [50, 60, 40, 70],
                        "Confidence": 0.5,
                        "Transformed_Coordinates": [10, 20],
                    },
                    "bad-entry": [],
                },
                "Ball": "oops",
                "UnknownClass": {"0": {"BBox": [0, 0, 1, 1]}},
            },
            "Time": "00:00",
        },
    }
    json_path, _ = write_detection_file(tmp_path, raw)

    dataset = load_reference_detections(json_path)

    stats = dataset.stats
    assert sorted(dataset.frames) == [2]
    assert stats.frame_count == 1
    assert stats.detection_count == 2
    assert stats.player_count == 2
    assert stats.ball_count == 0
    assert stats.goalkeeper_count == 0
    assert stats.uncalibrated_count == 1
    assert stats.skipped_frame_count == 5
    assert stats.skipped_record_count == 3
    assert stats.invalid_confidence_count == 2
    assert stats.invalid_pitch_coordinate_count == 1
    assert stats.warning_count == len(dataset.warnings)
    joined = "\n".join(dataset.warnings)
    assert "invalid or negative frame indices" in joined
    assert "invalid structure" in joined
    assert "Ignored unknown detection class" in joined
    assert "UnknownClass" in joined
    assert "invalid BBox" in joined
    assert "Confidence" in joined
    assert "Transformed_Coordinates" in joined
    assert "Image_Bottom_center" in joined
    assert "not objects" in joined

    frame = DetectionIndex(dataset, native_fps=30.0, frame_count=10).frame(2)
    assert frame is not None
    assert [record.detection_id for record in frame.detections] == ["player:0", "player:1"]
    player_first, player_second = frame.detections
    assert player_first.confidence is None
    assert player_first.pitch_coordinates == pytest.approx((10.0, 20.0))
    assert player_second.confidence is None
    assert player_second.pitch_coordinates is None
    assert player_second.image_bottom_center is None


def test_duplicate_integer_normalized_frame_keys_are_reported(tmp_path: Path) -> None:
    frames = {
        "04": reference_frame({"Player": {1: detection_entry(0, 0, 10, 10, pitch=(1.0, 2.0))}}),
        "4": reference_frame({"Player": {2: detection_entry(5, 5, 15, 15, pitch=(3.0, 4.0))}}),
    }
    json_path, _ = write_detection_file(tmp_path, frames)

    dataset = load_reference_detections(json_path)

    assert sorted(dataset.frames) == [4]
    assert dataset.stats.skipped_frame_count == 1
    assert any("duplicate detection frame key" in warning for warning in dataset.warnings)
    frame = DetectionIndex(dataset, native_fps=30.0, frame_count=10).frame(4)
    assert frame is not None
    assert [record.detection_id for record in frame.detections] == ["player:0"]


def test_person_ids_are_renumbered_per_frame_and_bounded(tmp_path: Path) -> None:
    frames = {
        0: reference_frame(
            {
                "Player": {
                    301: detection_entry(10, 10, 20, 30, pitch=(10.0, 10.0)),
                    302: detection_entry(30, 10, 40, 30, pitch=(20.0, 10.0)),
                },
                "Goalkeeper": {
                    477: detection_entry(80, 10, 90, 30, pitch=(5.0, 34.0)),
                },
                "Ball": {900: detection_entry(50, 40, 54, 44, pitch=(30.0, 20.0))},
            }
        ),
        1: reference_frame(
            {
                "Player": {
                    910: detection_entry(12, 12, 22, 32, pitch=(12.0, 10.0)),
                },
                "Goalkeeper": {
                    911: detection_entry(82, 12, 92, 32, pitch=(6.0, 34.0)),
                },
                "Ball": {912: detection_entry(52, 42, 56, 46, pitch=(31.0, 20.0))},
            }
        ),
    }
    json_path, _ = write_detection_file(tmp_path, frames)
    dataset = load_reference_detections(json_path)
    index = DetectionIndex(dataset, native_fps=30.0, frame_count=5)
    frame_zero = index.frame(0)
    frame_one = index.frame(1)
    assert frame_zero is not None and frame_one is not None
    assert [record.detection_id for record in frame_zero.detections] == [
        "player:0",
        "player:1",
        "goalkeeper:2",
        "ball:0",
    ]
    assert [record.detection_id for record in frame_one.detections] == [
        "player:0",
        "goalkeeper:1",
        "ball:0",
    ]

    crowded = {
        index: reference_frame(
            {
                "Player": {
                    index * 100 + offset: detection_entry(
                        offset * 4, 10, offset * 4 + 3, 30, pitch=(1.0, 1.0)
                    )
                    for offset in range(25)
                },
                "Goalkeeper": {5000 + index: detection_entry(120, 10, 130, 30, pitch=(2.0, 2.0))},
            }
        )
        for index in range(2)
    }
    crowded_path, _ = write_detection_file(tmp_path / "crowded", crowded)
    crowded_dataset = load_reference_detections(crowded_path)
    assert crowded_dataset.stats.player_count == 46
    assert crowded_dataset.stats.goalkeeper_count == 0
    assert crowded_dataset.stats.skipped_record_count == 6
    assert any("per-frame ID limit 22" in warning for warning in crowded_dataset.warnings)
    crowded_index = DetectionIndex(crowded_dataset, native_fps=30.0, frame_count=5)
    for frame_index in range(2):
        frame = crowded_index.frame(frame_index)
        assert frame is not None
        ids = [int(record.source_id) for record in frame.detections]
        assert ids == list(range(23))
        assert all(record.kind == "player" for record in frame.detections)


def test_large_detection_file_loads_with_compact_storage(tmp_path: Path) -> None:
    frame_count = 1000
    frames: dict[int, dict[str, object]] = {}
    for frame_index in range(frame_count):
        players = {
            player_id: detection_entry(
                10 + player_id * 5,
                20 + (frame_index % 7),
                20 + player_id * 5,
                50 + (frame_index % 7),
                confidence=0.8,
                pitch=(float(player_id), float(frame_index % 60)),
            )
            for player_id in range(22)
        }
        frames[frame_index] = reference_frame({"Player": players})
    json_path, _ = write_detection_file(tmp_path, frames)

    started = time.perf_counter()
    dataset = load_reference_detections(json_path)
    load_elapsed = time.perf_counter() - started

    assert dataset.stats.frame_count == frame_count
    assert dataset.stats.detection_count == frame_count * 22
    assert dataset.stats.skipped_record_count == 0
    assert dataset.estimated_array_bytes < 16 * 1024 * 1024
    assert load_elapsed < 15.0


def test_progressive_load_emits_raw_boxes_before_pitch_stabilization(
    tmp_path: Path,
) -> None:
    frames = {
        0: reference_frame(
            {"Ball": {7: detection_entry(280, 122, 320, 182, pitch=(10.0, 10.0))}},
            keypoints=affine_keypoints(),
        )
    }
    json_path, _ = write_detection_file(tmp_path, frames)
    partials: list[object] = []

    final = load_reference_detections(json_path, on_partial=partials.append)

    assert len(partials) == 1
    partial = partials[0]
    assert partial.pitch_stabilized is False
    assert final.pitch_stabilized is True
    assert partial.stats == final.stats
    assert partial.frames[0].homography is None
    assert final.frames[0].homography is not None
    partial_frame = DetectionIndex(partial, native_fps=30.0, frame_count=1).frame(0)
    final_frame = DetectionIndex(final, native_fps=30.0, frame_count=1).frame(0)
    assert partial_frame is not None and final_frame is not None
    partial_record = partial_frame.detections[0]
    final_record = final_frame.detections[0]
    assert partial_record.detection_id == "ball:0"
    assert final_record.detection_id == "ball:0"
    assert partial_record.bbox == final_record.bbox
    assert partial_frame.homography is None
    assert final_frame.homography is not None
    assert partial_frame.keypoints == final_frame.keypoints
    assert len(final_frame.keypoints) == len(affine_keypoints())
    assert partial_record.pitch_coordinates == pytest.approx((10.0, 10.0))
    assert final_record.pitch_coordinates == pytest.approx((70.0, 38.0), abs=1e-5)


def test_loader_keeps_recognized_finite_keypoints_only(tmp_path: Path) -> None:
    frames = {
        0: reference_frame(
            {},
            keypoints={
                "CENTER_CIRCLE_TL": [120, 80],
                "L_PENALTY_AREA_TL_CORNER": [60.5, 40.25],
                "UNKNOWN_LABEL": [10, 10],
                "L_GOAL_TL_POST": [50, 50],
                "BROKEN": [1, 2, 3],
                "BAD_TEXT": ["x", 20],
            },
        )
    }
    json_path, _ = write_detection_file(tmp_path, frames)

    dataset = load_reference_detections(json_path)
    frame = DetectionIndex(dataset, native_fps=30.0, frame_count=1).frame(0)

    assert frame is not None
    assert frame.keypoints == (
        ("CENTER_CIRCLE_TL", 120.0, 80.0),
        ("L_PENALTY_AREA_TL_CORNER", 60.5, 40.25),
    )


def test_progressive_load_can_be_cancelled_after_partial_dataset(tmp_path: Path) -> None:
    frames = {
        0: reference_frame(
            {"Ball": {7: detection_entry(280, 122, 320, 182, pitch=(10.0, 10.0))}},
            keypoints=affine_keypoints(),
        )
    }
    json_path, _ = write_detection_file(tmp_path, frames)
    partials: list[object] = []
    cancel = {"value": False}

    def on_partial(dataset: object) -> None:
        partials.append(dataset)
        cancel["value"] = True

    with pytest.raises(DetectionLoadCancelled):
        load_reference_detections(
            json_path,
            on_partial=on_partial,
            should_cancel=lambda: cancel["value"],
        )
    assert len(partials) == 1
    assert partials[0].pitch_stabilized is False


def test_extending_detection_file_keeps_prefix_stabilization_unchanged(tmp_path: Path) -> None:
    keypoints = affine_keypoints()
    prefix_frames = {
        0: reference_frame(
            {"Ball": {7: detection_entry(280, 122, 320, 182, pitch=(10.0, 10.0))}},
            keypoints=keypoints,
        )
    }
    extended_frames = {
        **prefix_frames,
        1: reference_frame(
            {"Ball": {7: detection_entry(284, 126, 324, 186, pitch=(11.0, 11.0))}},
            keypoints=keypoints,
        ),
    }
    prefix_path, _ = write_detection_file(tmp_path / "prefix", prefix_frames)
    extended_path, _ = write_detection_file(tmp_path / "extended", extended_frames)

    prefix = load_reference_detections(prefix_path)
    extended = load_reference_detections(extended_path)

    prefix_frame = prefix.frames[0]
    extended_frame = extended.frames[0]
    assert prefix_frame.homography is not None
    assert extended_frame.homography is not None
    assert np.allclose(
        prefix_frame.homography.image_to_pitch,
        extended_frame.homography.image_to_pitch,
    )
    assert np.allclose(prefix_frame.pitch, extended_frame.pitch, equal_nan=True)


def test_supplied_homography_bypasses_legacy_stabilization(tmp_path: Path) -> None:
    matrix = np.array([[0.1, 0.0, 5.0], [0.0, 0.1, 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    frames = {
        0: reference_frame(
            {"Player": {"1": detection_entry(80.0, 40.0, 120.0, 140.0, pitch=(1.0, 1.0))}},
            keypoints={},
            homography=matrix.reshape(-1).tolist(),
        ),
        1: reference_frame(
            {
                "Player": {
                    "1": detection_entry(
                        180.0, 40.0, 220.0, 240.0, pitch=None, bottom_center=(200.0, 240.0)
                    )
                }
            },
            keypoints={},
            homography=matrix.reshape(-1).tolist(),
        ),
    }
    json_path, _ = write_detection_file(tmp_path, frames)

    dataset = load_reference_detections(json_path)
    index = DetectionIndex(dataset, native_fps=30.0, frame_count=2)
    first = index.frame(0)
    second = index.frame(1)
    assert first is not None and second is not None
    assert first.homography is not None and second.homography is not None
    assert first.detections[0].pitch_coordinates == pytest.approx((15.0, 16.0), abs=1e-4)
    assert second.detections[0].pitch_coordinates == pytest.approx((25.0, 26.0), abs=1e-4)


def test_supplied_null_homography_keeps_raw_pitch_fallback(tmp_path: Path) -> None:
    frames = {
        0: reference_frame(
            {"Player": {"1": detection_entry(100.0, 200.0, 140.0, 300.0, pitch=(52.4, 31.8))}},
            keypoints={},
            homography=None,
        )
    }
    json_path, _ = write_detection_file(tmp_path, frames)
    dataset = load_reference_detections(json_path)
    frame = DetectionIndex(dataset, native_fps=30.0, frame_count=1).frame(0)
    assert frame is not None
    assert frame.homography is None
    assert frame.detections[0].pitch_coordinates == pytest.approx((52.4, 31.8))


def test_supplied_homography_validates_malformed_values(tmp_path: Path) -> None:
    frames = {
        0: reference_frame(
            {"Player": {"1": detection_entry(100.0, 200.0, 140.0, 300.0, pitch=(52.4, 31.8))}},
            keypoints={},
            homography=[1.0, 2.0, 3.0],
        )
    }
    json_path, _ = write_detection_file(tmp_path, frames)
    dataset = load_reference_detections(json_path)
    frame = DetectionIndex(dataset, native_fps=30.0, frame_count=1).frame(0)
    assert frame is not None
    assert frame.homography is None
    assert frame.detections[0].pitch_coordinates == pytest.approx((52.4, 31.8))
