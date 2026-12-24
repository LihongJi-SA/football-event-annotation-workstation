from __future__ import annotations

import time
from pathlib import Path

import pytest

from app.detection.detection_index import DetectionIndex
from app.detection.detection_loader import load_reference_detections
from tests.detection_fixtures import (
    detection_entry,
    reference_frame,
    sample_reference_frames,
    write_detection_file,
)


def _index_for(
    tmp_path: Path,
    frames: dict[int, dict[str, object]],
    *,
    source_fps: float = 30.0,
    native_fps: float | None = 30.0,
    frame_count: int | None = None,
) -> DetectionIndex:
    json_path, _ = write_detection_file(
        tmp_path,
        frames,
        metadata={"fps": source_fps, "tracking": True},
    )
    dataset = load_reference_detections(json_path)
    return DetectionIndex(dataset, native_fps=native_fps, frame_count=frame_count)


def _one_player_frames(indices: list[int]) -> dict[int, dict[str, object]]:
    return {
        index: reference_frame(
            {"Player": {1: detection_entry(0, 0, 10, 10, pitch=(float(index), 1.0))}}
        )
        for index in indices
    }


def test_exact_frame_specific_lookup_at_equal_rates(tmp_path: Path) -> None:
    json_path, _ = write_detection_file(tmp_path, sample_reference_frames())
    dataset = load_reference_detections(json_path)
    index = DetectionIndex(dataset, native_fps=30.0, frame_count=45)

    assert index.frame_skip == 1
    assert index.mapped_frame_count == 3
    assert index.mapped_frame_indices() == (0, 2, 10)
    assert 0 in index
    assert 1 not in index
    assert index.detections_for_frame(0)[0].pitch_coordinates == pytest.approx((52.4, 31.8))
    assert index.detections_for_frame(10)[0].pitch_coordinates == pytest.approx((60.0, 20.0))
    assert index.detections_for_frame(1) == ()
    assert index.frame(1) is None
    assert index.warnings == ()


def test_skip_mapping_when_detections_sampled_below_native_fps(tmp_path: Path) -> None:
    frames = _one_player_frames([0, 5, 10])
    index = _index_for(tmp_path, frames, source_fps=30.0, native_fps=60.0, frame_count=19)

    assert index.mapping_mode == "skip"
    assert index.frame_skip == 2
    assert index.mapped_frame_count == 2
    assert index.mapped_frame_indices() == (0, 10)
    assert 5 not in index
    assert index.frame(5) is None
    hit = index.frame(10)
    assert hit is not None
    assert hit.frame_index == 10
    assert hit.source_frame_index == 5
    assert hit.timestamp_ms == 167
    assert hit.detections[0].pitch_coordinates == pytest.approx((5.0, 1.0))
    assert index.frame(11) is None
    assert any("beyond the video frame range" in warning for warning in index.warnings)


def test_unknown_sampling_or_video_fps_warns_and_maps_identity(tmp_path: Path) -> None:
    json_path, _ = write_detection_file(
        tmp_path / "no_meta", _one_player_frames([0, 5]), include_metadata=False
    )
    dataset = load_reference_detections(json_path)
    index_no_sampling = DetectionIndex(dataset, native_fps=30.0, frame_count=45)
    assert index_no_sampling.mapping_mode == "identity_unknown_sampling_fps"
    assert index_no_sampling.frame_skip == 1
    assert index_no_sampling.mapped_frame_indices() == (0, 5)
    assert any("1:1" in warning for warning in index_no_sampling.warnings)

    json_meta, _ = write_detection_file(
        tmp_path / "with_meta", _one_player_frames([0, 5]), metadata={"fps": 30}
    )
    dataset_meta = load_reference_detections(json_meta)
    index_no_video = DetectionIndex(dataset_meta, native_fps=None, frame_count=None)
    assert index_no_video.mapping_mode == "identity_unknown_video_fps"
    assert index_no_video.frame_skip == 1
    assert index_no_video.mapped_frame_indices() == (0, 5)
    assert any("Video frame rate is unknown" in warning for warning in index_no_video.warnings)


def test_rebinding_index_to_video_metadata_changes_mapping(tmp_path: Path) -> None:
    json_path, _ = write_detection_file(tmp_path, _one_player_frames([0, 5, 10]))
    dataset = load_reference_detections(json_path)

    unbound = DetectionIndex(dataset, native_fps=None, frame_count=None)
    assert unbound.mapped_frame_indices() == (0, 5, 10)
    assert 5 in unbound

    bound = DetectionIndex(dataset, native_fps=60.0, frame_count=45)
    assert bound.frame_skip == 2
    assert bound.mapped_frame_indices() == (0, 10, 20)
    assert 5 not in bound
    assert 10 in bound
    assert bound.frame(10).source_frame_index == 5
    assert bound.frame(20).source_frame_index == 10


def test_non_divisor_sampling_rate_warns_and_rounds(tmp_path: Path) -> None:
    frames = _one_player_frames([0, 1, 2])
    index = _index_for(tmp_path, frames, source_fps=25.0, native_fps=30.0, frame_count=100)

    assert index.mapping_mode == "rounded"
    assert index.frame_skip is None
    assert index.mapped_frame_indices() == (0, 1, 2)
    assert any("does not evenly divide" in warning for warning in index.warnings)


def test_higher_detection_sampling_rate_warns_and_keeps_first_duplicate(
    tmp_path: Path,
) -> None:
    frames = _one_player_frames([0, 1, 2, 3, 4])
    index = _index_for(tmp_path, frames, source_fps=60.0, native_fps=30.0)

    assert index.mapping_mode == "rounded"
    assert index.frame_skip is None
    assert any("exceeds video frame rate" in warning for warning in index.warnings)
    assert any("same native frame" in warning for warning in index.warnings)
    assert index.frame(0).source_frame_index == 0
    assert index.mapped_frame_count < 5


def test_frame_view_cache_and_missing_frames(tmp_path: Path) -> None:
    json_path, _ = write_detection_file(tmp_path, sample_reference_frames())
    index = DetectionIndex(
        load_reference_detections(json_path), native_fps=30.0, frame_count=45, view_cache_size=2
    )

    first = index.frame(0)
    assert first is index.frame(0)
    assert first is not None
    assert first.detections[0].detection_id == "player:0"
    with pytest.raises(AttributeError):
        first.frame_index = 99
    assert index.frame(2) is not None
    assert index.frame(10) is not None
    index.clear_cache()
    assert index.frame(0) is not first
    assert index.frame(999) is None


def test_large_index_lookup_performance(tmp_path: Path) -> None:
    frame_count = 1000
    frames = {
        frame_index: reference_frame(
            {
                "Player": {
                    player_id: detection_entry(
                        player_id * 10,
                        20,
                        player_id * 10 + 8,
                        60,
                        pitch=(float(player_id), float(frame_index % 60)),
                    )
                    for player_id in range(10)
                }
            }
        )
        for frame_index in range(frame_count)
    }
    json_path, _ = write_detection_file(tmp_path, frames)
    dataset = load_reference_detections(json_path)
    index = DetectionIndex(dataset, native_fps=30.0, frame_count=frame_count)

    started = time.perf_counter()
    checksum = 0
    lookups = 2000
    for i in range(lookups):
        target = (i * 37) % frame_count
        view = index.frame(target)
        if view is not None:
            checksum += len(view.detections)
    elapsed = time.perf_counter() - started
    average_ms = elapsed / lookups * 1000.0

    assert checksum == lookups * 10
    assert average_ms < 5.0, f"detection lookup averaged {average_ms:.3f} ms"
