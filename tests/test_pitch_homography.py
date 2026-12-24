from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from app.detection.detection_index import DetectionIndex
from app.detection.detection_loader import load_reference_detections
from app.detection.pitch_homography import (
    KEYPOINT_PITCH_POINTS,
    PITCH_CENTER_CIRCLE_RADIUS_M,
    PITCH_CENTER_CIRCLE_SAMPLES,
    PITCH_LINE_SEGMENTS,
    PitchHomography,
    pitch_homography_from_keypoints,
    project_pitch_circle,
    project_pitch_lines,
)
from tests.detection_fixtures import reference_frame, write_detection_file


def affine_keypoints(
    *,
    scale_x: float = 4.0,
    scale_y: float = 4.0,
    offset_x: float = 20.0,
    offset_y: float = 30.0,
) -> dict[str, list[float]]:
    return {
        label: [offset_x + scale_x * x, offset_y + scale_y * y]
        for label, (x, y) in KEYPOINT_PITCH_POINTS.items()
    }


def transform_pitch_keypoints(
    pitch_to_image: np.ndarray,
) -> dict[str, list[float]]:
    keypoints: dict[str, list[float]] = {}
    for label, (x, y) in KEYPOINT_PITCH_POINTS.items():
        vector = pitch_to_image @ np.array([x, y, 1.0])
        keypoints[label] = [float(vector[0] / vector[2]), float(vector[1] / vector[2])]
    return keypoints


def test_fits_affine_homography_and_projects_pitch_lines() -> None:
    points = affine_keypoints()
    homography = pitch_homography_from_keypoints(points)
    assert homography is not None
    assert isinstance(homography, PitchHomography)
    assert homography.keypoint_count == len(KEYPOINT_PITCH_POINTS)

    assert homography.pitch_to_image_point(0.0, 0.0) == pytest.approx((20.0, 30.0))
    assert homography.pitch_to_image_point(105.0, 68.0) == pytest.approx((440.0, 302.0))
    assert homography.image_to_pitch_point(20.0, 30.0) == pytest.approx((0.0, 0.0))
    assert homography.image_to_pitch_point(440.0, 302.0) == pytest.approx((105.0, 68.0))
    assert homography.image_to_pitch_point(300.0, 182.0) == pytest.approx((70.0, 38.0))

    projected = project_pitch_lines(homography, 640.0, 480.0)
    assert len(projected) == len(PITCH_LINE_SEGMENTS)
    assert projected[0] == pytest.approx((20.0, 30.0, 440.0, 30.0))
    assert projected[1] == pytest.approx((440.0, 30.0, 440.0, 302.0))
    assert projected[4] == pytest.approx((230.0, 30.0, 230.0, 302.0))

    clipped = project_pitch_lines(homography, 300.0, 200.0)
    assert clipped
    for x1, y1, x2, y2 in clipped:
        assert 0.0 <= x1 <= 300.0
        assert 0.0 <= x2 <= 300.0
        assert 0.0 <= y1 <= 200.0
        assert 0.0 <= y2 <= 200.0
    assert clipped[0] == pytest.approx((20.0, 30.0, 300.0, 30.0))

    circle = project_pitch_circle(homography, 640.0, 480.0)
    assert len(circle) == PITCH_CENTER_CIRCLE_SAMPLES
    center_x = 20.0 + 4.0 * (105.0 / 2.0)
    center_y = 30.0 + 4.0 * (68.0 / 2.0)
    radius_px = 4.0 * PITCH_CENTER_CIRCLE_RADIUS_M
    for x1, y1, x2, y2 in circle:
        for x, y in ((x1, y1), (x2, y2)):
            assert 0.0 <= x <= 640.0
            assert 0.0 <= y <= 480.0
            assert math.hypot(x - center_x, y - center_y) == pytest.approx(radius_px, abs=0.05)

    clipped_circle = project_pitch_circle(homography, 300.0, 200.0)
    assert 0 < len(clipped_circle) < PITCH_CENTER_CIRCLE_SAMPLES
    for x1, y1, x2, y2 in clipped_circle:
        assert 0.0 <= x1 <= 300.0 and 0.0 <= x2 <= 300.0
        assert 0.0 <= y1 <= 200.0 and 0.0 <= y2 <= 200.0
    assert project_pitch_circle(homography, 640.0, 480.0, radius=0.0) == ()
    assert project_pitch_circle(homography, 640.0, 480.0, samples=2) == ()
    assert project_pitch_circle(homography, 0.0, 480.0) == ()


def test_fits_perspective_homography_with_nonuniform_scale() -> None:
    pitch_to_image = np.array(
        [
            [3.2, 0.7, 40.0],
            [-0.2, 2.5, 80.0],
            [0.004, 0.006, 1.0],
        ],
        dtype=np.float64,
    )
    points = transform_pitch_keypoints(pitch_to_image)
    homography = pitch_homography_from_keypoints(points)
    assert homography is not None
    assert homography.front_sign == 1
    for label, expected in points.items():
        pitch_x, pitch_y = KEYPOINT_PITCH_POINTS[label]
        projected = homography.pitch_to_image_point(pitch_x, pitch_y)
        assert projected == pytest.approx(tuple(expected), abs=1e-5)


def test_rejects_missing_malformed_and_degenerate_keypoints() -> None:
    assert pitch_homography_from_keypoints(None) is None
    assert pitch_homography_from_keypoints([]) is None
    assert pitch_homography_from_keypoints({"unknown": [1, 2]}) is None
    assert (
        pitch_homography_from_keypoints(
            {
                "TL_PITCH_CORNER": [0, 0],
                "TR_PITCH_CORNER": [105, 0],
                "BR_PITCH_CORNER": [105, 68],
                "BL_PITCH_CORNER": ["bad", 68],
                "CENTER_MARK": [True, 34],
            }
        )
        is None
    )

    points = affine_keypoints()
    only_three = {
        "TL_PITCH_CORNER": points["TL_PITCH_CORNER"],
        "TR_PITCH_CORNER": points["TR_PITCH_CORNER"],
        "BR_PITCH_CORNER": points["BR_PITCH_CORNER"],
    }
    assert pitch_homography_from_keypoints(only_three) is None

    collinear_world = {
        "TL_PITCH_CORNER": [100.0, 10.0],
        "BL_PITCH_CORNER": [100.0, 110.0],
        "L_PENALTY_AREA_TL_CORNER": [100.0, 50.0],
        "L_PENALTY_AREA_BL_CORNER": [100.0, 90.0],
    }
    assert pitch_homography_from_keypoints(collinear_world) is None


def test_rejects_horizon_crossing_keypoint_fit() -> None:
    pitch_to_image = np.array(
        [
            [1.0, 0.1, 5.0],
            [0.0, 2.0, 10.0],
            [-0.03, 0.02, 1.0],
        ],
        dtype=np.float64,
    )
    labels = (
        "TL_PITCH_CORNER",
        "BL_PITCH_CORNER",
        "L_PENALTY_MARK",
        "LEFT_CIRCLE_R",
        "CENTER_MARK",
    )
    transformed = transform_pitch_keypoints(pitch_to_image)
    points = {label: transformed[label] for label in labels}
    assert pitch_homography_from_keypoints(points) is None

    all_points = transform_pitch_keypoints(pitch_to_image)
    assert pitch_homography_from_keypoints(all_points) is None


def test_projection_rejects_horizon_crossing_homography_and_skips_offscreen_segments() -> None:
    pitch_to_image = np.array(
        [
            [1.0, 0.1, 5.0],
            [0.0, 2.0, 10.0],
            [-0.03, 0.02, 1.0],
        ],
        dtype=np.float64,
    )
    crossing = PitchHomography(
        image_to_pitch=np.linalg.inv(pitch_to_image),
        pitch_to_image=pitch_to_image,
        keypoint_count=5,
        front_sign=1,
    )
    assert project_pitch_lines(crossing, 800.0, 600.0) == ()
    ray = project_pitch_lines(
        crossing,
        800.0,
        600.0,
        segments=(((52.5, 0.0), (52.5, 68.0)),),
    )
    assert ray == ()
    assert project_pitch_circle(crossing, 800.0, 600.0) == ()

    homography = pitch_homography_from_keypoints(affine_keypoints())
    assert homography is not None
    offscreen = project_pitch_lines(
        homography,
        640.0,
        480.0,
        segments=(((200.0, 0.0), (200.0, 68.0)),),
    )
    assert offscreen == ()
    clipped = project_pitch_lines(
        homography,
        640.0,
        480.0,
        segments=(((105.0, 0.0), (105.0, 68.0)),),
    )
    assert clipped == (pytest.approx((440.0, 30.0, 440.0, 302.0)),)


def test_loader_and_index_propagate_per_frame_homography(tmp_path: Path) -> None:
    frames = {
        0: reference_frame(keypoints=affine_keypoints()),
        5: reference_frame(keypoints={"unknown": [1, 2], "TL_PITCH_CORNER": [10, 10]}),
        40: reference_frame(keypoints={"unknown": [1, 2], "TL_PITCH_CORNER": [10, 10]}),
    }
    json_path, _ = write_detection_file(tmp_path, frames)

    dataset = load_reference_detections(json_path)
    assert dataset.warnings == ()
    frame_zero = dataset.frames[0]
    assert frame_zero.homography is not None
    assert frame_zero.homography.pitch_to_image_point(0.0, 0.0) == pytest.approx((20.0, 30.0))
    frame_five = dataset.frames[5]
    assert frame_five.homography is not None
    assert frame_five.homography.pitch_to_image_point(0.0, 0.0) == pytest.approx((20.0, 30.0))
    assert dataset.frames[40].homography is None

    index = DetectionIndex(dataset, native_fps=30.0, frame_count=60)
    view_zero = index.frame(0)
    assert view_zero is not None
    assert view_zero.homography is frame_zero.homography
    view_five = index.frame(5)
    assert view_five is not None
    assert view_five.homography is frame_five.homography
    view_forty = index.frame(40)
    assert view_forty is not None
    assert view_forty.homography is None
