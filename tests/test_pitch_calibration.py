from __future__ import annotations

import importlib
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pc = importlib.import_module("pipeline.geometry.pitch_calibration")
GROUND_TRUTH_POINTS = pc.GROUND_TRUTH_POINTS
NOT_ON_PLANE = pc.NOT_ON_PLANE
PITCH_POINTS_TO_INTERSECTION = pc.PITCH_POINTS_TO_INTERSECTION

_PITCH_QUAD = np.array([[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0]], dtype=np.float32)
_IMAGE_QUAD = np.array(
    [[-120.0, 1100.0], [2040.0, 1100.0], [1840.0, -20.0], [80.0, -20.0]],
    dtype=np.float32,
)
TRUE_P2I = cv2.getPerspectiveTransform(_PITCH_QUAD, _IMAGE_QUAD).astype(np.float64)
TRUE_P2I = TRUE_P2I / np.max(np.abs(TRUE_P2I))


def _project_points(matrix, points):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    q = pts @ matrix[:, :2].T + matrix[:, 2]
    return q[:, :2] / q[:, 2:3]


def _visible_keypoints(noise: float = 0.0, seed: int = 0, mirror: bool = False):
    rng = np.random.default_rng(seed)
    items = []
    for label, (_x, _y, z) in GROUND_TRUTH_POINTS.items():
        if z != 0.0:
            continue
        if PITCH_POINTS_TO_INTERSECTION[label] in NOT_ON_PLANE:
            continue
        mapped = pc.LR_SIDES_MAPPING.get(label, label) if mirror else label
        point = pc.keypoint_world(mapped)
        if point is None:
            continue
        projected = _project_points(TRUE_P2I, [point])[0]
        if not (20 <= projected[0] <= 1900 and 20 <= projected[1] <= 1060):
            continue
        items.append(
            (
                label,
                float(projected[0] + rng.normal(0.0, noise)),
                float(projected[1] + rng.normal(0.0, noise)),
                0.8,
            )
        )
    return items


def _probes():
    return [(350.0, 820.0), (1550.0, 820.0), (650.0, 400.0), (1300.0, 400.0), (950.0, 960.0)]


def test_fit_homography_observation_removes_outliers_and_is_accurate():
    items = _visible_keypoints(noise=0.6, seed=3)
    assert len(items) >= 8
    items.append(("CENTER_MARK", 30.0, 30.0, 0.9))
    result = pc.fit_homography_observation(items, (1080, 1920), _probes())
    assert result is not None
    assert result["mirrored"] is False
    assert result["inlier_count"] >= 8
    grid = np.array([[x, y] for x in (10.0, 35.0, 52.5, 80.0) for y in (10.0, 34.0, 58.0)])
    expected = _project_points(TRUE_P2I, grid)
    actual = _project_points(result["P"], grid)
    error = np.linalg.norm(expected - actual, axis=1)
    assert float(np.median(error)) < 1.5
    assert float(np.max(error)) < 4.0


def test_fit_homography_observation_supports_mirrored_labels():
    items = _visible_keypoints(noise=0.4, seed=5, mirror=True)
    result = pc.fit_homography_observation(items, (1080, 1920), _probes())
    assert result is not None
    assert result["mirrored"] is True
    grid = np.array([[30.0, 20.0], [70.0, 45.0]])
    expected = _project_points(TRUE_P2I, grid)
    actual = _project_points(result["P"], grid)
    assert float(np.max(np.linalg.norm(expected - actual, axis=1))) < 3.0


def test_center_circle_only_observation_is_not_well_conditioned():
    labels = {
        "CENTER_MARK",
        "T_HALFWAY_LINE_AND_CENTER_CIRCLE_INTERSECTION",
        "B_HALFWAY_LINE_AND_CENTER_CIRCLE_INTERSECTION",
        "CENTER_CIRCLE_TANGENT_TL",
        "CENTER_CIRCLE_TANGENT_BR",
    }
    items = [item for item in _visible_keypoints(noise=0.3, seed=7) if item[0] in labels]
    assert len(items) >= 4
    result = pc.fit_homography_observation(items, (1080, 1920), _probes())
    if result is not None:
        median, p90 = result["uncertainty"]
        assert p90 > pc.STRONG_MAX_UNCERTAINTY_P90 or median > pc.STRONG_MAX_UNCERTAINTY_MED


def test_keypoint_world_rejects_off_plane_landmarks():
    assert pc.keypoint_world("CENTER_MARK") == (52.5, 34.0)
    assert pc.keypoint_world("L_GOAL_TL_POST") is None
    assert pc.keypoint_world("UNKNOWN") is None


def test_line_support_scores_true_homography_above_perturbed():
    height, width = 1080, 1920
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (110, 140, 160)
    for start, end in pc._LINE_SEGMENTS:
        projected = _project_points(TRUE_P2I, [start, end])
        if not np.isfinite(projected).all():
            continue
        cv2.line(
            image,
            (int(round(projected[0, 0])), int(round(projected[0, 1]))),
            (int(round(projected[1, 0])), int(round(projected[1, 1]))),
            (235, 240, 240),
            2,
        )
    angle = math.radians(4.0)
    shift = np.array(
        [
            [math.cos(angle), -math.sin(angle), 14.0],
            [math.sin(angle), math.cos(angle), -9.0],
            [0.0, 0.0, 1.0],
        ]
    )
    bad_p2i = shift @ TRUE_P2I
    response = pc.line_response(image)
    grass_mask = pc.field_mask(image)
    good = pc.line_support_score(TRUE_P2I, image.shape, response, grass_mask=grass_mask)
    bad = pc.line_support_score(bad_p2i, image.shape, response, grass_mask=grass_mask)
    assert good is not None
    if bad is None:
        return
    assert good["mean"] > bad["mean"]
    assert good["fraction"] > bad["fraction"]


def test_estimate_pitch_motion_recovers_known_translation_scale():
    rng = np.random.default_rng(11)
    base = rng.integers(60, 180, size=(240, 320, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 1.2)
    cv2.rectangle(base, (40, 40), (280, 200), (200, 205, 205), 2)
    true_step = np.array(
        [
            [1.03, 0.004, 5.0],
            [-0.003, 1.02, -2.5],
            [0.0, 0.0, 1.0],
        ]
    )
    moved = cv2.warpPerspective(base, true_step, (320, 240))
    gray_prev = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    gray_cur = cv2.cvtColor(moved, cv2.COLOR_BGR2GRAY)
    mask = np.full(gray_prev.shape, 255, dtype=np.uint8)
    estimate, info = pc.estimate_pitch_motion(gray_prev, gray_cur, mask, scale=1.0)
    assert estimate is not None
    assert info["inliers"] >= pc.MIN_MOTION_INLIERS
    points = np.array([[40.0, 40.0], [280.0, 40.0], [160.0, 200.0]], dtype=np.float64)
    expected = _project_points(true_step, points)
    actual = _project_points(estimate, points)
    assert float(np.max(np.linalg.norm(expected - actual, axis=1))) < 0.5


def test_app_homography_flips_pitch_y_axis():
    p2i_yup = TRUE_P2I
    h_yup = np.linalg.inv(p2i_yup)
    app = pc.make_app_homography(h_yup)
    assert app is not None
    point = np.array([[[300.0, 200.0]]], dtype=np.float64)
    world_yup = _project_points(h_yup, point.reshape(-1, 2))[0]
    world_app = _project_points(app, point.reshape(-1, 2))[0]
    assert world_app[0] == pytest.approx(world_yup[0], abs=1e-5)
    assert world_app[1] == pytest.approx(68.0 - world_yup[1], abs=1e-5)


def test_frame_mean_diff_separates_camera_cuts():
    rng = np.random.default_rng(5)
    first = rng.integers(0, 255, size=(120, 160), dtype=np.uint8)
    same = first.copy()
    cut = (first.astype(np.int32) + 80).clip(0, 255).astype(np.uint8)
    assert pc.frame_mean_diff(first, same) == pytest.approx(0.0)
    assert pc.frame_mean_diff(first, cut) > pc.CUT_MEAN_DIFF
