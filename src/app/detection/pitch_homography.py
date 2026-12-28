from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

PITCH_WIDTH_M = 105.0
PITCH_HEIGHT_M = 68.0
PITCH_CENTER_CIRCLE_RADIUS_M = 9.15
PITCH_CENTER_CIRCLE_SAMPLES = 96

Point2D = tuple[float, float]
Segment2D = tuple[Point2D, Point2D]

KEYPOINT_PITCH_POINTS: dict[str, Point2D] = {
    "CENTER_MARK": (52.5, 34.0),
    "TL_PITCH_CORNER": (0.0, 0.0),
    "BL_PITCH_CORNER": (0.0, 68.0),
    "TR_PITCH_CORNER": (105.0, 0.0),
    "BR_PITCH_CORNER": (105.0, 68.0),
    "L_PENALTY_MARK": (11.0, 34.0),
    "R_PENALTY_MARK": (94.0, 34.0),
    "L_PENALTY_AREA_TL_CORNER": (0.0, 13.84),
    "L_PENALTY_AREA_TR_CORNER": (16.5, 13.84),
    "L_PENALTY_AREA_BL_CORNER": (0.0, 54.16),
    "L_PENALTY_AREA_BR_CORNER": (16.5, 54.16),
    "R_PENALTY_AREA_TL_CORNER": (88.5, 13.84),
    "R_PENALTY_AREA_TR_CORNER": (105.0, 13.84),
    "R_PENALTY_AREA_BL_CORNER": (88.5, 54.16),
    "R_PENALTY_AREA_BR_CORNER": (105.0, 54.16),
    "L_GOAL_AREA_TL_CORNER": (0.0, 24.84),
    "L_GOAL_AREA_TR_CORNER": (5.5, 24.84),
    "L_GOAL_AREA_BL_CORNER": (0.0, 43.16),
    "L_GOAL_AREA_BR_CORNER": (5.5, 43.16),
    "R_GOAL_AREA_TL_CORNER": (99.5, 24.84),
    "R_GOAL_AREA_TR_CORNER": (105.0, 24.84),
    "R_GOAL_AREA_BL_CORNER": (99.5, 43.16),
    "R_GOAL_AREA_BR_CORNER": (105.0, 43.16),
    "L_GOAL_BL_POST": (0.0, 37.66),
    "L_GOAL_BR_POST": (0.0, 30.34),
    "R_GOAL_BL_POST": (105.0, 30.34),
    "R_GOAL_BR_POST": (105.0, 37.66),
    "T_TOUCH_AND_HALFWAY_LINES_INTERSECTION": (52.5, 0.0),
    "B_TOUCH_AND_HALFWAY_LINES_INTERSECTION": (52.5, 68.0),
    "T_HALFWAY_LINE_AND_CENTER_CIRCLE_INTERSECTION": (52.5, 24.85),
    "B_HALFWAY_LINE_AND_CENTER_CIRCLE_INTERSECTION": (52.5, 43.15),
    "TL_16M_LINE_AND_PENALTY_ARC_INTERSECTION": (16.5, 26.687510683768487),
    "BL_16M_LINE_AND_PENALTY_ARC_INTERSECTION": (16.5, 41.31248931623151),
    "TR_16M_LINE_AND_PENALTY_ARC_INTERSECTION": (88.5, 26.687510683768487),
    "BR_16M_LINE_AND_PENALTY_ARC_INTERSECTION": (88.5, 41.31248931623151),
    "CENTER_CIRCLE_TANGENT_TR": (61.31243189346428, 31.537573529411766),
    "CENTER_CIRCLE_TANGENT_TL": (43.68756810653572, 31.53757352941176),
    "CENTER_CIRCLE_TANGENT_BR": (61.31243189346428, 36.462426470588234),
    "CENTER_CIRCLE_TANGENT_BL": (43.68756810653572, 36.46242647058824),
    "CENTER_CIRCLE_TR": (58.97002704785691, 27.52997295214309),
    "CENTER_CIRCLE_TL": (46.02997295214309, 27.52997295214309),
    "CENTER_CIRCLE_BR": (58.97002704785691, 40.47002704785691),
    "CENTER_CIRCLE_BL": (46.02997295214309, 40.47002704785691),
    "CENTER_CIRCLE_R": (61.65, 34.0),
    "CENTER_CIRCLE_L": (43.35, 34.0),
    "LEFT_CIRCLE_R": (20.15, 34.0),
    "RIGHT_CIRCLE_L": (84.85, 34.0),
    "LEFT_CIRCLE_TANGENT_T": (19.9906727467215, 32.29991071959168),
    "LEFT_CIRCLE_TANGENT_B": (19.9906727467215, 35.70008928040832),
    "L_MIDDLE_PENALTY": (16.5, 34.0),
    "RIGHT_CIRCLE_TANGENT_T": (85.0093272532785, 32.29991071959168),
    "RIGHT_CIRCLE_TANGENT_B": (85.0093272532785, 35.70008928040832),
    "R_MIDDLE_PENALTY": (88.5, 34.0),
}

KEYPOINT_COORDINATE_LANDMARKS: dict[str, Point2D] = {
    "CENTER_MARK": (52.5, 34.0),
    "L_PENALTY_AREA_TR_CORNER": (16.5, 13.84),
    "L_PENALTY_AREA_BR_CORNER": (16.5, 54.16),
    "R_PENALTY_AREA_TL_CORNER": (88.5, 13.84),
    "R_PENALTY_AREA_BL_CORNER": (88.5, 54.16),
    "L_GOAL_AREA_TR_CORNER": (5.5, 24.84),
    "L_GOAL_AREA_BR_CORNER": (5.5, 43.16),
    "R_GOAL_AREA_TL_CORNER": (99.5, 24.84),
    "R_GOAL_AREA_BL_CORNER": (99.5, 43.16),
}


def format_keypoint_coordinate(label: str) -> str | None:
    point = KEYPOINT_COORDINATE_LANDMARKS.get(label)
    if point is None:
        return None
    x = int(math.floor(point[0] + 0.5))
    y = int(math.floor(point[1] + 0.5))
    return f"({x},{y})"


PITCH_LINE_SEGMENTS: tuple[Segment2D, ...] = (
    ((0.0, 0.0), (105.0, 0.0)),
    ((105.0, 0.0), (105.0, 68.0)),
    ((105.0, 68.0), (0.0, 68.0)),
    ((0.0, 68.0), (0.0, 0.0)),
    ((52.5, 0.0), (52.5, 68.0)),
    ((16.5, 13.84), (16.5, 54.16)),
    ((0.0, 13.84), (16.5, 13.84)),
    ((0.0, 54.16), (16.5, 54.16)),
    ((5.5, 24.84), (5.5, 43.16)),
    ((0.0, 24.84), (5.5, 24.84)),
    ((0.0, 43.16), (5.5, 43.16)),
    ((88.5, 13.84), (88.5, 54.16)),
    ((88.5, 13.84), (105.0, 13.84)),
    ((88.5, 54.16), (105.0, 54.16)),
    ((99.5, 24.84), (99.5, 43.16)),
    ((99.5, 24.84), (105.0, 24.84)),
    ((99.5, 43.16), (105.0, 43.16)),
)

_DENOMINATOR_EPSILON = 1e-10
_MAX_PROJECTED_COORDINATE = 1e9
_KEYPOINT_INLIER_TOLERANCE_M = 5.0
_KEYPOINT_IMAGE_TOLERANCE_PX = 25.0


@dataclass(frozen=True, slots=True)
class PitchHomography:
    image_to_pitch: np.ndarray
    pitch_to_image: np.ndarray
    keypoint_count: int
    front_sign: int = 1

    def image_to_pitch_point(self, image_x: float, image_y: float) -> Point2D | None:
        return _apply_homography(self.image_to_pitch, image_x, image_y)

    def pitch_to_image_point(self, pitch_x: float, pitch_y: float) -> Point2D | None:
        return _apply_homography(self.pitch_to_image, pitch_x, pitch_y)


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _conditioned_denominator(matrix: np.ndarray, x: float, y: float) -> float | None:
    denominator = float(matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2])
    terms = abs(float(matrix[2, 0] * x)) + abs(float(matrix[2, 1] * y)) + abs(float(matrix[2, 2]))
    if (
        not math.isfinite(denominator)
        or not math.isfinite(terms)
        or terms <= 0.0
        or abs(denominator) <= _DENOMINATOR_EPSILON * terms
    ):
        return None
    return denominator


def _apply_homography(matrix: np.ndarray, x: float, y: float) -> Point2D | None:
    x = float(x)
    y = float(y)
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    denominator = _conditioned_denominator(matrix, x, y)
    if denominator is None:
        return None
    projected_x = float(matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / denominator
    projected_y = float(matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / denominator
    if not math.isfinite(projected_x) or not math.isfinite(projected_y):
        return None
    return (projected_x, projected_y)


def _apply_homography_checked(
    matrix: np.ndarray, x: float, y: float, front_sign: int
) -> Point2D | None:
    x = float(x)
    y = float(y)
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    denominator = _conditioned_denominator(matrix, x, y)
    if denominator is None or denominator * front_sign <= 0.0:
        return None
    projected_x = float(matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / denominator
    projected_y = float(matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / denominator
    if not math.isfinite(projected_x) or not math.isfinite(projected_y):
        return None
    return (projected_x, projected_y)


@lru_cache(maxsize=16)
def _circle_points(
    center_x: float, center_y: float, radius: float, samples: int
) -> tuple[Point2D, ...]:
    points: list[Point2D] = []
    for index in range(samples):
        angle = 2.0 * math.pi * index / samples
        points.append((center_x + radius * math.cos(angle), center_y + radius * math.sin(angle)))
    return tuple(points)


def keypoint_image_points(keypoints: Any) -> list[tuple[str, float, float]]:
    if not isinstance(keypoints, Mapping):
        return []
    points: list[tuple[str, float, float]] = []
    for label, value in keypoints.items():
        if not isinstance(label, str):
            continue
        if label not in KEYPOINT_PITCH_POINTS:
            continue
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            continue
        image_x = _finite_number(value[0])
        image_y = _finite_number(value[1])
        if image_x is None or image_y is None:
            continue
        points.append((label, image_x, image_y))
    return points


def _correspondences_from_points(
    points: Sequence[tuple[str, float, float]],
) -> list[tuple[float, float, float, float]]:
    pairs: list[tuple[float, float, float, float]] = []
    for label, image_x, image_y in points:
        pitch_point = KEYPOINT_PITCH_POINTS[label]
        pairs.append((image_x, image_y, pitch_point[0], pitch_point[1]))
    return pairs


def _keypoint_correspondences(keypoints: Any) -> list[tuple[float, float, float, float]]:
    return _correspondences_from_points(keypoint_image_points(keypoints))


def _normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    centroid = points.mean(axis=0)
    centered = points - centroid
    mean_distance = float(np.hypot(centered[:, 0], centered[:, 1]).mean())
    if not math.isfinite(mean_distance) or mean_distance <= 1e-9:
        return None
    scale = math.sqrt(2.0) / mean_distance
    transform = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return centered * scale, transform


def _fit_homography(pairs: Sequence[tuple[float, float, float, float]]) -> np.ndarray | None:
    source = np.asarray([[pair[0], pair[1]] for pair in pairs], dtype=np.float64)
    destination = np.asarray([[pair[2], pair[3]] for pair in pairs], dtype=np.float64)
    normalized_source = _normalize_points(source)
    normalized_destination = _normalize_points(destination)
    if normalized_source is None or normalized_destination is None:
        return None
    source_normalized, source_transform = normalized_source
    destination_normalized, destination_transform = normalized_destination

    count = len(pairs)
    design = np.zeros((2 * count, 9), dtype=np.float64)
    u = source_normalized[:, 0]
    v = source_normalized[:, 1]
    x = destination_normalized[:, 0]
    y = destination_normalized[:, 1]
    design[0::2, 0] = -u
    design[0::2, 1] = -v
    design[0::2, 2] = -1.0
    design[0::2, 6] = x * u
    design[0::2, 7] = x * v
    design[0::2, 8] = x
    design[1::2, 3] = -u
    design[1::2, 4] = -v
    design[1::2, 5] = -1.0
    design[1::2, 6] = y * u
    design[1::2, 7] = y * v
    design[1::2, 8] = y
    try:
        _, singular_values, vt = np.linalg.svd(design, full_matrices=(2 * count < 9))
    except np.linalg.LinAlgError:
        return None
    if len(singular_values) < 2 or singular_values[-2] <= singular_values[0] * 1e-12:
        return None
    normalized_homography = vt[-1].reshape(3, 3)
    try:
        homography = np.linalg.inv(destination_transform) @ normalized_homography @ source_transform
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(homography).all():
        return None
    scale = float(np.max(np.abs(homography)))
    if not math.isfinite(scale) or scale <= 1e-12:
        return None
    return homography / scale


def _front_sign(
    pitch_to_image: np.ndarray,
    pairs: Sequence[tuple[float, float, float, float]],
) -> int | None:
    denominators: list[float] = []
    for _, _, pitch_x, pitch_y in pairs:
        denominator = _conditioned_denominator(pitch_to_image, pitch_x, pitch_y)
        if denominator is None:
            return None
        denominators.append(denominator)
    positive = all(value > 0.0 for value in denominators)
    negative = all(value < 0.0 for value in denominators)
    if not positive and not negative:
        return None
    return 1 if positive else -1


def _pitch_corners_front(
    pitch_to_image: np.ndarray,
    front_sign: int,
    margin_x: float = 0.0,
    margin_y: float = 0.0,
) -> bool:
    if front_sign not in (1, -1):
        return False
    corners = (
        (-margin_x, -margin_y),
        (PITCH_WIDTH_M + margin_x, -margin_y),
        (PITCH_WIDTH_M + margin_x, PITCH_HEIGHT_M + margin_y),
        (-margin_x, PITCH_HEIGHT_M + margin_y),
    )
    for pitch_x, pitch_y in corners:
        projected = _apply_homography_checked(pitch_to_image, pitch_x, pitch_y, front_sign)
        if projected is None:
            return False
        if max(abs(projected[0]), abs(projected[1])) > _MAX_PROJECTED_COORDINATE:
            return False
    return True


def _fit_robust_homography(
    pairs: Sequence[tuple[float, float, float, float]],
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]] | None:
    current = list(pairs)
    homography = _fit_homography(current)
    if homography is None:
        return None
    for _ in range(2):
        residuals: list[float] = []
        for image_x, image_y, pitch_x, pitch_y in current:
            projected = _apply_homography(homography, image_x, image_y)
            if projected is None:
                residuals.append(math.inf)
            else:
                residuals.append(math.hypot(projected[0] - pitch_x, projected[1] - pitch_y))
        inliers = [
            pair
            for pair, residual in zip(current, residuals, strict=True)
            if residual <= _KEYPOINT_INLIER_TOLERANCE_M
        ]
        if len(inliers) < 4:
            return None
        if len(inliers) == len(current):
            return homography, current
        refit = _fit_homography(inliers)
        if refit is None:
            return None
        current = inliers
        homography = refit
    return homography, current


def pitch_homography_from_keypoints(keypoints: Any) -> PitchHomography | None:
    return _pitch_homography_from_pairs(_keypoint_correspondences(keypoints))


def _pitch_homography_from_pairs(
    pairs: Sequence[tuple[float, float, float, float]],
) -> PitchHomography | None:
    if len(pairs) < 4:
        return None
    fitted = _fit_robust_homography(pairs)
    if fitted is None:
        return None
    image_to_pitch, inlier_pairs = fitted
    try:
        pitch_to_image = np.linalg.inv(image_to_pitch)
    except np.linalg.LinAlgError:
        return None
    pitch_to_image = pitch_to_image / max(float(np.max(np.abs(pitch_to_image))), 1e-12)
    if not np.isfinite(pitch_to_image).all():
        return None
    front_sign = _front_sign(pitch_to_image, inlier_pairs)
    if front_sign is None:
        return None
    if not _pitch_corners_front(pitch_to_image, front_sign):
        return None
    for image_x, image_y, pitch_x, pitch_y in inlier_pairs:
        projected_image = _apply_homography(pitch_to_image, pitch_x, pitch_y)
        if projected_image is None:
            return None
        if max(abs(projected_image[0]), abs(projected_image[1])) > _MAX_PROJECTED_COORDINATE:
            return None
        if (
            abs(projected_image[0] - image_x) > _KEYPOINT_IMAGE_TOLERANCE_PX
            or abs(projected_image[1] - image_y) > _KEYPOINT_IMAGE_TOLERANCE_PX
        ):
            return None
    image_to_pitch.setflags(write=False)
    pitch_to_image.setflags(write=False)
    return PitchHomography(
        image_to_pitch=image_to_pitch,
        pitch_to_image=pitch_to_image,
        keypoint_count=len(inlier_pairs),
        front_sign=front_sign,
    )


def _clip_segment(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: float,
    height: float,
) -> tuple[float, float, float, float] | None:
    dx = x2 - x1
    dy = y2 - y1
    t0 = 0.0
    t1 = 1.0
    for p, q in (
        (-dx, x1),
        (dx, width - x1),
        (-dy, y1),
        (dy, height - y1),
    ):
        if abs(p) <= 1e-15:
            if q < 0.0:
                return None
            continue
        ratio = q / p
        if p < 0.0:
            if ratio > t1:
                return None
            if ratio > t0:
                t0 = ratio
        else:
            if ratio < t0:
                return None
            if ratio < t1:
                t1 = ratio
    if t0 > t1:
        return None
    clipped_x1 = x1 + t0 * dx
    clipped_y1 = y1 + t0 * dy
    clipped_x2 = x1 + t1 * dx
    clipped_y2 = y1 + t1 * dy
    return (clipped_x1, clipped_y1, clipped_x2, clipped_y2)


def _project_pitch_segment(
    homography: PitchHomography,
    start: Point2D,
    end: Point2D,
    frame_width: float,
    frame_height: float,
) -> tuple[float, float, float, float] | None:
    matrix = homography.pitch_to_image
    if not np.isfinite(matrix).all():
        return None
    start_x, start_y = start
    end_x, end_y = end
    front_sign = homography.front_sign
    projected_start = _apply_homography_checked(matrix, start_x, start_y, front_sign)
    if projected_start is None:
        return None
    projected_end = _apply_homography_checked(matrix, end_x, end_y, front_sign)
    if projected_end is None:
        return None
    return _clip_segment(
        projected_start[0],
        projected_start[1],
        projected_end[0],
        projected_end[1],
        frame_width,
        frame_height,
    )


def project_pitch_lines(
    homography: PitchHomography,
    frame_width: float,
    frame_height: float,
    segments: Sequence[Segment2D] = PITCH_LINE_SEGMENTS,
) -> tuple[tuple[float, float, float, float], ...]:
    if (
        not math.isfinite(frame_width)
        or not math.isfinite(frame_height)
        or frame_width <= 0.0
        or frame_height <= 0.0
    ):
        return ()
    matrix = homography.pitch_to_image
    if not np.isfinite(matrix).all():
        return ()
    if not _pitch_corners_front(matrix, homography.front_sign):
        return ()
    projected_segments: list[tuple[float, float, float, float]] = []
    for start, end in segments:
        clipped = _project_pitch_segment(homography, start, end, frame_width, frame_height)
        if clipped is None:
            continue
        if abs(clipped[0] - clipped[2]) <= 1e-9 and abs(clipped[1] - clipped[3]) <= 1e-9:
            continue
        projected_segments.append(clipped)
    return tuple(projected_segments)


def project_pitch_circle(
    homography: PitchHomography,
    frame_width: float,
    frame_height: float,
    *,
    center: Point2D = (PITCH_WIDTH_M / 2.0, PITCH_HEIGHT_M / 2.0),
    radius: float = PITCH_CENTER_CIRCLE_RADIUS_M,
    samples: int = PITCH_CENTER_CIRCLE_SAMPLES,
) -> tuple[tuple[float, float, float, float], ...]:
    if (
        not math.isfinite(frame_width)
        or not math.isfinite(frame_height)
        or frame_width <= 0.0
        or frame_height <= 0.0
    ):
        return ()
    matrix = homography.pitch_to_image
    if not np.isfinite(matrix).all():
        return ()
    if not _pitch_corners_front(matrix, homography.front_sign):
        return ()
    center_x, center_y = center
    if (
        not math.isfinite(center_x)
        or not math.isfinite(center_y)
        or not math.isfinite(radius)
        or radius <= 0.0
        or samples < 3
    ):
        return ()
    projected: list[Point2D] = []
    front_sign = homography.front_sign
    for pitch_x, pitch_y in _circle_points(center_x, center_y, radius, samples):
        point = _apply_homography_checked(matrix, pitch_x, pitch_y, front_sign)
        if point is None:
            return ()
        projected.append(point)
    segments: list[tuple[float, float, float, float]] = []
    for index in range(samples):
        start_x, start_y = projected[index]
        end_x, end_y = projected[(index + 1) % samples]
        clipped = _clip_segment(
            start_x,
            start_y,
            end_x,
            end_y,
            frame_width,
            frame_height,
        )
        if clipped is None:
            continue
        if abs(clipped[0] - clipped[2]) <= 1e-9 and abs(clipped[1] - clipped[3]) <= 1e-9:
            continue
        segments.append(clipped)
    return tuple(segments)
