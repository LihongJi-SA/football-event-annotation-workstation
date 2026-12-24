import cv2
import numpy as np

from .pitch_layout import PITCH_HEIGHT, PITCH_WIDTH

MAX_HOMOGRAPHY_DRIFT = 5.0
MAX_HOMOGRAPHY_DRIFT_P90 = 10.0

PITCH_CORNERS = np.array(
    [[[0.0, 0.0]], [[PITCH_WIDTH, 0.0]], [[PITCH_WIDTH, PITCH_HEIGHT]], [[0.0, PITCH_HEIGHT]]],
    dtype=np.float64,
)
MIN_PITCH_IMAGE_SPAN = 2000.0
MAX_PITCH_IMAGE_SPAN = 60000.0
MIN_HOMOGRAPHY_DENOMINATOR_RATIO = 0.05

MIN_FRESH_CONTAINMENT = 0.9
MIN_CARRIED_CONTAINMENT = 0.9
MIN_USABLE_CONTAINMENT = 0.5
MIN_CONTAINMENT_PROBES = 4


def find_x_at_y(pt1, pt2, y_target):
    x1, y1 = pt1
    x2, y2 = pt2
    dy = y2 - y1
    if abs(dy) < 1e-6:
        return x1
    return x1 + (x2 - x1) * (y_target - y1) / dy


def homography_is_plausible(homography, image_points, probe_points):
    if homography is None:
        return False
    try:
        inverse = np.linalg.inv(homography)
    except np.linalg.LinAlgError:
        return False
    corners = cv2.perspectiveTransform(PITCH_CORNERS, inverse).reshape(-1, 2)
    if not np.isfinite(corners).all() or np.abs(corners).max() > 1e6:
        return False
    span = max(np.linalg.norm(corners[a] - corners[b]) for a in range(4) for b in range(4))
    if not (MIN_PITCH_IMAGE_SPAN < span < MAX_PITCH_IMAGE_SPAN):
        return False
    probes = np.asarray(list(image_points) + list(probe_points), dtype=np.float64).reshape(-1, 2)
    if len(probes) == 0:
        return True
    denominator = homography[2, 0] * probes[:, 0] + homography[2, 1] * probes[:, 1] + homography[2, 2]
    if not (np.all(denominator > 0) or np.all(denominator < 0)):
        return False
    median = np.median(np.abs(denominator))
    return median > 0 and np.min(np.abs(denominator)) / median >= MIN_HOMOGRAPHY_DENOMINATOR_RATIO


def homography_is_unmirrored(homography, image_points):
    if homography is None:
        return False
    points = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    if len(points) < 3:
        return False
    centre = points.mean(axis=0)
    diagonal = np.linalg.norm(points.max(axis=0) - points.min(axis=0))
    step = max(4.0, 0.02 * float(diagonal))
    probes = np.array(
        [centre, centre + [step, 0.0], centre + [0.0, step]], dtype=np.float64
    ).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(probes, homography).reshape(-1, 2)
    if not np.isfinite(projected).all():
        return False
    p0, p1, p2 = projected
    cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
    return bool(cross < 0)


def pitch_containment(homography, points, margin=3.0):
    if homography is None:
        return None
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return None
    projected = cv2.perspectiveTransform(points.reshape(-1, 1, 2), homography).reshape(-1, 2)
    finite = np.isfinite(projected).all(axis=1)
    if not finite.any():
        return 0.0
    x, y = projected[finite, 0], projected[finite, 1]
    inside = (x > -margin) & (x < PITCH_WIDTH + margin) & (y > -margin) & (y < PITCH_HEIGHT + margin)
    return float(inside.mean())


def pitch_boundaries(homography, width, height):
    boundaries = [None, None, None, None]
    if homography is None:
        return boundaries
    try:
        top_left = cv2.perspectiveTransform(np.array([[[0, 0]]], dtype=np.float32), homography)[0][0].tolist()
        top_right = cv2.perspectiveTransform(np.array([[[width, 0]]], dtype=np.float32), homography)[0][0].tolist()
        bottom_left = cv2.perspectiveTransform(np.array([[[0, height]]], dtype=np.float32), homography)[0][0].tolist()
        bottom_right = cv2.perspectiveTransform(np.array([[[width, height]]], dtype=np.float32), homography)[0][0].tolist()
        top_left = (find_x_at_y(top_left, bottom_left, PITCH_HEIGHT), PITCH_HEIGHT)
        top_right = (find_x_at_y(top_right, bottom_right, PITCH_HEIGHT), PITCH_HEIGHT)
        bottom_left = (find_x_at_y(bottom_left, top_left, 0), 0)
        bottom_right = (find_x_at_y(bottom_right, top_right, 0), 0)
        boundaries = [bottom_left, top_left, top_right, bottom_right]
        boundaries = [
            [float(np.clip(x, -PITCH_WIDTH, 2 * PITCH_WIDTH)),
             float(np.clip(PITCH_HEIGHT - y, -PITCH_HEIGHT, 2 * PITCH_HEIGHT))]
            for x, y in boundaries
        ]
        if not all(np.isfinite(value) for point in boundaries for value in point):
            boundaries = [None, None, None, None]
    except Exception:
        boundaries = [None, None, None, None]
    return boundaries


def world_drift(homography_a, homography_b, image_points):
    if homography_a is None or homography_b is None or len(image_points) == 0:
        return float("inf"), float("inf")
    points = np.asarray(image_points, dtype=np.float32).reshape(-1, 1, 2)
    a = cv2.perspectiveTransform(points, homography_a).reshape(-1, 2)
    b = cv2.perspectiveTransform(points, homography_b).reshape(-1, 2)
    margin_x, margin_y = PITCH_WIDTH * 0.2, PITCH_HEIGHT * 0.2
    inside = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    inside &= (a[:, 0] > -margin_x) & (a[:, 0] < PITCH_WIDTH + margin_x)
    inside &= (a[:, 1] > -margin_y) & (a[:, 1] < PITCH_HEIGHT + margin_y)
    inside &= (b[:, 0] > -margin_x) & (b[:, 0] < PITCH_WIDTH + margin_x)
    inside &= (b[:, 1] > -margin_y) & (b[:, 1] < PITCH_HEIGHT + margin_y)
    drift = np.linalg.norm(a[inside] - b[inside], axis=1)
    if drift.size == 0:
        return float("inf"), float("inf")
    return float(np.median(drift)), float(np.percentile(drift, 90))
