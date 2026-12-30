import math

import cv2
import numpy as np

from .homography import homography_is_plausible, homography_is_unmirrored, pitch_containment
from .pitch_layout import (
    GROUND_TRUTH_POINTS,
    LR_SIDES_MAPPING,
    NOT_ON_PLANE,
    PITCH_HEIGHT,
    PITCH_POINTS_TO_INTERSECTION,
    PITCH_WIDTH,
)

MIN_MAIN_PROBES = 3
MIN_MOTION_POINTS = 12
MIN_MOTION_INLIERS = 10
MIN_MOTION_INLIER_RATIO = 0.35
LK_FORWARD_BACKWARD_PX = 0.8
LK_RANSAC_PX = 1.2
MOTION_SCALE_MIN = 0.86
MOTION_SCALE_MAX = 1.17
MOTION_ROTATION_MAX = 0.16
MOTION_TRANSLATION_MAX_RATIO = 0.22
CUT_MEAN_DIFF = 45.0
MOTION_FEATURES = 1200
MOTION_FEATURE_QUALITY = 0.003
MOTION_FEATURE_MIN_DISTANCE = 5
REDUNDANT_SAMPLE_MARGIN = 4.0
MIN_LINE_SAMPLES = 30
LINE_SEARCH_PX = 8.0
LINE_PROMINENCE_SIDE_PX = 4.0

ANCHOR_MIN_PIXEL_RMS = 3.5
ANCHOR_MAX_PIXEL_RMS = 8.0
ANCHOR_MIN_INLIERS = 4
SEED_MIN_INLIERS = 5
SEED_MAX_PIXEL_RMS = 3.5
SEED_MAX_UNCERTAINTY_MED = 2.5
SEED_MAX_UNCERTAINTY_P90 = 10.0
MODERATE_LINE_MEAN = 0.042
MODERATE_LINE_FRACTION = 0.42
STRONG_LINE_MEAN = 0.052
STRONG_LINE_FRACTION = 0.45
STRONG_MIN_INLIERS = 6
STRONG_MAX_PIXEL_RMS = 3.5
STRONG_MAX_UNCERTAINTY_MED = 6.0
STRONG_MAX_UNCERTAINTY_P90 = 15.0
DRIFT_MEDIAN_MAX_M = 4.0
DRIFT_P90_MAX_M = 12.0
UPDATE_MAX_UNCERTAINTY_MED = 4.0
UPDATE_MAX_UNCERTAINTY_P90 = 12.0
UPDATE_MAX_PIXEL_RMS = 3.5
UPDATE_LINE_MARGIN = 0.008
REANCHOR_MEDIAN_MAX_M = 25.0
REANCHOR_P90_MAX_M = 60.0
REANCHOR_LINE_MEAN = 0.042
REANCHOR_LINE_FRACTION = 0.42
REANCHOR_MIN_INLIERS = 8
REANCHOR_MAX_PIXEL_RMS = 3.2
REANCHOR_MAX_UNCERTAINTY_MED = 5.0
REANCHOR_MAX_UNCERTAINTY_P90 = 12.0
MAX_BACKFILL_SECONDS = 30.0
POOL_MAX_AGE_SECONDS = 2.5
POOL_MIN_SCORE = 0.05

_APP_FLIP = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, PITCH_HEIGHT], [0.0, 0.0, 1.0]], dtype=np.float64)

_LINE_SEGMENTS = (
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


def _build_line_samples(step=0.8):
    points = []
    tangents = []
    for start, end in _LINE_SEGMENTS:
        a = np.array(start, dtype=np.float64)
        b = np.array(end, dtype=np.float64)
        length = float(np.linalg.norm(b - a))
        count = max(2, int(length / step))
        direction = (b - a) / length
        for index in range(count + 1):
            points.append(a + (b - a) * index / count)
            tangents.append(direction)
    for index in range(96):
        angle = 2.0 * math.pi * index / 96
        points.append(np.array([52.5 + 9.15 * math.cos(angle), 34.0 + 9.15 * math.sin(angle)]))
        tangents.append(np.array([-math.sin(angle), math.cos(angle)]))
    for center_x, side in ((11.0, 1.0), (94.0, -1.0)):
        for index in range(48):
            angle = 2.0 * math.pi * index / 48
            point = np.array(
                [center_x + 9.15 * math.cos(angle), 34.0 + 9.15 * math.sin(angle)]
            )
            if side > 0 and point[0] <= 16.5:
                continue
            if side < 0 and point[0] >= 88.5:
                continue
            points.append(point)
            tangents.append(np.array([-math.sin(angle), math.cos(angle)]))
    return np.asarray(points, dtype=np.float64), np.asarray(tangents, dtype=np.float64)


LINE_SAMPLES, LINE_TANGENTS = _build_line_samples()


def _norm_h(H):
    if H is None or not np.isfinite(H).all():
        return None
    scale = float(np.max(np.abs(H)))
    if scale <= 1e-12:
        return None
    return np.asarray(H, dtype=np.float64) / scale


def _project(matrix, points):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64)
    q = pts @ matrix[:, :2].T + matrix[:, 2]
    den = q[:, 2]
    out = np.full((len(pts), 2), np.nan, dtype=np.float64)
    valid = np.abs(den) > 1e-12
    out[valid] = q[valid, :2] / den[valid, None]
    return out, den


def keypoint_world(label):
    point = GROUND_TRUTH_POINTS.get(label)
    if point is None:
        return None
    index = PITCH_POINTS_TO_INTERSECTION.get(label, -1)
    if index in NOT_ON_PLANE:
        return None
    if point[2] != 0.0:
        return None
    return float(point[0]), float(point[1])


def _prepare_pairs(points, mirror=False):
    items = []
    if isinstance(points, dict):
        iterable = points.items()
        for label, value in iterable:
            if not isinstance(value, (list, tuple)) or len(value) < 2:
                continue
            score = float(value[2]) if len(value) >= 3 else 1.0
            items.append((label, float(value[0]), float(value[1]), score))
    else:
        for item in points:
            if len(item) >= 4:
                items.append((item[0], float(item[1]), float(item[2]), float(item[3])))
            elif len(item) == 3:
                items.append((item[0], float(item[1]), float(item[2]), 1.0))
    world = []
    image = []
    labels = []
    scores = []
    for label, u, v, score in items:
        mapped = LR_SIDES_MAPPING.get(label, label) if mirror else label
        point = keypoint_world(mapped)
        if point is None:
            continue
        if not (math.isfinite(u) and math.isfinite(v) and math.isfinite(score)):
            continue
        if score < POOL_MIN_SCORE:
            continue
        world.append(point)
        image.append((u, v))
        labels.append(mapped)
        scores.append(min(1.0, max(0.05, score)))
    return (
        np.asarray(world, dtype=np.float64).reshape(-1, 2),
        np.asarray(image, dtype=np.float64).reshape(-1, 2),
        labels,
        np.asarray(scores, dtype=np.float64),
    )


def _refine_pitch_to_image(P, world, image, weights, iterations=12):
    P = np.asarray(P, dtype=np.float64)
    P = P / float(np.max(np.abs(P)))
    n = len(world)
    if n < 4:
        return P
    sqrt_base = np.sqrt(np.clip(weights, 0.05, 1.0))
    delta = np.zeros(8, dtype=np.float64)
    for _ in range(iterations):
        q, den = _project(P, world)
        if not np.isfinite(q).all() or np.any(np.abs(den) < 1e-9):
            break
        residual = image - q
        r_norm = np.hypot(residual[:, 0], residual[:, 1])
        huber = np.where(r_norm <= 3.0, 1.0, 3.0 / np.maximum(r_norm, 1e-9))
        w = sqrt_base * np.sqrt(huber)
        x = q[:, 0]
        y = q[:, 1]
        J = np.zeros((2 * n, 8), dtype=np.float64)
        J[0::2, 0] = x
        J[0::2, 1] = y
        J[0::2, 2] = 1.0
        J[0::2, 6] = -x * x
        J[0::2, 7] = -x * y
        J[1::2, 3] = x
        J[1::2, 4] = y
        J[1::2, 5] = 1.0
        J[1::2, 6] = -x * y
        J[1::2, 7] = -y * y
        Jw = J * np.repeat(w, 2)[:, None]
        rw = residual.reshape(-1) * np.repeat(w, 2)
        try:
            delta = np.linalg.solve(Jw.T @ Jw + 1e-6 * np.eye(8), Jw.T @ rw)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(delta).all():
            break
        max_delta = float(np.max(np.abs(delta)))
        if max_delta > 0.3:
            delta *= 0.3 / max_delta
        G = np.array(
            [
                [1.0 + delta[0], delta[1], delta[2]],
                [delta[3], 1.0 + delta[4], delta[5]],
                [delta[6], delta[7], 1.0],
            ],
            dtype=np.float64,
        )
        P_new = G @ P
        P_new = _norm_h(P_new)
        if P_new is None:
            break
        P = P_new
        if max_delta < 1e-6:
            break
    return P


def _fit_candidate(world, image, scores, image_shape, probes, threshold_px, mirrored):
    if len(world) < 4:
        return None
    try:
        P, mask = cv2.findHomography(
            world, image, cv2.RANSAC, float(threshold_px), maxIters=4000, confidence=0.999
        )
    except cv2.error:
        return None
    if P is None or mask is None:
        return None
    inlier_mask = mask.flatten().astype(bool)
    if int(inlier_mask.sum()) < ANCHOR_MIN_INLIERS:
        return None
    P = _norm_h(P)
    if P is None:
        return None
    for _ in range(2):
        idx = np.flatnonzero(inlier_mask)
        if len(idx) < 4:
            return None
        P = _refine_pitch_to_image(P, world[idx], image[idx], scores[idx])
        projected, den = _project(P, world)
        if not np.isfinite(projected).all():
            return None
        residual = np.hypot(projected[:, 0] - image[:, 0], projected[:, 1] - image[:, 1])
        new_mask = residual <= float(threshold_px)
        if int(new_mask.sum()) < ANCHOR_MIN_INLIERS:
            return None
        if np.array_equal(new_mask, inlier_mask):
            break
        inlier_mask = new_mask
    idx = np.flatnonzero(inlier_mask)
    projected, _ = _project(P, world[idx])
    residual = np.hypot(projected[:, 0] - image[idx, 0], projected[:, 1] - image[idx, 1])
    rms = float(np.sqrt(np.mean(residual * residual)))
    if not math.isfinite(rms) or rms > ANCHOR_MAX_PIXEL_RMS:
        return None
    try:
        P, _ = cv2.findHomography(
            world[idx], image[idx], cv2.RANSAC, float(threshold_px), maxIters=2000, confidence=0.999
        )
        if P is None:
            return None
        P = _norm_h(P)
        if P is None:
            return None
        P = _refine_pitch_to_image(P, world[idx], image[idx], scores[idx])
    except cv2.error:
        pass
    try:
        H = _norm_h(np.linalg.inv(P))
    except np.linalg.LinAlgError:
        return None
    if H is None:
        return None
    try:
        P_norm = _norm_h(np.linalg.inv(H))
    except np.linalg.LinAlgError:
        return None
    if P_norm is None:
        return None
    projected, _ = _project(P_norm, world[idx])
    residual = np.hypot(projected[:, 0] - image[idx, 0], projected[:, 1] - image[idx, 1])
    rms = float(np.sqrt(np.mean(residual * residual))) if len(residual) else float("inf")
    if not math.isfinite(rms) or rms > ANCHOR_MAX_PIXEL_RMS:
        return None
    pairs = [
        (float(image[i, 0]), float(image[i, 1]), float(world[i, 0]), float(world[i, 1]))
        for i in idx
    ]
    return {
        "H": H,
        "P": P_norm,
        "inlier_indices": idx,
        "inlier_count": len(idx),
        "pixel_rms": rms,
        "mirrored": bool(mirrored),
        "pairs": pairs,
        "labels": None,
    }


def _obs_covariance(H, pairs):
    if H is None or len(pairs) < 4:
        return None
    uv = np.array([[p[0], p[1]] for p in pairs], dtype=np.float64)
    z, _den = _project(H, uv)
    if not np.isfinite(z).all():
        return None
    n = len(z)
    x = z[:, 0]
    y = z[:, 1]
    J = np.zeros((2 * n, 8), dtype=np.float64)
    J[0::2, 0] = x
    J[0::2, 1] = y
    J[0::2, 2] = 1.0
    J[0::2, 6] = -x * x
    J[0::2, 7] = -x * y
    J[1::2, 3] = x
    J[1::2, 4] = y
    J[1::2, 5] = 1.0
    J[1::2, 6] = -x * y
    J[1::2, 7] = -y * y
    try:
        return np.linalg.inv(J.T @ J + 1e-6 * np.eye(8))
    except np.linalg.LinAlgError:
        return None


def _obs_uncertainty(H, covariance, eval_points, sigma=1.0):
    if covariance is None or eval_points is None:
        return None
    E = np.asarray(eval_points, dtype=np.float64).reshape(-1, 2)
    if len(E) == 0:
        return None
    zz, _den = _project(H, E)
    valid = np.isfinite(zz).all(axis=1)
    if not valid.any():
        return None
    qx = zz[valid, 0]
    qy = zz[valid, 1]
    count = len(qx)
    A0 = np.zeros((count, 8), dtype=np.float64)
    A0[:, 0] = qx
    A0[:, 1] = qy
    A0[:, 2] = 1.0
    A0[:, 6] = -qx * qx
    A0[:, 7] = -qx * qy
    A1 = np.zeros((count, 8), dtype=np.float64)
    A1[:, 3] = qx
    A1[:, 4] = qy
    A1[:, 5] = 1.0
    A1[:, 6] = -qx * qy
    A1[:, 7] = -qy * qy
    left0 = A0 @ covariance
    left1 = A1 @ covariance
    diagonal = (sigma * sigma) * (
        np.sum(left0 * A0, axis=1) + np.sum(left1 * A1, axis=1)
    )
    values = np.sqrt(np.maximum(diagonal, 0.0))
    return float(np.median(values)), float(np.percentile(values, 90))


def observation_uncertainty(H, pairs, probes, sigma=1.0):
    covariance = _obs_covariance(H, pairs)
    if covariance is None:
        return None
    eval_points = list(probes or [])
    if not eval_points:
        eval_points = [(p[0], p[1]) for p in pairs]
    return _obs_uncertainty(H, covariance, eval_points, sigma)


def _geometry_ok(H, probes, keypoint_uv):
    if H is None or not np.isfinite(H).all():
        return False
    if not homography_is_plausible(H, keypoint_uv, probes):
        return False
    if len(keypoint_uv) >= 3 and not homography_is_unmirrored(H, keypoint_uv):
        return False
    if probes and len(probes) >= 4:
        containment = pitch_containment(H, probes)
        if containment is not None and containment < 0.5:
            return False
    return True


def fit_homography_observation(points, image_shape, probes, threshold_px=5.0):
    if not points:
        return None
    candidates = []
    for mirror in (False, True):
        world, image, labels, scores = _prepare_pairs(points, mirror=mirror)
        if len(world) < 4:
            continue
        candidate = _fit_candidate(world, image, scores, image_shape, probes, threshold_px, mirror)
        if candidate is None:
            continue
        H = candidate["H"]
        idx = candidate["inlier_indices"]
        keypoint_uv = image[idx]
        if not _geometry_ok(H, probes, keypoint_uv):
            continue
        unc = observation_uncertainty(H, candidate["pairs"], probes, sigma=1.0)
        if unc is None:
            continue
        candidate["uncertainty"] = unc
        candidate["labels"] = [labels[i] for i in idx]
        candidates.append(candidate)
        if not mirror:
            pass
    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (
            item["mirrored"],
            -(item["inlier_count"]),
            item["pixel_rms"],
        )
    )
    return candidates[0]


def line_response(image, sigma_small=1.0, sigma_large=7.0):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    saturation = hsv[:, :, 1] / 255.0
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[:, :, 0]
    white = lightness * (1.0 - 0.85 * saturation)
    white = white / max(1.0, float(np.percentile(white, 95)))
    small = cv2.GaussianBlur(white, (0, 0), sigma_small)
    large = cv2.GaussianBlur(white, (0, 0), sigma_large)
    ridge = small - large
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    tophat = cv2.morphologyEx(
        (white * 255.0).clip(0, 255).astype(np.uint8), cv2.MORPH_TOPHAT, kernel
    ).astype(np.float32) / 255.0
    result = 0.75 * ridge + 0.45 * tophat
    return cv2.GaussianBlur(result, (0, 0), 0.6)


def _bilinear(response, x, y):
    height, width = response.shape
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    valid = (x0 >= 0) & (x0 < width - 1) & (y0 >= 0) & (y0 < height - 1)
    x0 = np.clip(x0, 0, width - 2)
    y0 = np.clip(y0, 0, height - 2)
    v00 = response[y0, x0]
    v10 = response[y0, x0 + 1]
    v01 = response[y0 + 1, x0]
    v11 = response[y0 + 1, x0 + 1]
    value = v00 * (1.0 - fx) * (1.0 - fy) + v10 * fx * (1.0 - fy)
    value += v01 * (1.0 - fx) * fy + v11 * fx * fy
    return np.where(valid, value, -1.0)


def _point_in_boxes(points, boxes):
    mask = np.ones(len(points), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        mask &= ~(
            (points[:, 0] >= x1)
            & (points[:, 0] <= x2)
            & (points[:, 1] >= y1)
            & (points[:, 1] <= y2)
        )
    return mask


def field_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    mask = (
        (hue >= 4)
        & (hue <= 45)
        & (saturation <= 135)
        & (value >= 30)
    ).astype(np.uint8) * 255
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    return cv2.dilate(mask, dilate_kernel)


def _mask_at(mask, points):
    height, width = mask.shape
    xi = np.clip(np.round(points[:, 0]).astype(np.int32), 0, width - 1)
    yi = np.clip(np.round(points[:, 1]).astype(np.int32), 0, height - 1)
    return mask[yi, xi] > 0


def line_support_score(P, image_shape, response, boxes=(), grass_mask=None):
    height, width = image_shape[:2]
    q, _den = _project(P, LINE_SAMPLES)
    qt, _den2 = _project(P, LINE_SAMPLES + LINE_TANGENTS * 0.05)
    tangent = qt - q
    length = np.hypot(tangent[:, 0], tangent[:, 1])
    valid = np.isfinite(q).all(axis=1) & np.isfinite(qt).all(axis=1) & (length > 1e-3)
    valid &= (
        (q[:, 0] > REDUNDANT_SAMPLE_MARGIN)
        & (q[:, 0] < width - REDUNDANT_SAMPLE_MARGIN)
        & (q[:, 1] > REDUNDANT_SAMPLE_MARGIN)
        & (q[:, 1] < height - REDUNDANT_SAMPLE_MARGIN)
    )
    if grass_mask is not None:
        valid &= _mask_at(grass_mask, q)
    if boxes:
        valid &= _point_in_boxes(q, boxes)
    if int(valid.sum()) < MIN_LINE_SAMPLES:
        return None
    qv = q[valid]
    tangent = tangent[valid] / length[valid, None]
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    offsets = np.arange(-LINE_SEARCH_PX, LINE_SEARCH_PX + 0.01, 0.5)
    xs = qv[:, 0:1] + normal[:, 0:1] * offsets[None, :]
    ys = qv[:, 1:2] + normal[:, 1:2] * offsets[None, :]
    values = _bilinear(response, xs, ys)
    values = np.where(values < -0.5, -0.5, values)
    kernel = np.ones(5, dtype=np.float32) / 5.0
    smoothed = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, values)
    center = int(np.argmin(np.abs(offsets)))
    left = max(0, center - 4)
    right = min(values.shape[1], center + 5)
    peak_idx = np.argmax(smoothed[:, left:right], axis=1) + left
    peak = values[np.arange(len(qv)), peak_idx]
    step = offsets[1] - offsets[0]
    side = int(round(LINE_PROMINENCE_SIDE_PX / step))
    left_idx = np.clip(peak_idx - side, 0, values.shape[1] - 1)
    right_idx = np.clip(peak_idx + side, 0, values.shape[1] - 1)
    sides = 0.5 * (values[np.arange(len(qv)), left_idx] + values[np.arange(len(qv)), right_idx])
    prominence = np.clip(peak - sides, 0.0, None)
    return {
        "mean": float(np.mean(prominence)),
        "fraction": float(np.mean(prominence > 0.03)),
        "p75": float(np.percentile(prominence, 75)),
        "visible": int(len(qv)),
    }


def drift_between(Ha, Hb, image_points):
    if Ha is None or Hb is None or image_points is None or len(image_points) == 0:
        return float("inf"), float("inf")
    pts = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    qa, _ = _project(Ha, pts)
    qb, _ = _project(Hb, pts)
    valid = np.isfinite(qa).all(axis=1) & np.isfinite(qb).all(axis=1)
    if not valid.any():
        return float("inf"), float("inf")
    d = np.hypot(qa[valid, 0] - qb[valid, 0], qa[valid, 1] - qb[valid, 1])
    return float(np.median(d)), float(np.percentile(d, 90))


def frame_mean_diff(prev_gray, cur_gray):
    if prev_gray is None or cur_gray is None:
        return 0.0
    if prev_gray.shape != cur_gray.shape:
        return 255.0
    diff = prev_gray.astype(np.float32) - cur_gray.astype(np.float32)
    return float(np.mean(np.abs(diff)))


def prepare_gray_half(frame, scale=0.5):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)


def build_ground_mask(gray_shape, person_boxes, scale=0.5, expand=1.25):
    height, width = gray_shape
    centers = []
    boxes = []
    for x1, y1, x2, y2 in person_boxes or ():
        centers.append(((float(x1) + float(x2)) / 2.0, float(y2)))
        boxes.append((float(x1), float(y1), float(x2), float(y2)))
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(centers) >= 3:
        hull = cv2.convexHull(np.asarray(centers, dtype=np.float32).reshape(-1, 1, 2))
        hull = hull.reshape(-1, 2)
        center = hull.mean(axis=0)
        hull = (hull - center) * expand + center
        cv2.fillPoly(mask, [(hull * scale).astype(np.int32)], 255)
    else:
        mask[int(0.55 * height) : int(0.92 * height), :] = 255
    for x1, y1, x2, y2 in boxes:
        pad = 4.0
        cv2.rectangle(
            mask,
            (int((x1 - pad) * scale), int((y1 - pad) * scale)),
            (int((x2 + pad) * scale), int((y2 + pad) * scale)),
            0,
            -1,
        )
    mask[:2, :] = 0
    mask[-2:, :] = 0
    mask[:, :2] = 0
    mask[:, -2:] = 0
    return mask


def motion_is_plausible(S):
    if S is None or not np.isfinite(S).all():
        return False
    try:
        inv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return False
    if not np.isfinite(inv).all():
        return False
    sample = np.array([[960.0, 540.0], [1260.0, 540.0], [960.0, 740.0]], dtype=np.float64)
    pts, _den = _project(S, sample)
    if not np.isfinite(pts).all():
        return False
    a = pts[1] - pts[0]
    b = pts[2] - pts[0]
    scale_x = math.hypot(a[0], a[1]) / 300.0
    scale_y = math.hypot(b[0], b[1]) / 200.0
    if not (MOTION_SCALE_MIN <= scale_x <= MOTION_SCALE_MAX):
        return False
    if not (MOTION_SCALE_MIN <= scale_y <= MOTION_SCALE_MAX):
        return False
    angle = math.atan2(a[1], a[0])
    if abs(angle) > MOTION_ROTATION_MAX:
        return False
    trans = float(np.hypot(pts[0, 0] - sample[0, 0], pts[0, 1] - sample[0, 1]))
    if trans > MOTION_TRANSLATION_MAX_RATIO * 1920.0:
        return False
    return True


def estimate_pitch_motion(prev_gray, cur_gray, mask, scale=0.5, max_corners=MOTION_FEATURES):
    if prev_gray is None or cur_gray is None or mask is None:
        return None, {"reason": "no_input"}
    pts = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=int(max_corners),
        qualityLevel=MOTION_FEATURE_QUALITY,
        minDistance=MOTION_FEATURE_MIN_DISTANCE,
        blockSize=7,
        mask=mask,
    )
    if pts is None or len(pts) < MIN_MOTION_POINTS:
        return None, {"reason": "few_features", "features": 0 if pts is None else len(pts)}
    lk_params = dict(
        winSize=(21, 21),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01),
    )
    nxt, status, _err = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts, None, **lk_params)
    if nxt is None or status is None:
        return None, {"reason": "lk_failed", "features": len(pts)}
    status = status.flatten().astype(bool)
    p0 = pts[status].reshape(-1, 2)
    p1 = nxt[status].reshape(-1, 2)
    if len(p0) < MIN_MOTION_POINTS:
        return None, {"reason": "few_tracks", "features": len(pts), "tracked": len(p0)}
    back, _status2, _err2 = cv2.calcOpticalFlowPyrLK(
        cur_gray, prev_gray, nxt[status].reshape(-1, 1, 2), None, **lk_params
    )
    if back is None:
        return None, {"reason": "back_failed", "features": len(pts), "tracked": len(p0)}
    fb = np.linalg.norm(back.reshape(-1, 2) - p0, axis=1)
    keep = fb < LK_FORWARD_BACKWARD_PX
    p0 = p0[keep]
    p1 = p1[keep]
    if len(p0) < MIN_MOTION_INLIERS:
        return None, {"reason": "few_consistent", "features": len(pts), "tracked": len(p0)}
    try:
        Hm, inlier_mask = cv2.findHomography(
            p0.reshape(-1, 1, 2),
            p1.reshape(-1, 1, 2),
            cv2.RANSAC,
            LK_RANSAC_PX,
            maxIters=3000,
            confidence=0.999,
        )
    except cv2.error:
        return None, {"reason": "ransac_error", "features": len(pts), "tracked": len(p0)}
    if Hm is None or inlier_mask is None:
        return None, {"reason": "ransac_failed", "features": len(pts), "tracked": len(p0)}
    inliers = int(inlier_mask.sum())
    if inliers < MIN_MOTION_INLIERS or inliers / max(len(p0), 1) < MIN_MOTION_INLIER_RATIO:
        return None, {
            "reason": "weak_inliers",
            "features": len(pts),
            "tracked": len(p0),
            "inliers": inliers,
        }
    scale_matrix = np.diag([scale, scale, 1.0])
    inv_scale = np.diag([1.0 / scale, 1.0 / scale, 1.0])
    S_full = inv_scale @ Hm @ scale_matrix
    S_full = _norm_h(S_full)
    if S_full is None or not motion_is_plausible(S_full):
        return None, {
            "reason": "implausible",
            "features": len(pts),
            "tracked": len(p0),
            "inliers": inliers,
        }
    return S_full, {
        "features": len(pts),
        "tracked": len(p0),
        "inliers": inliers,
    }


def apply_pixel_homography(S, points):
    if points is None or len(points) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    q, _den = _project(S, pts)
    return q


def make_app_homography(H_yup):
    if H_yup is None:
        return None
    H = _APP_FLIP @ H_yup
    return _norm_h(H)
