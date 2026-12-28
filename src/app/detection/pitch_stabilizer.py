from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.detection import pitch_homography as ph

MAX_HOLD_SECONDS = 0.27
MAX_TRUSTED_AGE_SECONDS = 0.80
MAX_BACKFILL_SECONDS = 0.45
DEFAULT_FPS = 30.0

MAX_UNANCHORED_STEPS = 3
MIN_MAIN_PROBES = 6
MIN_SEED_PAIRS = 6
MIN_SEED_KEYPOINTS = 7

OBS_MED_MAX_M = 2.5
OBS_P90_MAX_M = 10.0
MIN_OBS_PAIRS = 6
MIN_OBS_SUPPORT_RATIO = 0.5
MIN_SEED_SUPPORT_RATIO = 0.55
MAX_TRUSTED_GRID_P90_M = 200.0
MAX_SEED_GRID_P90_M = 120.0
MIN_KEYPOINT_COV_RATIO = 0.05
PAIR_TRIM_M = 2.0
MAX_PAIR_RES_M = 2.5
CANON_IMG_TOL = 12.0
CANON_PITCH_TOL = 3.0
CARRY_TOL_PX = 9.0
PRIOR_MARGIN_X_M = 10.5
PRIOR_MARGIN_Y_M = 6.8

MOTION_SCALE_RATE = 0.02
MOTION_ANGLE_RATE = 0.02
MOTION_TRANSLATION_BASE = 80.0
MOTION_TRANSLATION_RATE = 30.0
MOTION_TRANSLATION_MAX = 220.0
MOTION_RMS_MAX_PX = 4.5
MOTION_MAX_CANDIDATE_DISPLACEMENT = 160.0

PLAYER_MIN_INLIERS = 6
PLAYER_MAX_RES_M = 2.5
PLAYER_MIN_SPREAD_M = 18.0
PLAYER_MIN_IMAGE_SPREAD = 60.0
PLAYER_DRIFT_MED_MAX = 0.5
PLAYER_DRIFT_P90_MAX = 1.5

PRIOR_GRID = np.array(
    [(x, y) for x in np.linspace(-10.5, 115.5, 7) for y in np.linspace(-6.8, 74.8, 5)],
    dtype=np.float64,
)
_CORNER_PITCH = ((0.0, 0.0), (105.0, 0.0), (105.0, 68.0), (0.0, 68.0))
_CANON_PITCH = np.array(list(ph.KEYPOINT_PITCH_POINTS.values()), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class _Observation:
    H: np.ndarray
    pairs: list[tuple[float, float, float, float]]
    med: float
    p90: float
    containment: float | None
    total_pairs: int = 0
    support_ratio: float = 1.0
    grid_med: float = 0.0
    grid_p90: float = 0.0


def _norm_h(H: np.ndarray | None) -> np.ndarray | None:
    if H is None or not np.isfinite(H).all():
        return None
    scale = float(np.max(np.abs(H)))
    if scale <= 1e-12:
        return None
    return np.array(H, dtype=np.float64) / scale


def _inv_normalized(M: np.ndarray) -> np.ndarray | None:
    try:
        inv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(inv).all():
        return None
    scale = float(np.max(np.abs(inv)))
    if scale <= 1e-12:
        return None
    return inv / scale


def _pitch_plane_consistent(P: np.ndarray) -> bool:
    return ph._pitch_corners_front(
        P, 1, margin_x=PRIOR_MARGIN_X_M, margin_y=PRIOR_MARGIN_Y_M
    ) or ph._pitch_corners_front(P, -1, margin_x=PRIOR_MARGIN_X_M, margin_y=PRIOR_MARGIN_Y_M)


def _project_points(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    q = pts @ H[:, :2].T + H[:, 2]
    den = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = q[:, :2] / den[:, None]
    out[~np.isfinite(out).all(axis=1)] = np.nan
    out[np.abs(den) < 1e-12] = np.nan
    return out


def _pitch_residuals(
    H: np.ndarray, pairs: Sequence[tuple[float, float, float, float]]
) -> np.ndarray:
    if not pairs:
        return np.zeros(0, dtype=np.float64)
    uv = np.array([[p[0], p[1]] for p in pairs], dtype=np.float64)
    target = np.array([[p[2], p[3]] for p in pairs], dtype=np.float64)
    q = _project_points(H, uv)
    r = np.hypot(q[:, 0] - target[:, 0], q[:, 1] - target[:, 1])
    r[~np.isfinite(r)] = np.inf
    return r


def _drift(
    Ha: np.ndarray, Hb: np.ndarray, image_points: Sequence[tuple[float, float]]
) -> tuple[float, float]:
    if not image_points:
        return float("inf"), float("inf")
    pts = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    qa = _project_points(Ha, pts)
    qb = _project_points(Hb, pts)
    ok = (
        np.isfinite(qa).all(axis=1)
        & np.isfinite(qb).all(axis=1)
        & (qa[:, 0] >= -21.0)
        & (qa[:, 0] <= 126.0)
        & (qa[:, 1] >= -13.6)
        & (qa[:, 1] <= 81.6)
        & (qb[:, 0] >= -21.0)
        & (qb[:, 0] <= 126.0)
        & (qb[:, 1] >= -13.6)
        & (qb[:, 1] <= 81.6)
    )
    if not ok.any():
        return float("inf"), float("inf")
    d = np.hypot(qa[ok, 0] - qb[ok, 0], qa[ok, 1] - qb[ok, 1])
    return float(np.median(d)), float(np.percentile(d, 90))


def _containment(
    H: np.ndarray, probes: Sequence[tuple[float, float]], margin: float = 3.0
) -> float | None:
    if not probes:
        return None
    pts = np.asarray(probes, dtype=np.float64).reshape(-1, 2)
    q = _project_points(H, pts)
    finite = np.isfinite(q).all(axis=1)
    total = int(finite.sum())
    if total == 0:
        return 0.0
    inside = (
        finite
        & (q[:, 0] >= -margin)
        & (q[:, 0] <= ph.PITCH_WIDTH_M + margin)
        & (q[:, 1] >= -margin)
        & (q[:, 1] <= ph.PITCH_HEIGHT_M + margin)
    )
    return float(inside.sum()) / float(total)


def _valid_geometry(
    H: np.ndarray | None,
    image_points: Any,
    probes: Sequence[tuple[float, float]] | None = None,
    *,
    inverse: np.ndarray | None = None,
) -> bool:
    if H is None or not np.isfinite(H).all():
        return False
    if inverse is None:
        try:
            P = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return False
    else:
        P = inverse
    if not np.isfinite(P).all() or float(np.max(np.abs(P))) <= 1e-12:
        return False
    if not _pitch_plane_consistent(P):
        return False
    arr = np.asarray(image_points, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 4:
        pts = arr[:, :2]
    else:
        pts = arr.reshape(-1, 2)
    if len(pts) >= 2:
        spread = float(np.hypot(*(pts.max(axis=0) - pts.min(axis=0))))
        if spread <= 1e-6:
            return False
        den = pts @ H[2, :2] + H[2, 2]
        if not (np.all(den > 0) or np.all(den < 0)):
            return False
        if float(np.min(np.abs(den)) / max(float(np.median(np.abs(den))), 1e-12)) < 0.005:
            return False
        centre = pts.mean(axis=0)
        step = max(4.0, 0.02 * spread)
        probe_img = np.array([centre, centre + [step, 0.0], centre + [0.0, step]])
        q = _project_points(H, probe_img)
        if not np.isfinite(q).all():
            return False
        cross = (q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[1, 1] - q[0, 1]) * (
            q[2, 0] - q[0, 0]
        )
        if not math.isfinite(float(cross)) or cross <= 0.0:
            return False
    axis_pitch = np.array([[52.5, 34.0], [62.5, 34.0], [52.5, 44.0]], dtype=np.float64)
    axes = _project_points(P, axis_pitch)
    if not np.isfinite(axes).all():
        return False
    vx = axes[1] - axes[0]
    vy = axes[2] - axes[0]
    nx = float(np.hypot(vx[0], vx[1]))
    ny = float(np.hypot(vy[0], vy[1]))
    if not (math.isfinite(nx) and math.isfinite(ny)) or nx <= 1e-9 or ny <= 1e-9:
        return False
    cross = float(vx[0] * vy[1] - vx[1] * vy[0])
    if not math.isfinite(cross) or cross <= 0.0:
        return False
    cosang = abs(float(vx[0] * vy[0] + vx[1] * vy[1]) / (nx * ny))
    if cosang > 0.98:
        return False
    ratio = nx / ny
    if ratio < 0.05 or ratio > 20.0:
        return False
    if probes and len(probes) >= 4:
        cont = _containment(H, probes, 3.0)
        if cont is not None and cont < 0.5:
            return False
    return True


def _check_geometry(
    H: np.ndarray,
    pairs: Sequence[tuple[float, float, float, float]],
    probes: Sequence[tuple[float, float]] | None = None,
) -> bool:
    try:
        P_raw = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return False
    if not np.isfinite(P_raw).all():
        return False
    scale = float(np.max(np.abs(P_raw)))
    if scale <= 1e-12:
        return False
    P = P_raw / scale
    if not _pitch_plane_consistent(P):
        return False
    if len(pairs) < 4:
        return False
    img = np.array([[p[0], p[1]] for p in pairs], dtype=np.float64)
    spread = float(np.hypot(*(img.max(axis=0) - img.min(axis=0))))
    if spread <= 1e-6:
        return False
    den = H[2, 0] * img[:, 0] + H[2, 1] * img[:, 1] + H[2, 2]
    if not (np.all(den > 0) or np.all(den < 0)):
        return False
    if float(np.min(np.abs(den)) / max(float(np.median(np.abs(den))), 1e-12)) < 0.01:
        return False
    corners = []
    for x, y in _CORNER_PITCH:
        p = ph._apply_homography(P, x, y)
        if p is None or not math.isfinite(p[0]) or not math.isfinite(p[1]):
            return False
        corners.append(p)
    corners_arr = np.asarray(corners, dtype=np.float64)
    if float(np.max(np.abs(corners_arr))) > 1e7:
        return False
    span = max(
        float(np.linalg.norm(corners_arr[a] - corners_arr[b])) for a in range(4) for b in range(4)
    )
    ratio = span / spread
    if ratio < 0.35 or ratio > 200.0:
        return False
    return _valid_geometry(H, pairs, probes, inverse=P_raw)


def _obs_covariance(
    H: np.ndarray,
    pairs: Sequence[tuple[float, float, float, float]],
) -> np.ndarray | None:
    if H is None or len(pairs) < 4:
        return None
    uv = np.array([[p[0], p[1]] for p in pairs], dtype=np.float64)
    z = _project_points(H, uv)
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


def _obs_uncertainty_from_covariance(
    H: np.ndarray,
    covariance: np.ndarray,
    eval_pts: Sequence[tuple[float, float]],
    sigma: float = 1.0,
) -> tuple[float, float] | None:
    if covariance is None or not eval_pts:
        return None
    E = np.asarray(eval_pts, dtype=np.float64).reshape(-1, 2)
    zz = _project_points(H, E)
    qx_all = zz[:, 0]
    qy_all = zz[:, 1]
    valid = (
        np.isfinite(zz).all(axis=1)
        & (qx_all >= -50.0)
        & (qx_all <= 155.0)
        & (qy_all >= -50.0)
        & (qy_all <= 118.0)
    )
    if not valid.any():
        return None
    qx = qx_all[valid]
    qy = qy_all[valid]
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
    diagonal = (sigma * sigma) * (np.sum(left0 * A0, axis=1) + np.sum(left1 * A1, axis=1))
    values = np.sqrt(np.maximum(diagonal, 0.0))
    return float(np.median(values)), float(np.percentile(values, 90))


def _obs_uncertainty(
    H: np.ndarray,
    pairs: Sequence[tuple[float, float, float, float]],
    eval_pts: Sequence[tuple[float, float]],
    sigma: float = 1.0,
) -> tuple[float, float] | None:
    if H is None or len(pairs) < 4 or not eval_pts:
        return None
    covariance = _obs_covariance(H, pairs)
    if covariance is None:
        return None
    return _obs_uncertainty_from_covariance(H, covariance, eval_pts, sigma)


def _local_apply(g: np.ndarray, z: np.ndarray) -> np.ndarray:
    x = z[:, 0]
    y = z[:, 1]
    den = g[6] * x + g[7] * y + 1.0
    X = (1.0 + g[0]) * x + g[1] * y + g[2]
    Y = g[3] * x + (1.0 + g[4]) * y + g[5]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack([X / den, Y / den])


def _gn_step(
    z: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    g: np.ndarray,
    prior_pts: np.ndarray,
    prior_lam: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    m = len(z)
    x = z[:, 0]
    y = z[:, 1]
    den = g[6] * x + g[7] * y + 1.0
    if np.any(np.abs(den) < 1e-6) or not np.isfinite(den).all():
        return None
    X = (1.0 + g[0]) * x + g[1] * y + g[2]
    Y = g[3] * x + (1.0 + g[4]) * y + g[5]
    rX = X / den - target[:, 0]
    rY = Y / den - target[:, 1]
    invden = 1.0 / den
    invden2 = invden * invden
    dX = np.zeros((m, 8), dtype=np.float64)
    dY = np.zeros((m, 8), dtype=np.float64)
    dX[:, 0] = x
    dX[:, 1] = y
    dX[:, 2] = 1.0
    dY[:, 3] = x
    dY[:, 4] = y
    dY[:, 5] = 1.0
    JX = dX * invden[:, None]
    JY = dY * invden[:, None]
    JX[:, 6] = -X * x * invden2
    JX[:, 7] = -X * y * invden2
    JY[:, 6] = -Y * x * invden2
    JY[:, 7] = -Y * y * invden2
    w = np.sqrt(weights)
    n_prior = len(prior_pts)
    res = np.empty(2 * m + 2 * n_prior, dtype=np.float64)
    J = np.empty((2 * m + 2 * n_prior, 8), dtype=np.float64)
    res[0 : 2 * m : 2] = rX * w
    res[1 : 2 * m : 2] = rY * w
    J[0 : 2 * m : 2] = JX * w[:, None]
    J[1 : 2 * m : 2] = JY * w[:, None]
    if n_prior:
        xp = prior_pts[:, 0]
        yp = prior_pts[:, 1]
        denp = g[6] * xp + g[7] * yp + 1.0
        if np.any(np.abs(denp) < 1e-6) or not np.isfinite(denp).all():
            return None
        Xp = (1.0 + g[0]) * xp + g[1] * yp + g[2]
        Yp = g[3] * xp + (1.0 + g[4]) * yp + g[5]
        rpX = Xp / denp - xp
        rpY = Yp / denp - yp
        invp = 1.0 / denp
        invp2 = invp * invp
        dXp = np.zeros((n_prior, 8), dtype=np.float64)
        dYp = np.zeros((n_prior, 8), dtype=np.float64)
        dXp[:, 0] = xp
        dXp[:, 1] = yp
        dXp[:, 2] = 1.0
        dYp[:, 3] = xp
        dYp[:, 4] = yp
        dYp[:, 5] = 1.0
        JXp = dXp * invp[:, None]
        JYp = dYp * invp[:, None]
        JXp[:, 6] = -Xp * xp * invp2
        JXp[:, 7] = -Xp * yp * invp2
        JYp[:, 6] = -Yp * xp * invp2
        JYp[:, 7] = -Yp * yp * invp2
        wp = math.sqrt(prior_lam)
        base = 2 * m
        res[base : base + 2 * n_prior : 2] = rpX * wp
        res[base + 1 : base + 2 * n_prior : 2] = rpY * wp
        J[base : base + 2 * n_prior : 2] = JXp * wp
        J[base + 1 : base + 2 * n_prior : 2] = JYp * wp
    return J.T @ J, J.T @ res


def _gn_fuse_free(
    pairs: Sequence[tuple[float, float, float, float]],
    Hpred: np.ndarray,
    lam: float,
    max_grid_med: float = 12.0,
    max_grid_p90: float = 30.0,
) -> np.ndarray | None:
    if len(pairs) < 3 or Hpred is None:
        return None
    uv = np.array([[p[0], p[1]] for p in pairs], dtype=np.float64)
    target = np.array([[p[2], p[3]] for p in pairs], dtype=np.float64)
    z = _project_points(Hpred, uv)
    if not np.isfinite(z).all():
        return None
    g = np.zeros(8, dtype=np.float64)
    for iteration in range(4):
        pred = _local_apply(g, z)
        r = np.hypot(pred[:, 0] - target[:, 0], pred[:, 1] - target[:, 1])
        if iteration > 0:
            wts = np.where(r <= 2.0, 1.0, 2.0 / np.maximum(r, 1e-9))
        else:
            wts = np.ones(len(pairs), dtype=np.float64)
        step = _gn_step(z, target, wts, g, PRIOR_GRID, lam)
        if step is None:
            return None
        A, b = step
        try:
            delta = np.linalg.solve(A + 1e-9 * np.eye(8), -b)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(delta).all():
            return None
        g = g + delta
        if float(np.max(np.abs(delta))) < 1e-9:
            break
    G = np.array(
        [[1.0 + g[0], g[1], g[2]], [g[3], 1.0 + g[4], g[5]], [g[6], g[7], 1.0]],
        dtype=np.float64,
    )
    gp = _project_points(G, PRIOR_GRID)
    if not np.isfinite(gp).all():
        return None
    disp = np.hypot(gp[:, 0] - PRIOR_GRID[:, 0], gp[:, 1] - PRIOR_GRID[:, 1])
    if float(np.percentile(disp, 90)) > max_grid_p90 or float(np.median(disp)) > max_grid_med:
        return None
    H = G @ Hpred
    return _norm_h(H)


def _fuse_pairs(
    pairs: Sequence[tuple[float, float, float, float]],
    Hpred: np.ndarray,
    lam: float,
    max_grid_med: float = 12.0,
    max_grid_p90: float = 30.0,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]] | None:
    if len(pairs) < 3:
        return None
    cur = list(pairs)
    H: np.ndarray | None = None
    for _ in range(3):
        H = _gn_fuse_free(cur, Hpred, lam, max_grid_med=max_grid_med, max_grid_p90=max_grid_p90)
        if H is None:
            return None
        r = _pitch_residuals(H, cur)
        keep = [p for p, rr in zip(cur, r, strict=True) if rr <= PAIR_TRIM_M]
        if len(keep) < 3:
            keep = [p for p, rr in zip(cur, r, strict=True) if rr <= MAX_PAIR_RES_M]
            if len(keep) < 3:
                return None
        if len(keep) == len(cur):
            break
        cur = keep
    if not _check_geometry(H, cur):
        return None
    r = _pitch_residuals(H, cur)
    if not np.isfinite(r).all() or float(np.max(r)) > MAX_PAIR_RES_M:
        return None
    return H, cur


def _trusted_blend_alpha(obs: _Observation) -> float:
    grid = obs.grid_p90
    if grid <= 12.0:
        alpha = 0.16
    elif grid <= 30.0:
        alpha = 0.10
    elif grid <= 60.0:
        alpha = 0.08
    else:
        alpha = 0.06
    if obs.support_ratio < 0.75:
        alpha *= 0.7
    if len(obs.pairs) < 8:
        alpha *= 0.8
    return max(0.03, min(0.20, alpha))


def _blend_observation(
    obs: _Observation,
    Hpred: np.ndarray,
    alpha: float,
    probes: Sequence[tuple[float, float]],
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]] | None:
    if not obs.pairs or Hpred is None:
        return None
    uv = np.array([[p[0], p[1]] for p in obs.pairs], dtype=np.float64)
    target = np.array([[p[2], p[3]] for p in obs.pairs], dtype=np.float64)
    zp = _project_points(Hpred, uv)
    if not np.isfinite(zp).all():
        return None
    blended = (1.0 - alpha) * zp + alpha * target
    if not np.isfinite(blended).all():
        return None
    cur = [
        (float(uv[i, 0]), float(uv[i, 1]), float(blended[i, 0]), float(blended[i, 1]))
        for i in range(len(uv))
    ]
    H: np.ndarray | None = None
    for _ in range(3):
        H = ph._fit_homography(cur)
        if H is None:
            return None
        r = _pitch_residuals(H, cur)
        keep = [
            p
            for p, rr in zip(cur, r, strict=True)
            if math.isfinite(float(rr)) and float(rr) <= PAIR_TRIM_M
        ]
        if len(keep) < 4:
            keep = [
                p
                for p, rr in zip(cur, r, strict=True)
                if math.isfinite(float(rr)) and float(rr) <= MAX_PAIR_RES_M
            ]
            if len(keep) < 4:
                return None
        if len(keep) == len(cur):
            break
        cur = keep
    H = ph._fit_homography(cur)
    if H is None:
        return None
    if not _check_geometry(H, cur, probes):
        return None
    pix = np.array([[p[0], p[1]] for p in cur], dtype=np.float64)
    mapped = _project_points(H, pix)
    if not np.isfinite(mapped).all():
        return None
    stored = [
        (float(cur[i][0]), float(cur[i][1]), float(mapped[i, 0]), float(mapped[i, 1]))
        for i in range(len(cur))
    ]
    return H, stored


def _fit_similarity(
    prev_pts: np.ndarray, cur_pts: np.ndarray
) -> tuple[np.ndarray, float, float, float] | None:
    n = len(prev_pts)
    if n < 2:
        return None
    A = np.asarray(prev_pts, dtype=np.float64)
    B = np.asarray(cur_pts, dtype=np.float64)
    spread = float(np.hypot(*(A.max(axis=0) - A.min(axis=0)))) if n > 1 else 0.0
    if not math.isfinite(spread) or spread <= 1.5:
        return None
    c: complex | None = None
    res: np.ndarray | None = None
    for _ in range(3):
        if len(A) < 2:
            return None
        ca = A.mean(axis=0)
        cb = B.mean(axis=0)
        a = A - ca
        b = B - cb
        denom = float(np.sum(a * a))
        if denom <= 1e-6:
            return None
        c = np.vdot(a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]) / denom
        if abs(c) <= 1e-4 or not np.isfinite(c):
            return None
        pred = (
            np.column_stack(
                [
                    c.real * a[:, 0] - c.imag * a[:, 1],
                    c.imag * a[:, 0] + c.real * a[:, 1],
                ]
            )
            + cb
        )
        res = np.hypot(pred[:, 0] - B[:, 0], pred[:, 1] - B[:, 1])
        lim = max(6.0, 0.08 * spread)
        if len(A) >= 3 and float(res.max()) > lim:
            keep = res <= max(4.0, float(np.median(res)) * 2.5)
            if 2 <= int(keep.sum()) < len(A):
                A = A[keep]
                B = B[keep]
                continue
        break
    if c is None or res is None:
        return None
    scale = abs(c)
    if not (0.75 <= scale <= 1.33):
        return None
    angle = math.atan2(c.imag, c.real)
    if abs(angle) > 0.35:
        return None
    if len(A) >= 3 and float(res.max()) > max(12.0, 0.18 * spread):
        return None
    a_, b_ = c.real, c.imag
    ca = A.mean(axis=0)
    cb = B.mean(axis=0)
    t = cb - np.array([[a_, -b_], [b_, a_]]) @ ca
    M = np.array([[a_, -b_, t[0]], [b_, a_, t[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
    return M, float(res.max()), scale, angle


def _estimate_motion(
    prev_pts: np.ndarray | None,
    cur_pts: np.ndarray | None,
    gap_steps: int = 1,
) -> np.ndarray | None:
    if prev_pts is None or cur_pts is None or len(prev_pts) == 0 or len(cur_pts) == 0:
        return None
    P = np.unique(np.round(np.asarray(prev_pts, dtype=np.float64).reshape(-1, 2), 4), axis=0)
    C = np.unique(np.round(np.asarray(cur_pts, dtype=np.float64).reshape(-1, 2), 4), axis=0)
    gap = max(1, int(gap_steps))
    max_scale_dev = MOTION_SCALE_RATE + 0.015 * (gap - 1)
    max_angle = MOTION_ANGLE_RATE + 0.015 * (gap - 1)
    max_trans = min(
        MOTION_TRANSLATION_MAX,
        MOTION_TRANSLATION_BASE + MOTION_TRANSLATION_RATE * (gap - 1),
    )
    if len(P) < 2 or len(C) < 2:
        if len(P) >= 1 and len(C) >= 1:
            D = np.hypot(C[None, :, 0] - P[:, None, 0], C[None, :, 1] - P[:, None, 1])
            i, j = np.unravel_index(int(np.argmin(D)), D.shape)
            if D[i, j] <= 40.0:
                d = C[j] - P[i]
                if float(np.hypot(d[0], d[1])) <= min(50.0, max_trans):
                    return np.array(
                        [[1.0, 0.0, d[0]], [0.0, 1.0, d[1]], [0.0, 0.0, 1.0]],
                        dtype=np.float64,
                    )
        return None
    diff = C[None, :, :] - P[:, None, :]
    bin_size = 12.0
    keys = np.round(diff / bin_size).astype(np.int64)
    flat = keys[:, :, 0] * 100003 + keys[:, :, 1]
    vals, counts = np.unique(flat, return_counts=True)
    order = np.argsort(-counts)
    candidates: list[np.ndarray] = []
    seen: set[tuple[int, int]] = set()
    for idx in order[:20]:
        k = vals[idx]
        ky = int(k % 100003)
        kx = int((k - ky) // 100003)
        inbin = flat == k
        t = diff[inbin].mean(axis=0) if inbin.any() else np.array([kx * bin_size, ky * bin_size])
        key = (round(float(t[0])), round(float(t[1])))
        if key in seen:
            continue
        seen.add(key)
        candidates.append(t)
    best: tuple[tuple[int, float], np.ndarray] | None = None
    for t in candidates[:12]:
        if float(np.hypot(t[0], t[1])) > min(MOTION_MAX_CANDIDATE_DISPLACEMENT, max_trans):
            continue
        D = np.hypot(
            C[None, :, 0] - (P[:, None, 0] + t[0]),
            C[None, :, 1] - (P[:, None, 1] + t[1]),
        )
        ni = D.argmin(axis=1)
        nj = D.argmin(axis=0)
        matches = [
            (i, int(j)) for i, j in enumerate(ni) if int(nj[int(j)]) == i and D[i, int(j)] <= 18.0
        ]
        if len(matches) < 2:
            continue
        A = P[[i for i, _ in matches]]
        B = C[[j for _, j in matches]]
        M: np.ndarray | None = None
        if len(matches) >= 3:
            sim = _fit_similarity(A, B)
            if sim is not None:
                M = sim[0]
        if M is None:
            med = np.median(B - A, axis=0)
            M = np.array(
                [[1.0, 0.0, med[0]], [0.0, 1.0, med[1]], [0.0, 0.0, 1.0]], dtype=np.float64
            )
        a, b = float(M[0, 0]), float(M[1, 0])
        scale = math.hypot(a, b)
        angle = math.atan2(b, a)
        if abs(scale - 1.0) > max_scale_dev or abs(angle) > max_angle:
            continue
        pred = P @ M[:2, :2].T + M[:2, 2]
        D2 = np.hypot(C[None, :, 0] - pred[:, None, 0], C[None, :, 1] - pred[:, None, 1])
        pairs: list[tuple[int, int]] = []
        used_c: set[int] = set()
        for i in np.argsort(D2.min(axis=1)):
            j = int(D2[i].argmin())
            if j in used_c or D2[i, j] > 12.0:
                continue
            used_c.add(j)
            pairs.append((int(i), j))
        if len(pairs) >= 2:
            A2 = P[[i for i, _ in pairs]]
            B2 = C[[j for _, j in pairs]]
            sim2 = _fit_similarity(A2, B2)
            if sim2 is not None:
                M = sim2[0]
                pred = P @ M[:2, :2].T + M[:2, 2]
                D2 = np.hypot(C[None, :, 0] - pred[:, None, 0], C[None, :, 1] - pred[:, None, 1])
                pairs = []
                used_c = set()
                for i in np.argsort(D2.min(axis=1)):
                    j = int(D2[i].argmin())
                    if j in used_c or D2[i, j] > 12.0:
                        continue
                    used_c.add(j)
                    pairs.append((int(i), j))
                a, b = float(M[0, 0]), float(M[1, 0])
                scale = math.hypot(a, b)
                angle = math.atan2(b, a)
                if abs(scale - 1.0) > max_scale_dev or abs(angle) > max_angle:
                    continue
        r = np.array([D2[i, j] for i, j in pairs]) if pairs else np.array([])
        rms = float(np.sqrt(np.mean(r * r))) if len(r) else 99.0
        need = 3 if min(len(P), len(C)) >= 3 else 2
        if len(pairs) < need or rms > MOTION_RMS_MAX_PX:
            continue
        A3 = P[[i for i, _ in pairs]]
        spread = float(np.hypot(*(A3.max(axis=0) - A3.min(axis=0)))) if len(A3) else 0.0
        if len(pairs) == 2 and spread < 40.0:
            continue
        key = (len(pairs), -rms)
        if best is None or key > best[0]:
            best = (key, M)
    return None if best is None else best[1]


def _canonical_matches(
    H: np.ndarray,
    uv: np.ndarray,
    img_tol: float = CANON_IMG_TOL,
    pitch_tol: float = CANON_PITCH_TOL,
) -> list[tuple[float, float, float, float]]:
    if H is None or len(uv) == 0:
        return []
    Pinv = _inv_normalized(H)
    if Pinv is None:
        return []
    C = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    _, uniq = np.unique(np.round(C, 4), axis=0, return_index=True)
    C = C[np.sort(uniq)]
    proj_img = _project_points(Pinv, _CANON_PITCH)
    proj_pitch = _project_points(H, C)
    valid_img = np.isfinite(proj_img).all(axis=1)
    valid_p = np.isfinite(proj_pitch).all(axis=1)
    C = C[valid_p]
    proj_pitch = proj_pitch[valid_p]
    if len(C) == 0:
        return []
    D_img = np.hypot(C[:, None, 0] - proj_img[None, :, 0], C[:, None, 1] - proj_img[None, :, 1])
    D_img[:, ~valid_img] = np.inf
    D_pitch = np.hypot(
        proj_pitch[:, None, 0] - _CANON_PITCH[None, :, 0],
        proj_pitch[:, None, 1] - _CANON_PITCH[None, :, 1],
    )
    ni = D_img.argmin(axis=1)
    nj = D_img.argmin(axis=0)
    out: list[tuple[float, float, float, float]] = []
    for i, j in enumerate(ni):
        j = int(j)
        if int(nj[j]) != i:
            continue
        if D_img[i, j] > img_tol or D_pitch[i, j] > pitch_tol:
            continue
        out.append(
            (
                float(C[i, 0]),
                float(C[i, 1]),
                float(_CANON_PITCH[j, 0]),
                float(_CANON_PITCH[j, 1]),
            )
        )
    return out


def _carry_pairs(
    prev_pairs: Sequence[tuple[float, float, float, float]] | None,
    Hprev: np.ndarray | None,
    uv: np.ndarray,
    M: np.ndarray | None,
    tol: float = CARRY_TOL_PX,
) -> list[tuple[float, float, float, float]]:
    if not prev_pairs or uv is None or len(uv) == 0 or M is None or Hprev is None:
        return []
    Pprev = _inv_normalized(Hprev)
    if Pprev is None:
        return []
    C = np.unique(np.round(np.asarray(uv, dtype=np.float64).reshape(-1, 2), 4), axis=0)
    out: list[tuple[float, float, float, float]] = []
    used: set[int] = set()
    seen_targets: set[tuple[float, float]] = set()
    pitch_xy = np.array([[p[2], p[3]] for p in prev_pairs], dtype=np.float64)
    prev_img = _project_points(Pprev, pitch_xy)
    for idx, p in enumerate(prev_pairs):
        px, py = float(p[2]), float(p[3])
        tkey = (round(px, 3), round(py, 3))
        if tkey in seen_targets:
            continue
        seen_targets.add(tkey)
        if not np.isfinite(prev_img[idx]).all():
            continue
        q = np.array([prev_img[idx, 0], prev_img[idx, 1], 1.0]) @ M.T
        if not np.isfinite(q).all() or abs(q[2]) < 1e-12:
            continue
        qx, qy = q[0] / q[2], q[1] / q[2]
        d = np.hypot(C[:, 0] - qx, C[:, 1] - qy)
        j = int(d.argmin())
        if d[j] > tol or j in used:
            continue
        used.add(j)
        out.append((float(C[j, 0]), float(C[j, 1]), px, py))
    return out


def _make_pitch_homography(
    H: np.ndarray | None,
    pairs: Sequence[tuple[float, float, float, float]],
    count: int,
) -> ph.PitchHomography | None:
    if H is None or not np.isfinite(H).all():
        return None
    P = _inv_normalized(H)
    if P is None:
        return None
    front_sign = ph._front_sign(P, pairs)
    if front_sign is None:
        return None
    if not ph._pitch_corners_front(
        P, front_sign, margin_x=PRIOR_MARGIN_X_M, margin_y=PRIOR_MARGIN_Y_M
    ):
        return None
    Hn = np.array(H, dtype=np.float64, copy=True)
    Pn = np.array(P, dtype=np.float64, copy=True)
    Hn.setflags(write=False)
    Pn.setflags(write=False)
    return ph.PitchHomography(
        image_to_pitch=Hn,
        pitch_to_image=Pn,
        keypoint_count=int(count),
        front_sign=front_sign,
    )


def _pairs_uv(pairs: Sequence[tuple[float, float, float, float]]) -> np.ndarray:
    if not pairs:
        return np.zeros((0, 2), dtype=np.float64)
    return np.array([[p[0], p[1]] for p in pairs], dtype=np.float64)


def _raw_keypoint_uv(keypoints: Any) -> np.ndarray:
    return _pairs_uv(ph._keypoint_correspondences(keypoints))


def _main_camera_ok(probes: Sequence[tuple[float, float]] | None) -> bool:
    if not probes:
        return True
    return len(probes) >= MIN_MAIN_PROBES


def _camera_change_ok(
    Ha: np.ndarray,
    Hb: np.ndarray,
    gap_steps: int = 1,
    pitch_points: Sequence[tuple[float, float]] | None = None,
    current_pixels: Sequence[tuple[float, float]] | None = None,
) -> bool:
    Pa = _inv_normalized(Ha)
    Pb = _inv_normalized(Hb)
    if Pa is None or Pb is None:
        return False
    if pitch_points is not None and current_pixels is not None:
        P = np.asarray(pitch_points, dtype=np.float64)
        B = np.asarray(current_pixels, dtype=np.float64)
        if P.ndim != 2 or P.shape[1] != 2 or B.shape != P.shape or len(P) < 4:
            return False
    else:
        P = _CANON_PITCH
        B = _project_points(Pb, P)
    A = _project_points(Pa, P)
    finite = np.isfinite(A).all(axis=1) & np.isfinite(B).all(axis=1)
    if int(finite.sum()) < 4:
        return False
    finite &= (np.abs(A) < 1e6).all(axis=1) & (np.abs(B) < 1e6).all(axis=1)
    if int(finite.sum()) < 4:
        return False
    Bf = B[finite]
    extent_b = float(
        max(
            Bf[:, 0].max() - Bf[:, 0].min(),
            Bf[:, 1].max() - Bf[:, 1].min(),
            100.0,
        )
    )
    limit = extent_b * 4.0 + 500.0
    keep = finite & (np.abs(A) <= limit).all(axis=1)
    if int(keep.sum()) < 4:
        return False
    A = A[keep]
    B = B[keep]
    spread = max(
        float(np.hypot(*(A.max(axis=0) - A.min(axis=0)))),
        float(np.hypot(*(B.max(axis=0) - B.min(axis=0)))),
        100.0,
    )
    ca = A.mean(axis=0)
    cb = B.mean(axis=0)
    aa = A - ca
    bb = B - cb
    denom = float(np.sum(aa * aa))
    if denom <= 1e-6:
        return False
    c = np.vdot(aa[:, 0] + 1j * aa[:, 1], bb[:, 0] + 1j * bb[:, 1]) / denom
    if not np.isfinite(c) or abs(c) <= 1e-4:
        return False
    scale = abs(c)
    angle = math.atan2(c.imag, c.real)
    t = cb - np.array([[c.real, -c.imag], [c.imag, c.real]]) @ ca
    translation = float(np.hypot(t[0], t[1]))
    gap = max(1, int(gap_steps))
    scale_limit = min(0.25, 0.12 + 0.02 * (gap - 1))
    angle_limit = min(0.25, 0.05 + 0.02 * (gap - 1))
    translation_limit = spread * min(0.8, 0.25 + 0.08 * (gap - 1))
    return (
        abs(scale - 1.0) <= scale_limit
        and abs(angle) <= angle_limit
        and translation <= translation_limit
    )


def _fit_player_observation(
    player_pairs: Sequence[tuple[float, float, float, float]] | None,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]] | None:
    if player_pairs is None or len(player_pairs) < PLAYER_MIN_INLIERS:
        return None
    cur = list(player_pairs)
    uv = np.array([[p[0], p[1]] for p in cur], dtype=np.float64)
    pitch = np.array([[p[2], p[3]] for p in cur], dtype=np.float64)
    if float(np.hypot(*(uv.max(axis=0) - uv.min(axis=0)))) < PLAYER_MIN_IMAGE_SPREAD:
        return None
    if float(np.hypot(*(pitch.max(axis=0) - pitch.min(axis=0)))) < PLAYER_MIN_SPREAD_M:
        return None
    H: np.ndarray | None = None
    for _ in range(4):
        H = ph._fit_homography(cur)
        if H is None:
            return None
        r = _pitch_residuals(H, cur)
        if not np.isfinite(r).all():
            return None
        keep = [p for p, rr in zip(cur, r, strict=True) if rr <= PLAYER_MAX_RES_M]
        if len(keep) < PLAYER_MIN_INLIERS:
            return None
        if len(keep) == len(cur):
            break
        cur = keep
    if H is None:
        return None
    r = _pitch_residuals(H, cur)
    if not np.isfinite(r).all() or float(np.sqrt(np.mean(r * r))) > 1.5:
        return None
    if not _valid_geometry(H, cur):
        return None
    P = np.array([[p[2], p[3]] for p in cur], dtype=np.float64)
    if float(np.hypot(*(P.max(axis=0) - P.min(axis=0)))) < PLAYER_MIN_SPREAD_M:
        return None
    return H, cur


class PitchStabilizer:
    def __init__(self, detection_fps: float | None = None) -> None:
        self.fps = (
            float(detection_fps)
            if detection_fps is not None
            and math.isfinite(float(detection_fps))
            and float(detection_fps) > 0
            else DEFAULT_FPS
        )
        self.max_hold_steps = max(1, int(round(MAX_HOLD_SECONDS * self.fps)))
        self.max_trusted_age_steps = max(2, int(round(MAX_TRUSTED_AGE_SECONDS * self.fps)))
        self.max_backfill_steps = max(1, int(round(MAX_BACKFILL_SECONDS * self.fps)))

        self.H: np.ndarray | None = None
        self.pairs: list[tuple[float, float, float, float]] | None = None
        self.last_index: int | None = None
        self.prev_raw: np.ndarray | None = None
        self.prev_index: int | None = None
        self.last_trusted_index: int | None = None
        self.unanchored = 0
        self.cooldown = 0
        self.pending_seed: tuple[np.ndarray, list[tuple[float, float, float, float]]] | None = None
        self._leading: list[dict[str, Any]] = []
        self._has_seeded = False
        self._backfilled: dict[int, ph.PitchHomography] = {}
        self._reference_H: np.ndarray | None = None
        self._reference_index: int | None = None
        self.last_source: str = "no_state"

    def backfilled(self) -> Mapping[int, ph.PitchHomography]:
        return dict(self._backfilled)

    def _drop(self, *, cooldown_steps: int = 0) -> None:
        self.H = None
        self.pairs = None
        self.last_index = None
        self.last_trusted_index = None
        self.unanchored = 0
        self.pending_seed = None
        if cooldown_steps > 0:
            self.cooldown = max(self.cooldown, cooldown_steps)

    def _remember_raw(self, index: int, uv: np.ndarray) -> None:
        if uv is not None and len(uv) > 0:
            self.prev_raw = np.array(uv, dtype=np.float64, copy=True)
            self.prev_index = index

    def _remember_reference(self, H: np.ndarray, index: int) -> None:
        self._reference_H = np.array(H, dtype=np.float64, copy=True)
        self._reference_index = int(index)

    def _reference_ok(
        self,
        H: np.ndarray,
        index: int,
        pairs: Sequence[tuple[float, float, float, float]],
    ) -> bool:
        if self._reference_H is None:
            return True
        ref_index = self._reference_index if self._reference_index is not None else index
        pitch_points = [(p[2], p[3]) for p in pairs]
        current_pixels = [(p[0], p[1]) for p in pairs]
        return _camera_change_ok(
            self._reference_H,
            H,
            max(1, index - ref_index),
            pitch_points,
            current_pixels,
        )

    def _keypoint_observation(
        self,
        keypoints: Any,
        probes: Sequence[tuple[float, float]],
        raw_uv: np.ndarray,
        *,
        pairs_all: Sequence[tuple[float, float, float, float]] | None = None,
    ) -> _Observation | None:
        if pairs_all is None:
            pairs_all = ph._keypoint_correspondences(keypoints)
        fitted = ph._pitch_homography_from_pairs(pairs_all)
        if fitted is None:
            return None
        H = np.array(fitted.image_to_pitch, dtype=np.float64, copy=True)
        res = _pitch_residuals(H, pairs_all)
        pairs = [
            p
            for p, rr in zip(pairs_all, res, strict=True)
            if math.isfinite(float(rr)) and float(rr) <= MAX_PAIR_RES_M
        ]
        if len(pairs) < 4:
            return None
        if not _check_geometry(H, pairs, probes):
            return None
        targets = np.array([[p[2], p[3]] for p in pairs], dtype=np.float64)
        covariance = np.cov(targets.T)
        eigenvalues = np.linalg.eigvalsh(covariance)
        if eigenvalues[1] <= 1e-9 or eigenvalues[0] / eigenvalues[1] < MIN_KEYPOINT_COV_RATIO:
            return None
        containment: float | None = None
        if probes and len(probes) >= 4:
            containment = _containment(H, probes, 3.0)
            if containment is not None and containment < 0.7:
                return None
        eval_pts = list(probes or []) + [(float(u), float(v)) for u, v in raw_uv]
        obs_covariance = _obs_covariance(H, pairs)
        if obs_covariance is None:
            return None
        unc = _obs_uncertainty_from_covariance(H, obs_covariance, eval_pts)
        if unc is None:
            return None
        med, p90 = unc
        P = _inv_normalized(H)
        if P is None:
            return None
        grid_img = _project_points(P, PRIOR_GRID)
        grid_valid = np.isfinite(grid_img).all(axis=1)
        if not grid_valid.any():
            return None
        grid_unc = _obs_uncertainty_from_covariance(
            H,
            obs_covariance,
            [(float(u), float(v)) for u, v in grid_img[grid_valid]],
        )
        if grid_unc is None:
            return None
        grid_med, grid_p90 = grid_unc
        total_pairs = len(pairs_all)
        support_ratio = len(pairs) / max(total_pairs, 1)
        return _Observation(
            H=H,
            pairs=pairs,
            med=med,
            p90=p90,
            containment=containment,
            total_pairs=total_pairs,
            support_ratio=support_ratio,
            grid_med=grid_med,
            grid_p90=grid_p90,
        )

    def _compat_stats(
        self,
        obs_pairs: Sequence[tuple[float, float, float, float]],
        carried: Sequence[tuple[float, float, float, float]],
    ) -> tuple[int, int]:
        if not carried:
            return 0, 0
        cmap: dict[tuple[float, float], tuple[float, float]] = {}
        for u, v, px, py in carried:
            cmap[(round(u, 2), round(v, 2))] = (px, py)
        comp = 0
        conflict = 0
        for u, v, px, py in obs_pairs:
            key = (round(u, 2), round(v, 2))
            if key in cmap:
                qx, qy = cmap[key]
                comp += 1
                if math.hypot(px - qx, py - qy) > 4.0:
                    conflict += 1
        return comp, conflict

    def _finish_state(
        self,
        H: np.ndarray,
        pairs: list[tuple[float, float, float, float]],
        used_n: int,
        index: int,
        uv: np.ndarray,
        source: str,
        trusted: bool = False,
    ) -> ph.PitchHomography | None:
        obj = _make_pitch_homography(H, pairs, used_n)
        if obj is None:
            return None
        self.H = np.array(H, dtype=np.float64, copy=True)
        self.pairs = list(pairs)
        self.last_index = index
        self._remember_reference(H, index)
        self._remember_raw(index, uv)
        if trusted:
            self.last_trusted_index = index
            self.unanchored = 0
        elif source == "temporal" and used_n >= 3:
            self.unanchored = 0
        self.last_source = source
        return obj

    def _backfill_leading(
        self,
        first_index: int,
        first_H: np.ndarray,
        first_pairs: list[tuple[float, float, float, float]],
        first_uv: np.ndarray,
    ) -> None:
        if self._has_seeded or not self._leading:
            self._leading.clear()
            return
        self._has_seeded = True
        next_index = first_index
        next_H = np.array(first_H, dtype=np.float64, copy=True)
        next_uv = np.asarray(first_uv, dtype=np.float64)
        count = 0
        for entry in reversed(self._leading):
            if count >= self.max_backfill_steps:
                break
            j = int(entry["index"])
            if j >= next_index:
                continue
            gap = next_index - j
            if gap <= 0 or gap > self.max_backfill_steps:
                break
            if (first_index - j) / self.fps > MAX_BACKFILL_SECONDS + 1e-9:
                break
            if not _main_camera_ok(entry["probes"]):
                break
            M = _estimate_motion(entry["uv"], next_uv, gap)
            if M is None:
                break
            Hj = _norm_h(next_H @ M)
            if Hj is None:
                break
            if not _valid_geometry(Hj, entry["uv"], entry["probes"]):
                break
            pairs_j = _canonical_matches(Hj, entry["uv"])
            if len(pairs_j) < 4:
                break
            obj = _make_pitch_homography(Hj, pairs_j, len(pairs_j))
            if obj is None:
                break
            self._backfilled[j] = obj
            count += 1
            next_index = j
            next_H = Hj
            next_uv = entry["uv"]
        self._leading.clear()

    def update(
        self,
        index: int,
        *,
        keypoints: Any,
        probes: Sequence[tuple[float, float]],
        player_pairs: Sequence[tuple[float, float, float, float]] | None = None,
        keypoint_points: Sequence[tuple[str, float, float]] | None = None,
    ) -> ph.PitchHomography | None:
        probes = list(probes or [])
        if keypoint_points is None:
            points = ph.keypoint_image_points(keypoints)
        else:
            points = list(keypoint_points)
        pairs_all = ph._correspondences_from_points(points)
        uv = _pairs_uv(pairs_all)
        has_uv = len(uv) > 0
        self.last_source = "no_state"

        if probes and len(probes) < MIN_MAIN_PROBES:
            if not self._has_seeded:
                self._leading.clear()
            self._drop()
            self._reference_H = None
            self._reference_index = None
            self.last_source = "non_main"
            return None

        if not self._has_seeded and len(self._leading) < self.max_backfill_steps + 2:
            self._leading.append(
                {
                    "index": index,
                    "uv": np.array(uv, dtype=np.float64, copy=True),
                    "probes": list(probes),
                }
            )

        prev_uv: np.ndarray | None = None
        if (
            self.prev_index is not None
            and self.prev_raw is not None
            and len(self.prev_raw) > 0
            and 1 <= index - self.prev_index <= 4
        ):
            prev_uv = self.prev_raw
        Hprev = self.H
        Hpred: np.ndarray | None = None
        M: np.ndarray | None = None
        motion_failed = False
        if Hprev is not None and prev_uv is not None and has_uv:
            gap = max(1, index - int(self.prev_index or index))
            M = _estimate_motion(prev_uv, uv, gap)
            if M is not None:
                Minv = _inv_normalized(M)
                if Minv is not None:
                    Hp = _norm_h(Hprev @ Minv)
                    if Hp is not None and _valid_geometry(Hp, uv, probes):
                        Hpred = Hp
                if Hpred is None:
                    motion_failed = True
            elif len(prev_uv) >= 2 and len(uv) >= 2:
                motion_failed = True

        obsq = self._keypoint_observation(keypoints, probes, uv, pairs_all=pairs_all)
        trusted = (
            obsq is not None
            and obsq.med <= OBS_MED_MAX_M
            and obsq.p90 <= OBS_P90_MAX_M
            and len(obsq.pairs) >= MIN_OBS_PAIRS
            and obsq.support_ratio >= MIN_OBS_SUPPORT_RATIO
            and obsq.grid_p90 <= MAX_TRUSTED_GRID_P90_M
        )
        stale = (
            Hprev is not None
            and self.last_trusted_index is not None
            and (index - self.last_trusted_index) > self.max_trusted_age_steps
        )
        if stale and not trusted:
            self._drop()
            self._remember_raw(index, uv)
            self.last_source = "drop_stale"
            return None

        if Hprev is not None and Hpred is None:
            gap = (index - self.last_index) if self.last_index is not None else 999
            if motion_failed:
                if trusted and obsq is not None:
                    Hpred = np.array(Hprev, dtype=np.float64, copy=True)
                else:
                    cont = _containment(Hprev, probes, 3.0) if len(probes) >= 4 else None
                    if cont is not None and cont < 0.35:
                        self._drop(cooldown_steps=2)
                        self._remember_raw(index, uv)
                        self.last_source = "cut_contain"
                        return None
                    Hpred = np.array(Hprev, dtype=np.float64, copy=True)
            else:
                cont = _containment(Hprev, probes, 3.0) if len(probes) >= 4 else None
                if cont is not None and cont < 0.35:
                    self._drop()
                    self.last_source = "hold_contain"
                    return None
                if gap <= self.max_hold_steps:
                    Hpred = np.array(Hprev, dtype=np.float64, copy=True)
                else:
                    self._drop()
                    self._remember_raw(index, uv)
                    self.last_source = "nomotion_expired"
                    return None

        if Hpred is not None and len(probes) >= 4:
            cont = _containment(Hpred, probes, 3.0)
            if cont is not None and cont < 0.5:
                self._drop()
                self._remember_raw(index, uv)
                self.last_source = "pred_contain"
                return None

        if Hpred is not None and self.H is not None:
            pred_pairs: list[tuple[float, float, float, float]] = []
            if has_uv:
                pred_matches = _canonical_matches(Hpred, uv)
                pred_pairs = list(pred_matches)
            carried = _carry_pairs(self.pairs, self.H, uv, M)
            obs_strong = (
                obsq is not None and len(obsq.pairs) >= 8 and obsq.med <= 1.5 and obsq.p90 <= 10.0
            )
            comp, conflict = self._compat_stats(obsq.pairs, carried) if obsq is not None else (0, 0)
            conflict_veto = (not obs_strong) and comp >= 2 and conflict >= 1
            if (
                trusted
                and obsq is not None
                and not conflict_veto
                and not self._reference_ok(obsq.H, index, obsq.pairs)
            ):
                self._drop(cooldown_steps=2)
                self.last_source = "cut_obs"
                return None
            if trusted and obsq is not None and not conflict_veto:
                alpha = _trusted_blend_alpha(obsq)
                blended = _blend_observation(obsq, Hpred, alpha, probes)
                if blended is not None:
                    Hf, used = blended
                    obj = self._finish_state(
                        Hf,
                        used,
                        len(used),
                        index,
                        uv,
                        "obs",
                        trusted=True,
                    )
                    if obj is not None:
                        return obj

            if stale:
                self._drop()
                self._remember_raw(index, uv)
                self.last_source = "drop_stale"
                return None

            merged: list[tuple[float, float, float, float]] = []
            seen: set[tuple[float, float]] = set()
            for p in list(carried) + list(pred_pairs):
                key = (round(p[0], 2), round(p[1], 2))
                if key not in seen:
                    seen.add(key)
                    merged.append(p)
            if len(merged) >= 3:
                fused = _fuse_pairs(
                    merged,
                    Hpred,
                    lam=0.12,
                    max_grid_med=3.0,
                    max_grid_p90=8.0,
                )
                if fused is not None:
                    Hf, used = fused
                    obj = self._finish_state(
                        Hf, used, len(used), index, uv, "temporal", trusted=False
                    )
                    if obj is not None:
                        return obj

            if player_pairs and trusted is False:
                ref_pts = probes if probes else [(float(u), float(v)) for u, v in uv]
                player_fit = _fit_player_observation(player_pairs)
                if player_fit is not None:
                    Hplayer, player_inliers = player_fit
                    if _valid_geometry(Hplayer, player_inliers, probes):
                        dm, dp = _drift(Hplayer, Hpred, ref_pts)
                        if dm <= PLAYER_DRIFT_MED_MAX and dp <= PLAYER_DRIFT_P90_MAX:
                            keep_pairs = pred_pairs if len(pred_pairs) >= 3 else (self.pairs or [])
                            obj = _make_pitch_homography(
                                Hplayer, player_inliers, len(player_inliers)
                            )
                            if obj is not None and keep_pairs:
                                self.H = np.array(Hplayer, dtype=np.float64, copy=True)
                                self.pairs = list(keep_pairs)
                                self.last_index = index
                                self._remember_reference(Hplayer, index)
                                self._remember_raw(index, uv)
                                self.last_source = "player"
                                return obj

            next_unanchored = self.unanchored + (1 if len(merged) < 2 else 0)
            if next_unanchored > MAX_UNANCHORED_STEPS:
                self._drop()
                self._remember_raw(index, uv)
                self.last_source = "drop_unanchored"
                return None

            if M is not None and has_uv:
                sup = merged if len(merged) >= 2 else (self.pairs or [])
                if not sup:
                    sup = pred_pairs
                obj = _make_pitch_homography(Hpred, sup, max(1, len(sup)))
                if obj is not None:
                    self.unanchored = next_unanchored
                    self.H = np.array(Hpred, dtype=np.float64, copy=True)
                    if sup:
                        self.pairs = list(sup)
                    self.last_index = index
                    self._remember_reference(Hpred, index)
                    self._remember_raw(index, uv)
                    self.last_source = "pred"
                    return obj

            gap = (index - self.last_index) if self.last_index is not None else 999
            if gap <= self.max_hold_steps:
                hold_pairs = pred_pairs if len(pred_pairs) >= 3 else (self.pairs or [])
                obj = _make_pitch_homography(Hpred, hold_pairs, len(hold_pairs))
                if obj is not None:
                    if len(pred_pairs) >= 3:
                        self.pairs = list(pred_pairs)
                    self.unanchored = next_unanchored
                    self._remember_raw(index, uv)
                    self.last_source = "hold"
                    return obj
            self._drop()
            self._remember_raw(index, uv)
            self.last_source = "drop_nomatch"
            return None

        if self.cooldown > 0:
            self.cooldown -= 1
            if trusted and obsq is not None and self._reference_ok(obsq.H, index, obsq.pairs):
                if self.pending_seed is None:
                    self.pending_seed = (obsq.H.copy(), list(obsq.pairs))
                else:
                    dm, dp = _drift(obsq.H, self.pending_seed[0], probes)
                    if dm <= 2.0 and dp <= 5.0:
                        self.pending_seed = (obsq.H.copy(), list(obsq.pairs))
            else:
                self.pending_seed = None
            self._remember_raw(index, uv)
            self.last_source = "cooldown"
            return None
        can_seed = (
            trusted
            and obsq is not None
            and len(obsq.pairs) >= MIN_SEED_PAIRS
            and obsq.support_ratio >= MIN_SEED_SUPPORT_RATIO
            and obsq.grid_p90 <= MAX_SEED_GRID_P90_M
            and len(uv) >= MIN_SEED_KEYPOINTS
            and _valid_geometry(obsq.H, uv, probes)
        )
        if can_seed and obsq is not None and not self._reference_ok(obsq.H, index, obsq.pairs):
            self.pending_seed = None
            self._remember_raw(index, uv)
            self.last_source = "cut_reject"
            return None
        seed_H: np.ndarray | None = None
        seed_pairs: list[tuple[float, float, float, float]] = []
        if can_seed and obsq is not None:
            seed_H = obsq.H
            seed_pairs = list(obsq.pairs)
        consistent_with_pending = True
        if can_seed and self.pending_seed is not None and seed_H is not None:
            dm, dp = _drift(seed_H, self.pending_seed[0], probes)
            consistent_with_pending = dm <= 2.0 and dp <= 5.0
        if can_seed and seed_H is not None and consistent_with_pending:
            obj = self._finish_state(
                seed_H,
                seed_pairs,
                len(seed_pairs),
                index,
                uv,
                "seed",
                trusted=True,
            )
            if obj is not None:
                self.pending_seed = None
                self.cooldown = 0
                self._backfill_leading(index, seed_H, seed_pairs, uv)
                return obj
        if can_seed and seed_H is not None and not consistent_with_pending:
            self.pending_seed = (seed_H.copy(), list(seed_pairs))
        self._remember_raw(index, uv)
        self.last_source = "no_state"
        return None
