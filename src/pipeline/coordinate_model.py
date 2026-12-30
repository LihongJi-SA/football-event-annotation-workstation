import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import cv2
import numpy as np
from tqdm import tqdm

from .detection.device import get_device
from .detection.keypoint_tracker import MOTION_SCALE, KeypointTracker
from .detection.object_detector import ObjectDetector
from .geometry import pitch_calibration as pc
from .geometry.homography import (
    MAX_HOMOGRAPHY_DRIFT,
    MAX_HOMOGRAPHY_DRIFT_P90,
    MIN_CARRIED_CONTAINMENT,
    MIN_CONTAINMENT_PROBES,
    MIN_FRESH_CONTAINMENT,
    MIN_USABLE_CONTAINMENT,
    homography_is_plausible,
    homography_is_unmirrored,
    pitch_boundaries,
    pitch_containment,
    world_drift,
)
from .geometry.pitch_layout import (
    GROUND_TRUTH_POINTS,
    NOT_ON_PLANE,
    PITCH_HEIGHT,
    PITCH_POINTS_TO_INTERSECTION,
    PITCH_WIDTH,
)

MAX_PREDICTION_AGE_SECONDS = 1.0
MAX_HOLD_SECONDS = 0.27
MAX_POOL_SECONDS = 2.5


class CoordinateModel:
    def __init__(self, keypoint_conf: float = 0.3, detector_conf: float = 0.35, tracking: bool = True):
        device = get_device()
        self.device = device
        print(f"Using {self.device} for inference")
        self.objects = ObjectDetector(device, detector_conf=detector_conf, tracking=tracking)
        self.keypoints = KeypointTracker(device, keypoint_conf=keypoint_conf)

    def reset_tracker(self):
        self.objects.reset_tracker()

    @staticmethod
    def _normalize_h(H):
        if H is None or not np.isfinite(H).all():
            return None
        scale = float(np.max(np.abs(H)))
        if scale <= 1e-12:
            return None
        return np.asarray(H, dtype=np.float64) / scale

    @staticmethod
    def _invert_h(H):
        if H is None:
            return None
        try:
            inverse = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None
        return CoordinateModel._normalize_h(inverse)

    @staticmethod
    def _project_points(H, points):
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        q = pts @ H[:, :2].T + H[:, 2]
        den = q[:, 2]
        out = np.full((len(pts), 2), np.nan, dtype=np.float64)
        valid = np.abs(den) > 1e-12
        out[valid] = q[valid, :2] / den[valid, None]
        return out

    @staticmethod
    def _pixel_homography_valid(H, probes):
        if H is None or not np.isfinite(H).all():
            return False
        if probes:
            if not homography_is_plausible(H, probes, probes):
                return False
            if len(probes) >= 3 and not homography_is_unmirrored(H, probes):
                return False
            containment = pitch_containment(H, probes)
            if containment is not None and containment < MIN_USABLE_CONTAINMENT:
                return False
        return True

    @staticmethod
    def _prediction_valid(H, probes):
        if H is None or not np.isfinite(H).all():
            return False
        if probes:
            if not homography_is_plausible(H, probes, probes):
                return False
            containment = pitch_containment(H, probes)
            if containment is not None and containment < 0.5:
                return False
        return True

    @staticmethod
    def _build_indiv(objects, homography):
        indiv = {}
        for class_name, class_dict in objects.items():
            result = {}
            for obj_id, obj_dict in class_dict.items():
                bottom_center = obj_dict["Bottom_center"]
                bbox_coords = np.array(obj_dict["BBox"], dtype=np.uint16).tolist()
                conf = obj_dict["Confidence"]
                transformed = None
                if homography is not None:
                    projected = CoordinateModel._project_points(
                        homography, [[bottom_center[0], bottom_center[1]]]
                    )[0]
                    tx, ty = float(projected[0]), float(projected[1])
                    if (
                        np.isfinite(tx)
                        and np.isfinite(ty)
                        and 0.0 <= tx <= PITCH_WIDTH
                        and 0.0 <= ty <= PITCH_HEIGHT
                    ):
                        transformed = [tx, float(PITCH_HEIGHT - ty)]
                if transformed is None:
                    result[int(obj_id)] = {
                        "BBox": bbox_coords,
                        "Confidence": conf,
                        "Transformed_Coordinates": None,
                        "Image_Bottom_center": bottom_center,
                    }
                else:
                    result[int(obj_id)] = {
                        "BBox": bbox_coords,
                        "Confidence": conf,
                        "Transformed_Coordinates": transformed,
                    }
            indiv[class_name] = result
        return indiv

    @staticmethod
    def _homography_json(homography):
        if homography is None:
            return None
        app = pc.make_app_homography(homography)
        if app is None:
            return None
        values = [float(v) for v in app.reshape(-1)]
        if not all(np.isfinite(v) for v in values):
            return None
        return values

    @staticmethod
    def _keypoints_json(detections):
        output = {}
        for label, value in detections.items():
            if len(value) < 2:
                continue
            u, v = float(value[0]), float(value[1])
            if np.isfinite(u) and np.isfinite(v):
                output[label] = [round(u, 2), round(v, 2)]
        return output

    @staticmethod
    def _warp_keypoints(keypoints, S):
        if not keypoints or S is None:
            return {}
        labels = list(keypoints.keys())
        points = [keypoints[label] for label in labels]
        warped = pc.apply_pixel_homography(S, points)
        output = {}
        for label, point in zip(labels, warped):
            if np.isfinite(point).all():
                output[label] = [round(float(point[0]), 2), round(float(point[1]), 2)]
        return output

    @staticmethod
    def _collect_person_data(objects):
        probes = []
        boxes = []
        for class_name in ("Player", "Goalkeeper"):
            for obj in objects.get(class_name, {}).values():
                bottom = obj["Bottom_center"]
                probes.append((float(bottom[0]), float(bottom[1])))
                boxes.append(tuple(float(v) for v in obj["BBox"]))
        return probes, boxes

    @staticmethod
    def _filter_pool(pool, homography, image_shape, residual_px=8.0):
        if homography is None or not pool:
            return pool
        P = CoordinateModel._invert_h(homography)
        if P is None:
            return pool
        kept = []
        for item in pool:
            point = pc.keypoint_world(item["label"])
            if point is None:
                continue
            projected = CoordinateModel._project_points(P, [point])[0]
            if not np.isfinite(projected).all():
                continue
            residual = float(
                np.hypot(projected[0] - item["u"], projected[1] - item["v"])
            )
            if residual <= residual_px:
                kept.append(item)
        return kept

    @staticmethod
    def _observation_points(pool):
        points = []
        for item in pool:
            points.append((item["label"], item["u"], item["v"], item["score"]))
        return points

    def _line_scores(self, frame, homographies, boxes):
        response = pc.line_response(frame)
        grass = pc.field_mask(frame)
        padded = []
        for x1, y1, x2, y2 in boxes or ():
            padded.append((x1 - 3.0, y1 - 3.0, x2 + 3.0, y2 + 3.0))
        scores = {}
        for key, homography in homographies.items():
            if homography is None:
                scores[key] = None
                continue
            P = self._invert_h(homography)
            if P is None:
                scores[key] = None
                continue
            scores[key] = pc.line_support_score(
                P, frame.shape, response, boxes=padded, grass_mask=grass
            )
        return scores

    def _line_validation(self, frame, homography, boxes):
        if homography is None:
            return None
        return self._line_scores(frame, {"value": homography}, boxes).get("value")

    @staticmethod
    def _seed_quality(observation, line_score):
        if observation is None:
            return None
        if observation["inlier_count"] < pc.SEED_MIN_INLIERS:
            return None
        if observation["pixel_rms"] > pc.SEED_MAX_PIXEL_RMS:
            return None
        uncertainty = observation.get("uncertainty")
        if uncertainty is None:
            return None
        line_available = (
            line_score is not None and line_score["visible"] >= pc.MIN_LINE_SAMPLES
        )
        if line_available:
            if line_score["mean"] < pc.MODERATE_LINE_MEAN:
                return None
            if line_score["fraction"] < pc.MODERATE_LINE_FRACTION:
                return None
            if (
                line_score["mean"] >= pc.STRONG_LINE_MEAN
                and line_score["fraction"] >= pc.STRONG_LINE_FRACTION
                and observation["inlier_count"] >= pc.STRONG_MIN_INLIERS
                and observation["pixel_rms"] <= pc.STRONG_MAX_PIXEL_RMS
                and uncertainty[0] <= pc.STRONG_MAX_UNCERTAINTY_MED
                and uncertainty[1] <= pc.STRONG_MAX_UNCERTAINTY_P90
            ):
                return "strong"
            if (
                observation["inlier_count"] >= 6
                and observation["pixel_rms"] <= pc.SEED_MAX_PIXEL_RMS
                and uncertainty[0] <= pc.SEED_MAX_UNCERTAINTY_MED
                and uncertainty[1] <= pc.SEED_MAX_UNCERTAINTY_P90
            ):
                return "ok"
            return None
        if (
            observation["inlier_count"] >= 6
            and observation["pixel_rms"] <= 2.5
            and uncertainty[0] <= pc.SEED_MAX_UNCERTAINTY_MED
            and uncertainty[1] <= 5.0
        ):
            return "ok"
        return None

    def get_coordinates(
        self,
        frames: np.ndarray,
        fps: int,
        num_homography: int = 1,
        num_keypoint_detection: int = 1,
        verbose: bool = True,
        calibration: bool = False,
        tracking: bool = True,
        initial_homography: np.ndarray | None = None,
    ) -> dict:
        keypoint_interval = max(1, int(fps / max(1, num_keypoint_detection)))
        details = self.keypoints.precompute_keypoint_details(frames, keypoint_interval)
        max_hold_steps = max(1, int(round(MAX_HOLD_SECONDS * fps)))
        max_pool_age = max(1, int(round(MAX_POOL_SECONDS * fps)))
        res = {}
        frame_info = {}
        frame_motion = [None] * len(frames)
        homography = self._normalize_h(initial_homography) if initial_homography is not None else None
        pool = []
        pending_seed = None
        hold_steps = 0
        prev_gray_half = None
        prev_boxes = None
        prev_probes = None
        display_keypoints = {}
        total_frames = len(frames)
        iterator = (
            tqdm(enumerate(frames), desc="Processing Frames", total=total_frames)
            if verbose
            else enumerate(frames)
        )
        for i, frame in iterator:
            height, width = frame.shape[:2]
            objects = self.objects.detect_objects(frame, tracking)
            probes, boxes = self._collect_person_data(objects)
            main_camera = len(probes) >= pc.MIN_MAIN_PROBES
            gray_half = pc.prepare_gray_half(frame, scale=0.5)
            frame_info[i] = {"objects": objects, "probes": probes, "boxes": boxes}
            cut = (
                prev_gray_half is not None
                and pc.frame_mean_diff(prev_gray_half, gray_half) > pc.CUT_MEAN_DIFF
            )
            if cut:
                homography = None
                pool = []
                pending_seed = None
                hold_steps = 0
                display_keypoints = {}
            S = None
            if (
                not cut
                and prev_gray_half is not None
                and prev_boxes is not None
                and prev_probes is not None
                and len(prev_probes) >= pc.MIN_MAIN_PROBES
                and main_camera
            ):
                mask = pc.build_ground_mask(prev_gray_half.shape, prev_boxes, scale=0.5)
                S, _info = pc.estimate_pitch_motion(
                    prev_gray_half, gray_half, mask, scale=0.5
                )
                if S is None:
                    mask = pc.build_ground_mask(
                        prev_gray_half.shape, prev_boxes, scale=0.5, expand=1.7
                    )
                    S, _info = pc.estimate_pitch_motion(
                        prev_gray_half, gray_half, mask, scale=0.5, max_corners=1800
                    )
            frame_motion[i] = S
            if not main_camera:
                homography = None
                pool = []
                pending_seed = None
                hold_steps = 0
                display_keypoints = {}
                indiv = self._build_indiv(objects, None)
                res[i] = {
                    "Coordinates": indiv,
                    "Time": f"{i // fps // 60:02d}:{i // fps % 60:02d}",
                    "Keypoints": {},
                    "Boundaries": [None, None, None, None],
                    "Homography": None,
                }
                prev_gray_half = gray_half
                prev_boxes = boxes
                prev_probes = probes
                continue

            if S is not None:
                warped = []
                for item in pool:
                    if i - item["frame"] > max_pool_age:
                        continue
                    p = pc.apply_pixel_homography(S, [[item["u"], item["v"]]])[0]
                    if np.isfinite(p).all():
                        item = dict(item)
                        item["u"] = float(p[0])
                        item["v"] = float(p[1])
                        warped.append(item)
                pool = warped
            else:
                pool = []

            if i == 0 and initial_homography is not None and homography is not None:
                score = self._line_validation(frame, homography, boxes)
                if (
                    score is not None
                    and score["visible"] >= pc.MIN_LINE_SAMPLES
                    and (score["mean"] < 0.03 or score["fraction"] < 0.30)
                ):
                    homography = None
            H_pred = None
            motion_ok = False
            if S is not None and homography is not None:
                S_inv = self._invert_h(S)
                if S_inv is not None:
                    candidate = self._normalize_h(homography @ S_inv)
                    if candidate is not None and self._prediction_valid(candidate, probes):
                        H_pred = candidate
                        motion_ok = True

            if i % keypoint_interval == 0 or cut:
                detections = details.get(i)
                if detections is None and cut:
                    detections = self.keypoints.detect_keypoint_details(frame)
                detections = detections or {}
                if detections:
                    for label, value in detections.items():
                        if pc.keypoint_world(label) is None:
                            continue
                        score = float(value[2]) if len(value) >= 3 else 1.0
                        if score < pc.POOL_MIN_SCORE:
                            continue
                        pool.append(
                            {
                                "label": label,
                                "u": float(value[0]),
                                "v": float(value[1]),
                                "score": score,
                                "frame": i,
                            }
                        )
                pool = [item for item in pool if i - item["frame"] <= max_pool_age]
                observation = None
                if len(pool) >= 4:
                    observation = pc.fit_homography_observation(
                        self._observation_points(pool), frame.shape, probes
                    )
                accepted = False
                if observation is not None:
                    H_obs = observation["H"]
                    if H_pred is not None:
                        drift_median, drift_p90 = pc.drift_between(H_obs, H_pred, probes)
                        obs_unc = observation.get("uncertainty")
                        obs_ok = (
                            obs_unc is not None
                            and obs_unc[0] <= pc.UPDATE_MAX_UNCERTAINTY_MED
                            and obs_unc[1] <= pc.UPDATE_MAX_UNCERTAINTY_P90
                            and observation["pixel_rms"] <= pc.UPDATE_MAX_PIXEL_RMS
                        )
                        within_gate = (
                            drift_median <= pc.DRIFT_MEDIAN_MAX_M
                            and drift_p90 <= pc.DRIFT_P90_MAX_M
                        )
                        within_reanchor = (
                            drift_median <= pc.REANCHOR_MEDIAN_MAX_M
                            and drift_p90 <= pc.REANCHOR_P90_MAX_M
                        )
                        line_scores = {}
                        if (within_gate and obs_ok) or (not within_gate and within_reanchor):
                            line_scores = self._line_scores(
                                frame, {"obs": H_obs, "pred": H_pred}, boxes
                            )
                        line_score = line_scores.get("obs")
                        if within_gate:
                            if obs_ok:
                                pred_line = line_scores.get("pred")
                                accept_obs = True
                                if line_score is not None and pred_line is not None:
                                    accept_obs = (
                                        line_score["mean"]
                                        >= pred_line["mean"] - pc.UPDATE_LINE_MARGIN
                                        and line_score["fraction"]
                                        >= pred_line["fraction"] - 0.08
                                    )
                                if accept_obs:
                                    homography = H_obs
                                    hold_steps = 0
                                    pool = self._filter_pool(pool, homography, frame.shape)
                                    accepted = True
                        elif within_reanchor:
                            quality = self._seed_quality(observation, line_score)
                            reanchor_line_ok = False
                            if (
                                line_score is not None
                                and line_score["visible"] >= pc.MIN_LINE_SAMPLES
                                and line_score["mean"] >= pc.REANCHOR_LINE_MEAN
                                and line_score["fraction"] >= pc.REANCHOR_LINE_FRACTION
                            ):
                                reanchor_line_ok = True
                            relaxed_ok = (
                                reanchor_line_ok
                                and observation["inlier_count"] >= pc.REANCHOR_MIN_INLIERS
                                and observation["pixel_rms"] <= pc.REANCHOR_MAX_PIXEL_RMS
                                and obs_unc is not None
                                and obs_unc[0] <= pc.REANCHOR_MAX_UNCERTAINTY_MED
                                and obs_unc[1] <= pc.REANCHOR_MAX_UNCERTAINTY_P90
                            )
                            line_dominant = False
                            pred_line = line_scores.get("pred")
                            if (
                                reanchor_line_ok
                                and line_score is not None
                                and observation["inlier_count"] >= pc.REANCHOR_MIN_INLIERS
                                and observation["pixel_rms"] <= pc.REANCHOR_MAX_PIXEL_RMS
                                and obs_unc is not None
                                and obs_unc[0] <= 12.0
                                and obs_unc[1] <= 25.0
                                and pred_line is not None
                                and pred_line["visible"] >= pc.MIN_LINE_SAMPLES
                            ):
                                if (
                                    line_score["mean"] >= pred_line["mean"] + 0.015
                                    and line_score["fraction"] >= pred_line["fraction"] + 0.05
                                ):
                                    line_dominant = True
                            pred_better = False
                            if relaxed_ok or quality == "strong" or line_dominant:
                                if (
                                    pred_line is not None
                                    and line_score is not None
                                    and pred_line["visible"] >= pc.MIN_LINE_SAMPLES
                                    and pred_line["mean"] > line_score["mean"] + 0.01
                                ):
                                    pred_better = True
                            if (quality == "strong" or relaxed_ok or line_dominant) and not pred_better:
                                homography = H_obs
                                hold_steps = 0
                                pool = self._filter_pool(pool, homography, frame.shape)
                                accepted = True
                    else:
                        line_score = self._line_validation(frame, H_obs, boxes)
                        quality = self._seed_quality(observation, line_score)
                        if quality is not None:
                            if quality == "strong":
                                consistent = True
                            elif pending_seed is not None:
                                pending_median, pending_p90 = pc.drift_between(
                                    H_obs, pending_seed, probes
                                )
                                consistent = (
                                    pending_median <= 2.0 and pending_p90 <= 5.0
                                )
                            else:
                                consistent = False
                            if consistent:
                                homography = H_obs
                                pending_seed = None
                                hold_steps = 0
                                pool = self._filter_pool(pool, homography, frame.shape)
                                accepted = True
                            else:
                                pending_seed = H_obs.copy()
                        else:
                            pending_seed = None
                if not accepted:
                    if H_pred is not None:
                        homography = H_pred
                        hold_steps = 0
                    elif homography is not None and S is None:
                        if hold_steps < max_hold_steps and self._prediction_valid(homography, probes):
                            hold_steps += 1
                        else:
                            homography = None
                            pending_seed = None
                            hold_steps = 0
                    elif homography is not None and S is not None and H_pred is None:
                        if hold_steps < max_hold_steps and self._prediction_valid(homography, probes):
                            hold_steps += 1
                        else:
                            homography = None
                            pending_seed = None
                            hold_steps = 0
                    else:
                        hold_steps = 0
                det_keypoints = {}
                for label, value in detections.items():
                    if pc.keypoint_world(label) is None:
                        continue
                    det_keypoints[label] = [float(value[0]), float(value[1])]
                display_keypoints = self._keypoints_json(det_keypoints)
            else:
                if homography is not None:
                    if S is not None and H_pred is not None:
                        homography = H_pred
                        hold_steps = 0
                    elif S is None:
                        if hold_steps < max_hold_steps and self._prediction_valid(homography, probes):
                            hold_steps += 1
                        else:
                            homography = None
                            pending_seed = None
                            hold_steps = 0
                    elif H_pred is None:
                        if hold_steps < max_hold_steps and self._prediction_valid(homography, probes):
                            hold_steps += 1
                        else:
                            homography = None
                            pending_seed = None
                            hold_steps = 0
                if display_keypoints:
                    if S is not None:
                        display_keypoints = self._warp_keypoints(display_keypoints, S)
                    else:
                        display_keypoints = {}

            if homography is not None:
                if not self._pixel_homography_valid(homography, probes):
                    homography = None
                    pending_seed = None
                    hold_steps = 0

            if homography is not None:
                indiv = self._build_indiv(objects, homography)
                boundaries = pitch_boundaries(homography, width, height)
                homography_json = self._homography_json(homography)
                keypoints_json = display_keypoints
            else:
                indiv = self._build_indiv(objects, None)
                boundaries = [None, None, None, None]
                homography_json = None
                keypoints_json = display_keypoints
            res[i] = {
                "Coordinates": indiv,
                "Time": f"{i // fps // 60:02d}:{i // fps % 60:02d}",
                "Keypoints": keypoints_json,
                "Boundaries": boundaries,
                "Homography": homography_json,
            }
            prev_gray_half = gray_half
            prev_boxes = boxes
            prev_probes = probes

        self._backfill_leading(
            res,
            frame_info,
            frame_motion,
            details,
            keypoint_interval,
            frames,
            fps,
        )
        return res

    def _backfill_leading(
        self, res, frame_info, frame_motion, details, keypoint_interval, frames, fps
    ):
        first_valid = None
        for index in sorted(res):
            if res[index].get("Homography") is not None:
                first_valid = index
                break
        if first_valid is None or first_valid == 0:
            return
        homography = None
        values = res[first_valid]["Homography"]
        if values is None:
            return
        app_matrix = np.asarray(values, dtype=np.float64).reshape(3, 3)
        flip_inv = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, PITCH_HEIGHT], [0.0, 0.0, 1.0]])
        homography = self._normalize_h(flip_inv @ app_matrix)
        if homography is None:
            return
        max_backfill = max(1, int(round(pc.MAX_BACKFILL_SECONDS * fps)))
        for index in range(first_valid - 1, -1, -1):
            if first_valid - index > max_backfill:
                break
            S = frame_motion[index + 1] if index + 1 < len(frame_motion) else None
            if S is None:
                break
            info = frame_info.get(index)
            if info is None or len(info["probes"]) < pc.MIN_MAIN_PROBES:
                break
            candidate = self._normalize_h(homography @ S)
            if candidate is None:
                break
            if not self._prediction_valid(candidate, info["probes"]):
                break
            distance = first_valid - index
            if distance <= 1 or distance % 15 == 0:
                score = self._line_validation(frames[index], candidate, info["boxes"])
                if (
                    score is not None
                    and score["visible"] >= pc.MIN_LINE_SAMPLES
                    and (score["mean"] < 0.03 or score["fraction"] < 0.30)
                ):
                    break
            homography = candidate
            height, width = frames[index].shape[:2]
            objects = info["objects"]
            detections = details.get(index, {})
            keypoints = self._keypoints_json(
                {
                    label: [float(value[0]), float(value[1])]
                    for label, value in detections.items()
                    if pc.keypoint_world(label) is not None
                }
            )
            res[index] = {
                "Coordinates": self._build_indiv(objects, homography),
                "Time": res[index]["Time"],
                "Keypoints": keypoints,
                "Boundaries": pitch_boundaries(homography, width, height),
                "Homography": self._homography_json(homography),
            }

