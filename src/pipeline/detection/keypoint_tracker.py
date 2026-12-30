from collections import Counter

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2

from ..geometry.homography import homography_is_plausible, homography_is_unmirrored
from ..geometry.pitch_layout import (
    GROUND_TRUTH_POINTS,
    INTERSECTION_TO_PITCH_POINTS,
    LR_SIDES_MAPPING,
    NOT_ON_PLANE,
    PITCH_POINTS_TO_INTERSECTION,
)
from ..paths import WEIGHTS_DIR
from .keypoint_model import KeypointModel

BATCH = 4
MOTION_SCALE = 4
MOTION_FEATURES = 800
MIN_MOTION_MATCHES = 10
MAX_MOTION_MATCHES = 400
MOTION_RANSAC_THRESHOLD = 3.0
MIN_MOTION_INLIER_RATIO = 0.4
MOTION_SCALE_UP = np.diag([MOTION_SCALE, MOTION_SCALE, 1.0])
MOTION_SCALE_DOWN = np.diag([1.0 / MOTION_SCALE, 1.0 / MOTION_SCALE, 1.0])
FALLBACK_VIEW_TOP = 0.4
FALLBACK_MIN_ON_PLANE = 4
FALLBACK_KEYPOINT_CONF = 0.25
FULL_VIEW_CONF = 0.22
EXTRA_VIEW_CONF = 0.20
MULTIVIEW_MIN_ON_PLANE = 5
MULTIVIEW_MIN_SPREAD_M = 12.0
SATURATION_BOOST = 1.6


class KeypointTracker:
    def __init__(
        self,
        device,
        keypoint_conf: float = 0.3,
        fallback_keypoint_conf: float = FALLBACK_KEYPOINT_CONF,
    ):
        self.keypoint_conf = keypoint_conf
        self.fallback_keypoint_conf = fallback_keypoint_conf
        self.keypoint_model = KeypointModel(57).to(device)
        self.keypoint_model.load_state_dict(torch.load(str(WEIGHTS_DIR / "keypoints_main.pth")))
        self.keypoint_model.eval()
        self.transforms = A.Compose(
            [A.Resize(540, 960), A.Normalize(), ToTensorV2()],
        )
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )
        self.motion_detector = cv2.ORB_create(MOTION_FEATURES)
        self.motion_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def detect_motion_features(self, small_gray):
        return self.motion_detector.detectAndCompute(small_gray, None)

    def estimate_camera_step(self, previous_keypoints, previous_descriptors, keypoints, descriptors):
        if previous_descriptors is None or descriptors is None:
            return None
        matches = self.motion_matcher.match(previous_descriptors, descriptors)
        if len(matches) < MIN_MOTION_MATCHES:
            return None
        matches = sorted(matches, key=lambda match: match.distance)[:MAX_MOTION_MATCHES]
        previous_points = np.float32([previous_keypoints[match.queryIdx].pt for match in matches]).reshape(-1, 1, 2)
        points = np.float32([keypoints[match.trainIdx].pt for match in matches]).reshape(-1, 1, 2)
        step, mask = cv2.findHomography(
            previous_points,
            points,
            cv2.RANSAC,
            MOTION_RANSAC_THRESHOLD,
            maxIters=2000,
            confidence=0.99,
        )
        if step is None or mask is None or mask.mean() < MIN_MOTION_INLIER_RATIO:
            return None
        return MOTION_SCALE_UP @ step @ MOTION_SCALE_DOWN

    def _build_pitch_groups(self):
        if hasattr(self, "_pitch_groups_built") and self._pitch_groups_built:
            return
        coord_to_label = {}
        x_groups = {}
        y_groups = {}
        for label, (x, y, z) in GROUND_TRUTH_POINTS.items():
            if z != 0.0:
                continue
            xr = round(float(x), 2)
            yr = round(float(y), 2)
            if (xr, yr) not in coord_to_label:
                coord_to_label[(xr, yr)] = label
            x_groups.setdefault(xr, set()).add(label)
            y_groups.setdefault(yr, set()).add(label)
        self._coord_to_label = coord_to_label
        self._x_groups = x_groups
        self._y_groups = y_groups
        self._pitch_groups_built = True

    @staticmethod
    def _fit_line(points: np.ndarray):
        if points is None or len(points) < 2:
            return None
        pts = points.astype(np.float32).reshape(-1, 1, 2)
        try:
            vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
            vx = float(vx)
            vy = float(vy)
            x0 = float(x0)
            y0 = float(y0)
            if abs(vx) + abs(vy) < 1e-6:
                return None
            return vx, vy, x0, y0
        except Exception:
            return None

    @staticmethod
    def _intersect_lines(line1, line2):
        if line1 is None or line2 is None:
            return None
        vx1, vy1, x01, y01 = line1
        vx2, vy2, x02, y02 = line2
        det = vx1 * (-vy2) - vy1 * (-vx2)
        if abs(det) < 1e-8:
            return None
        rhs = np.array([x02 - x01, y02 - y01], dtype=np.float64)
        a = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float64)
        try:
            t, _ = np.linalg.solve(a, rhs)
            x = x01 + t * vx1
            y = y01 + t * vy1
            return float(x), float(y)
        except Exception:
            return None

    def synthesize_keypoints(self, frame_shape, keypoints: dict, min_points_per_line: int = 2, max_new_points: int = 30) -> dict:
        self._build_pitch_groups()
        height, width = frame_shape[:2]
        detected = {
            k: v for k, v in keypoints.items() if PITCH_POINTS_TO_INTERSECTION.get(k, -1) not in NOT_ON_PLANE
        }

        lines_y = {}
        for y_val, labels in self._y_groups.items():
            pts = [detected[lbl] for lbl in labels if lbl in detected]
            if len(pts) >= min_points_per_line:
                line = self._fit_line(np.array(pts, dtype=np.float32))
                if line is not None:
                    lines_y[y_val] = line

        lines_x = {}
        for x_val, labels in self._x_groups.items():
            pts = [detected[lbl] for lbl in labels if lbl in detected]
            if len(pts) >= min_points_per_line:
                line = self._fit_line(np.array(pts, dtype=np.float32))
                if line is not None:
                    lines_x[x_val] = line

        added = {}
        for y_val, ly in lines_y.items():
            for x_val, lx in lines_x.items():
                label = self._coord_to_label.get((round(float(x_val), 2), round(float(y_val), 2)))
                if not label or label in keypoints:
                    continue
                pt = self._intersect_lines(ly, lx)
                if pt is None:
                    continue
                xi = int(round(pt[0]))
                yi = int(round(pt[1]))
                added[label] = (xi, yi)
                if len(added) >= max_new_points:
                    break
            if len(added) >= max_new_points:
                break
        if added:
            return {**keypoints, **added}
        return keypoints

    def _tensor_from_frame(self, frame):
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return (
            self.transforms(image=img)["image"]
            .to(self.keypoint_model.unnormalized_model[1].weight.data.device)
            .float()
        )

    @staticmethod
    def _add_detections(tmp, raw, width, y_offset, y_span, conf):
        for i_lab, x_n, y_n, score in raw:
            if score < conf:
                continue
            label = INTERSECTION_TO_PITCH_POINTS[i_lab]
            xi = int(x_n * width)
            yi = int(y_offset + y_n * y_span)
            existing = tmp.get(label)
            if existing is None or score > existing[2]:
                tmp[label] = (xi, yi, score, i_lab)

    @staticmethod
    def _finalize_keypoints(tmp):
        vals = list(tmp.values())
        coords = [value[:2] for value in vals]
        counts = Counter(coords)
        coords_to_label = {}
        for lab, vv in tmp.items():
            if counts[vv[:2]] == 1:
                coords_to_label[vv[:2]] = lab
            elif vv[2] == max(xv[2] for xv in vals if xv[:2] == vv[:2]):
                coords_to_label[vv[:2]] = lab
        return {coords_to_label[kp]: kp for kp in coords_to_label}

    @staticmethod
    def _on_plane_count(tmp):
        return sum(1 for value in tmp.values() if value[3] not in NOT_ON_PLANE)

    @staticmethod
    def _orientation_inliers(tmp):
        items = []
        for label, value in tmp.items():
            idx = PITCH_POINTS_TO_INTERSECTION.get(label, -1)
            if idx in NOT_ON_PLANE:
                continue
            ground = GROUND_TRUTH_POINTS.get(label)
            if ground is None or ground[2] != 0.0:
                continue
            items.append((value[0], value[1], ground[0], ground[1]))
        if len(items) < 4:
            return None
        img_pts = np.array([[item[0], item[1]] for item in items], dtype=np.float32)
        world_pts = np.array([[item[2], item[3]] for item in items], dtype=np.float32)
        try:
            matrix, mask = cv2.findHomography(img_pts, world_pts, cv2.RANSAC, 5.0)
        except cv2.error:
            return None
        if matrix is None or mask is None:
            return None
        inliers = int(mask.sum())
        if inliers < 4:
            return None
        if not homography_is_plausible(matrix, img_pts, []):
            return None
        if not homography_is_unmirrored(matrix, img_pts):
            return None
        return inliers

    def _canonicalize_orientation(self, tmp):
        if self._orientation_inliers(tmp) is not None:
            return tmp
        mirrored = {}
        for label, value in tmp.items():
            mapped = LR_SIDES_MAPPING.get(label, label)
            mapped_idx = PITCH_POINTS_TO_INTERSECTION.get(mapped, value[3])
            candidate = (value[0], value[1], value[2], mapped_idx)
            existing = mirrored.get(mapped)
            if existing is None or candidate[2] > existing[2]:
                mirrored[mapped] = candidate
        if self._orientation_inliers(mirrored) is not None:
            return mirrored
        return tmp

    @staticmethod
    def _merge_detections(target, source):
        for label, value in source.items():
            existing = target.get(label)
            if existing is None or value[2] > existing[2]:
                target[label] = value

    def _collect_keypoint_batch(self, frames, batched, batched_idx, mem, detections, fallback):
        batch_tensor = torch.stack(batched, dim=0)
        kp_list = self.keypoint_model.get_keypoints(batch_tensor)
        for k, frame_idx in enumerate(batched_idx):
            height, width = frames[frame_idx].shape[:2]
            if fallback:
                top = int(round(FALLBACK_VIEW_TOP * height))
                y_offset = top
                y_span = height - top
                conf = self.fallback_keypoint_conf
            else:
                y_offset = 0
                y_span = height
                conf = self.keypoint_conf
            view = {}
            self._add_detections(view, kp_list[k], width, y_offset, y_span, conf)
            view = self._canonicalize_orientation(view)
            merged = detections.setdefault(frame_idx, {})
            self._merge_detections(merged, view)
            merged = self._canonicalize_orientation(merged)
            detections[frame_idx] = merged
            mem[frame_idx] = self._finalize_keypoints(merged)

    def _run_batched(self, frames, indices, mem, detections, fallback):
        batched = []
        batched_idx = []
        for idx in indices:
            frame = frames[idx]
            if fallback:
                top = int(round(FALLBACK_VIEW_TOP * frame.shape[0]))
                tensor = self._tensor_from_frame(frame[top:])
            else:
                tensor = self._tensor_from_frame(frame)
            batched.append(tensor)
            batched_idx.append(idx)
            if len(batched) == BATCH:
                self._collect_keypoint_batch(frames, batched, batched_idx, mem, detections, fallback)
                batched = []
                batched_idx = []
        if batched:
            self._collect_keypoint_batch(frames, batched, batched_idx, mem, detections, fallback)

    def _subpixel_peak(self, heatmap, x_index, y_index):
        height, width = heatmap.shape
        def offset(left, center, right):
            denominator = left - 2.0 * center + right
            if abs(denominator) < 1e-9:
                return 0.0
            value = 0.5 * (left - right) / denominator
            if value > 0.5:
                return 0.5
            if value < -0.5:
                return -0.5
            return float(value)
        left = heatmap[y_index, x_index - 1] if x_index > 0 else heatmap[y_index, x_index]
        right = heatmap[y_index, x_index + 1] if x_index < width - 1 else heatmap[y_index, x_index]
        up = heatmap[y_index - 1, x_index] if y_index > 0 else heatmap[y_index, x_index]
        down = heatmap[y_index + 1, x_index] if y_index < height - 1 else heatmap[y_index, x_index]
        center = heatmap[y_index, x_index]
        return offset(left, center, right), offset(up, center, down)

    def _extract_view_peaks(
        self, heatmap, x_offset, y_offset, crop_width, crop_height, conf, image_width, image_height, flip_lr=False
    ):
        hm_height, hm_width = heatmap.shape[1], heatmap.shape[2]
        result = {}
        for index in range(heatmap.shape[0]):
            single = heatmap[index]
            y_index, x_index = np.unravel_index(np.argmax(single), single.shape)
            score = float(single[y_index, x_index])
            if score < conf:
                continue
            dx, dy = self._subpixel_peak(single, int(x_index), int(y_index))
            x_norm = ((float(x_index) + dx) + 0.5) / float(hm_width)
            y_norm = ((float(y_index) + dy) + 0.5) / float(hm_height)
            u = float(x_offset) + x_norm * float(crop_width) - 0.5
            v = float(y_offset) + y_norm * float(crop_height) - 0.5
            label = INTERSECTION_TO_PITCH_POINTS[index]
            if flip_lr:
                label = LR_SIDES_MAPPING.get(label, label)
                u = float(image_width) - 1.0 - u
            existing = result.get(label)
            if existing is None or score > existing[2]:
                result[label] = (u, v, score)
        return result

    @staticmethod
    def _saturation_boost(frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * SATURATION_BOOST, 0.0, 255.0)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    @staticmethod
    def _on_plane_labels(detections):
        items = []
        for label in detections:
            ground = GROUND_TRUTH_POINTS.get(label)
            if ground is None or ground[2] != 0.0:
                continue
            index = PITCH_POINTS_TO_INTERSECTION.get(label, -1)
            if index in NOT_ON_PLANE:
                continue
            items.append((label, ground[0], ground[1]))
        return items

    def _needs_extra_views(self, detections):
        on_plane = self._on_plane_labels(detections)
        if len(on_plane) < MULTIVIEW_MIN_ON_PLANE:
            return True
        xs = [item[1] for item in on_plane]
        ys = [item[2] for item in on_plane]
        if max(xs) - min(xs) < MULTIVIEW_MIN_SPREAD_M:
            return True
        if max(ys) - min(ys) < MULTIVIEW_MIN_SPREAD_M:
            return True
        return False

    def _merge_view_result(self, target, source):
        for label, value in source.items():
            existing = target.get(label)
            if existing is None or value[2] > existing[2]:
                target[label] = value

    def _run_detail_views(self, jobs, results):
        batch_tensors = []
        batch_items = []
        def flush():
            if not batch_tensors:
                return
            tensor = torch.stack(batch_tensors, dim=0)
            with torch.no_grad():
                heatmaps = self.keypoint_model.forward(tensor).detach().cpu().numpy()
            for heatmap, item in zip(heatmaps, batch_items):
                frame_index, x_offset, y_offset, crop_width, crop_height, conf, image_width, image_height, flip_lr = item
                peaks = self._extract_view_peaks(
                    heatmap,
                    x_offset,
                    y_offset,
                    crop_width,
                    crop_height,
                    conf,
                    image_width,
                    image_height,
                    flip_lr,
                )
                merged = results.setdefault(frame_index, {})
                self._merge_view_result(merged, peaks)
            batch_tensors.clear()
            batch_items.clear()
        for job in jobs:
            frame_index, frame, kind = job
            height, width = frame.shape[:2]
            if kind == "full":
                image = frame
                x_offset = 0
                y_offset = 0
                crop_width = width
                crop_height = height
                conf = min(self.keypoint_conf, FULL_VIEW_CONF)
                flip_lr = False
            elif kind == "bottom":
                image = frame[int(round(FALLBACK_VIEW_TOP * height)) :]
                x_offset = 0
                y_offset = int(round(FALLBACK_VIEW_TOP * height))
                crop_width = width
                crop_height = height - y_offset
                conf = min(self.fallback_keypoint_conf, EXTRA_VIEW_CONF)
                flip_lr = False
            elif kind == "sat":
                image = self._saturation_boost(frame)
                x_offset = 0
                y_offset = 0
                crop_width = width
                crop_height = height
                conf = min(self.fallback_keypoint_conf, EXTRA_VIEW_CONF)
                flip_lr = False
            elif kind == "sat_bottom":
                boosted = self._saturation_boost(frame)
                offset = int(round(FALLBACK_VIEW_TOP * height))
                image = boosted[offset:]
                x_offset = 0
                y_offset = offset
                crop_width = width
                crop_height = height - offset
                conf = min(self.fallback_keypoint_conf, EXTRA_VIEW_CONF)
                flip_lr = False
            elif kind == "flip":
                image = cv2.flip(frame, 1)
                x_offset = 0
                y_offset = 0
                crop_width = width
                crop_height = height
                conf = min(self.fallback_keypoint_conf, EXTRA_VIEW_CONF)
                flip_lr = True
            else:
                continue
            batch_tensors.append(self._tensor_from_frame(image))
            batch_items.append(
                (
                    frame_index,
                    x_offset,
                    y_offset,
                    crop_width,
                    crop_height,
                    conf,
                    width,
                    height,
                    flip_lr,
                )
            )
            if len(batch_tensors) >= BATCH:
                flush()
        flush()

    def precompute_keypoint_details(self, frames, keypoint_interval):
        results = {}
        try:
            indices = list(range(0, len(frames), keypoint_interval))
            if len(indices) == 0:
                return results
            first_jobs = [(index, frames[index], "full") for index in indices]
            self._run_detail_views(first_jobs, results)
            extra_jobs = []
            for index in indices:
                if self._needs_extra_views(results.get(index, {})):
                    frame = frames[index]
                    extra_jobs.append((index, frame, "bottom"))
                    extra_jobs.append((index, frame, "sat"))
                    extra_jobs.append((index, frame, "sat_bottom"))
            if extra_jobs:
                self._run_detail_views(extra_jobs, results)
            still_sparse = [
                index
                for index in indices
                if len(self._on_plane_labels(results.get(index, {}))) < FALLBACK_MIN_ON_PLANE
            ]
            if still_sparse:
                flip_jobs = [(index, frames[index], "flip") for index in still_sparse]
                self._run_detail_views(flip_jobs, results)
        except Exception:
            pass
        return results

    def detect_keypoint_details(self, frame):
        results = {}
        self._run_detail_views([(0, frame, "full")], results)
        detections = results.get(0, {})
        if self._needs_extra_views(detections):
            jobs = [(0, frame, "bottom"), (0, frame, "sat"), (0, frame, "sat_bottom")]
            if len(self._on_plane_labels(detections)) < FALLBACK_MIN_ON_PLANE:
                jobs.append((0, frame, "flip"))
            self._run_detail_views(jobs, results)
        return results.get(0, {})

    def precompute_keypoints(self, frames, keypoint_interval):
        details = self.precompute_keypoint_details(frames, keypoint_interval)
        mem = {}
        for index, detections in details.items():
            mem[index] = {
                label: [float(round(value[0], 2)), float(round(value[1], 2))]
                for label, value in detections.items()
            }
        return mem

    def calculate_optical_flow(self, frame: np.ndarray, prev_gray: np.ndarray, prev_keypoints: dict, curr_gray: np.ndarray):
        if prev_gray is None or curr_gray is None or prev_keypoints is None or len(prev_keypoints) == 0:
            return {}
        prev_points = np.array(list(prev_keypoints.values()), dtype=np.float32)
        if prev_points.ndim != 2 or prev_points.shape[0] == 0 or prev_points.shape[1] != 2:
            return {}
        try:
            new_points, status, error = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_points, None, **self.lk_params)
        except Exception:
            return {}
        new_points = new_points[status[:, 0] == 1]
        prev_points = prev_points[status[:, 0] == 1]

        filtered_keypoints = {}
        move_amounts = np.linalg.norm(new_points - prev_points, axis=1)
        mean_move_amount = np.mean(move_amounts)
        std_move_amount = np.std(move_amounts) + 1e-6
        prev_keys = list(prev_keypoints.keys())
        for j, (point, new_point) in enumerate(zip(prev_points, new_points)):
            key = prev_keys[j]

            curr_move_amount = move_amounts[j]
            curr_z_score = (curr_move_amount - mean_move_amount) / std_move_amount
            if curr_z_score > 2:
                continue

            curr_x, curr_y = new_point.astype(int)
            curr_x = np.clip(curr_x, 0, frame.shape[1] - 1)
            curr_y = np.clip(curr_y, 0, frame.shape[0] - 1)
            curr_x_min, curr_x_max = max(0, curr_x - 1), min(frame.shape[1], curr_x + 2)
            curr_y_min, curr_y_max = max(0, curr_y - 1), min(frame.shape[0], curr_y + 2)
            curr_grid = frame[curr_y_min:curr_y_max, curr_x_min:curr_x_max]
            curr_grid = cv2.cvtColor(curr_grid, cv2.COLOR_BGR2HSV)
            avg_hue_curr = np.mean(curr_grid[:, :, 0])

            prev_x, prev_y = point.astype(int)
            prev_x = np.clip(prev_x, 0, frame.shape[1] - 1)
            prev_y = np.clip(prev_y, 0, frame.shape[0] - 1)
            prev_x_min, prev_x_max = max(0, prev_x - 1), min(frame.shape[1], prev_x + 2)
            prev_y_min, prev_y_max = max(0, prev_y - 1), min(frame.shape[0], prev_y + 2)
            prev_grid = frame[prev_y_min:prev_y_max, prev_x_min:prev_x_max]
            prev_grid = cv2.cvtColor(prev_grid, cv2.COLOR_BGR2HSV)
            avg_hue_prev = np.mean(prev_grid[:, :, 0])

            if abs(avg_hue_curr - avg_hue_prev) > 25:
                continue

            filtered_keypoints[key] = tuple(new_point.astype(int))

        return filtered_keypoints

    @torch.no_grad()
    def detect_keypoints(self, frame: np.ndarray):
        height, width = frame.shape[:2]
        detections = {}
        raw = self.keypoint_model.get_keypoints(self._tensor_from_frame(frame).unsqueeze(0))[0]
        self._add_detections(detections, raw, width, 0, height, self.keypoint_conf)
        detections = self._canonicalize_orientation(detections)
        if self._on_plane_count(detections) < FALLBACK_MIN_ON_PLANE:
            top = int(round(FALLBACK_VIEW_TOP * height))
            crop_raw = self.keypoint_model.get_keypoints(
                self._tensor_from_frame(frame[top:]).unsqueeze(0)
            )[0]
            view = {}
            self._add_detections(
                view, crop_raw, width, top, height - top, self.fallback_keypoint_conf
            )
            view = self._canonicalize_orientation(view)
            self._merge_detections(detections, view)
            detections = self._canonicalize_orientation(detections)
        return self._finalize_keypoints(detections)

    def calibrate_keypoints(self, frame: np.ndarray, keypoints: dict):
        offset = 3
        brightness_threshold = 150
        new_keypoints = {}

        for key, (x, y) in keypoints.items():
            if not (0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]):
                new_keypoints[key] = (x, y)
                continue
            original_brightness = cv2.cvtColor(frame[y, x].reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0, 2]

            if original_brightness >= brightness_threshold:
                new_keypoints[key] = (x, y)
            else:
                x_min, x_max = max(0, x - offset), min(frame.shape[1], x + offset + 1)
                y_min, y_max = max(0, y - offset), min(frame.shape[0], y + offset + 1)
                grid = frame[y_min:y_max, x_min:x_max]
                grid_hsv = cv2.cvtColor(grid, cv2.COLOR_BGR2HSV)
                brightness = grid_hsv[:, :, 2]
                bright_y, bright_x = np.unravel_index(np.argmax(brightness), brightness.shape)
                new_keypoints[key] = (x_min + int(bright_x), y_min + int(bright_y))

        return new_keypoints
