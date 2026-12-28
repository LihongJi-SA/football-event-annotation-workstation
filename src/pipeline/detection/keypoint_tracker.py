from collections import Counter

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2

from ..geometry.pitch_layout import (
    GROUND_TRUTH_POINTS,
    INTERSECTION_TO_PITCH_POINTS,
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


class KeypointTracker:
    def __init__(self, device, keypoint_conf: float = 0.3):
        self.keypoint_conf = keypoint_conf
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

    def _collect_keypoint_batch(self, frames, batched, batched_idx, mem):
        batch_tensor = torch.stack(batched, dim=0)
        kp_list = self.keypoint_model.get_keypoints(batch_tensor)
        for k, frame_idx in enumerate(batched_idx):
            height, width = frames[frame_idx].shape[:2]
            tmp = {}
            for i_lab, x_n, y_n, score in kp_list[k]:
                if score < self.keypoint_conf:
                    continue
                label = INTERSECTION_TO_PITCH_POINTS[i_lab]
                xi = int(x_n * width)
                yi = int(y_n * height)
                tmp[label] = (xi, yi, score, i_lab)
            vals = list(tmp.values())
            coords = [x[:2] for x in vals]
            counts = Counter(coords)
            coords_to_label = {}
            for kk, vv in tmp.items():
                if counts[vv[:2]] == 1:
                    coords_to_label[vv[:2]] = kk
                elif vv[2] == max([xv[2] for xv in vals if xv[:2] == vv[:2]]):
                    coords_to_label[vv[:2]] = kk
            mem[frame_idx] = {coords_to_label[kp]: kp for kp in coords_to_label}

    def precompute_keypoints(self, frames, keypoint_interval):
        mem = {}
        try:
            indices = list(range(0, len(frames), keypoint_interval))
            if len(indices) > 0:
                batched = []
                batched_idx = []
                for idx in indices:
                    img = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB)
                    batched.append(
                        self.transforms(image=img)["image"]
                        .to(self.keypoint_model.unnormalized_model[1].weight.data.device)
                        .float()
                    )
                    batched_idx.append(idx)
                    if len(batched) == BATCH:
                        self._collect_keypoint_batch(frames, batched, batched_idx, mem)
                        batched = []
                        batched_idx = []
                if len(batched) > 0:
                    self._collect_keypoint_batch(frames, batched, batched_idx, mem)
        except Exception:
            pass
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
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, _ = frame.shape
        frame = (
            self.transforms(image=frame)["image"]
            .to(self.keypoint_model.unnormalized_model[1].weight.data.device)
            .float()
            .unsqueeze(0)
        )
        keypoints = self.keypoint_model.get_keypoints(frame)[0]

        tmp = {}
        for i, x, y, score in keypoints:
            if score < self.keypoint_conf:
                continue
            label = INTERSECTION_TO_PITCH_POINTS[i]
            tmp[label] = (int(x * width), int(y * height), score, i)
        vals = list(tmp.values())
        coords = [x[:2] for x in vals]
        counts = Counter(coords)
        coords_to_label = {}
        for k, v in tmp.items():
            if counts[v[:2]] == 1:
                coords_to_label[v[:2]] = k
            elif v[2] == max([x[2] for x in vals if x[:2] == v[:2]]):
                coords_to_label[v[:2]] = k
        return {coords_to_label[k]: k for k in coords_to_label}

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
