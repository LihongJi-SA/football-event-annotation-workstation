import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import cv2
import numpy as np
from tqdm import tqdm

from .detection.device import get_device
from .detection.keypoint_tracker import MOTION_SCALE, KeypointTracker
from .detection.object_detector import ObjectDetector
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


class CoordinateModel:
    def __init__(self, keypoint_conf: float = 0.3, detector_conf: float = 0.35, tracking: bool = True):
        device = get_device()
        self.device = device
        print(f"Using {self.device} for inference")
        self.objects = ObjectDetector(device, detector_conf=detector_conf, tracking=tracking)
        self.keypoints = KeypointTracker(device, keypoint_conf=keypoint_conf)

    def reset_tracker(self):
        self.objects.reset_tracker()

    def get_coordinates(
        self,
        frames: np.ndarray,
        fps: int,
        num_homography: int = 1,
        num_keypoint_detection: int = 1,
        verbose: bool = True,
        calibration: bool = False,
        tracking: bool = True,
    ) -> dict:
        homography_interval = max(1, int(fps / max(1, num_homography)))
        keypoint_interval = max(1, int(fps / max(1, num_keypoint_detection)))
        prev_gray = None
        prev_motion_keypoints = None
        prev_motion_descriptors = None
        prev_keypoints = {}
        res = {}
        compute_homography = False
        homography_matrix = None
        accepted_homography = None
        motion_to_accepted = np.eye(3)
        frame_steps = []
        first_accepted = None
        prediction_max_age = max(1, int(round(fps * MAX_PREDICTION_AGE_SECONDS)))
        last_accepted_index = None
        camera_changed = False

        mem = self.keypoints.precompute_keypoints(frames, keypoint_interval)
        for i, frame in tqdm(enumerate(frames), desc="Processing Frames", total=len(frames)) if verbose else enumerate(frames):
            if i in res:
                continue

            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            small_size = (max(1, frame.shape[1] // MOTION_SCALE), max(1, frame.shape[0] // MOTION_SCALE))
            small_gray = cv2.resize(curr_gray, small_size, interpolation=cv2.INTER_AREA)
            small_keypoints, small_descriptors = self.keypoints.detect_motion_features(small_gray)
            if prev_motion_keypoints is not None:
                step = self.keypoints.estimate_camera_step(
                    prev_motion_keypoints,
                    prev_motion_descriptors,
                    small_keypoints,
                    small_descriptors,
                )
                if step is not None:
                    frame_steps.append(step)
                    motion_to_accepted = motion_to_accepted @ np.linalg.inv(step)
                else:
                    frame_steps.append(None)
                    camera_changed = True
            else:
                frame_steps.append(None)
            prev_motion_keypoints, prev_motion_descriptors = small_keypoints, small_descriptors

            if accepted_homography is not None:
                homography_matrix = accepted_homography @ motion_to_accepted
            else:
                homography_matrix = None

            if i == 0 or (i % keypoint_interval == 0):
                keypoints = mem.get(i)
                if keypoints is None:
                    keypoints = self.keypoints.detect_keypoints(frame)
                    mem[i] = keypoints
                if len(keypoints) < 4:
                    if i == 0:
                        for j in range(i + 1, len(frames)):
                            next_frame = frames[j]
                            next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)
                            next_keypoints = mem.get(j)
                            if next_keypoints is None:
                                next_keypoints = self.keypoints.detect_keypoints(next_frame)
                                mem[j] = next_keypoints
                            if len(next_keypoints) >= 4:
                                prev_keypoints = next_keypoints
                                break
                        if len(prev_keypoints) > 0:
                            for j in range(j - 1, i - 1, -1):
                                prev_frame = frames[j]
                                prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                                flowed = self.keypoints.calculate_optical_flow(prev_frame, prev_gray, prev_keypoints, next_gray)
                                prev_keypoints = flowed if len(flowed) > 0 else prev_keypoints
                                mem[j] = {**prev_keypoints, **mem.get(j, {})}
                                next_gray = prev_gray
                    else:
                        optical_flow_keypoints = self.keypoints.calculate_optical_flow(
                            frame, prev_gray, prev_keypoints, curr_gray
                        )
                        keypoints = {**keypoints, **optical_flow_keypoints}

            else:
                optical_flow_keypoints = self.keypoints.calculate_optical_flow(frame, prev_gray, prev_keypoints, curr_gray)
                if len(optical_flow_keypoints) < 4:
                    keypoints = mem.get(i)
                    if keypoints is None:
                        keypoints = self.keypoints.detect_keypoints(frame)
                        mem[i] = keypoints
                    keypoints = {**keypoints, **optical_flow_keypoints}
                else:
                    keypoints = {**optical_flow_keypoints, **mem.get(i, {})}

            keypoints = {**keypoints, **mem.get(i, {})}
            if len(keypoints) >= 2:
                keypoints = self.keypoints.synthesize_keypoints(frame.shape, keypoints)
            if calibration:
                keypoints = self.keypoints.calibrate_keypoints(frame, keypoints)
            prev_keypoints = keypoints
            prev_gray = curr_gray
            objects = self.objects.detect_objects(frame, tracking)
            probe_points = [
                obj["Bottom_center"]
                for class_name in ("Player", "Goalkeeper")
                for obj in objects.get(class_name, {}).values()
            ]
            if i % homography_interval == 0 or i % keypoint_interval == 0 or compute_homography:
                img_pts = []
                world_pts = []
                used_labels = []
                for label, (xi, yi) in keypoints.items():
                    idx = PITCH_POINTS_TO_INTERSECTION.get(label, -1)
                    if idx in NOT_ON_PLANE:
                        continue
                    wx, wy, wz = GROUND_TRUTH_POINTS[label]
                    if wz != 0.0:
                        continue
                    img_pts.append([xi, yi])
                    world_pts.append([wx, wy])
                    used_labels.append(label)
                img_pts = np.array(img_pts, dtype=np.float32)
                world_pts = np.array(world_pts, dtype=np.float32)
                if len(img_pts) < 4:
                    compute_homography = True
                else:
                    for method in [cv2.RANSAC, cv2.RHO, cv2.LMEDS]:
                        new_homography_matrix, mask = cv2.findHomography(
                            img_pts, world_pts, method, 5.0 if method is cv2.RANSAC else None
                        )
                        if new_homography_matrix is not None:
                            break
                    if new_homography_matrix is not None:
                        drift_points = probe_points if probe_points else img_pts
                        drift_median, drift_p90 = world_drift(new_homography_matrix, homography_matrix, drift_points)
                        plausible = homography_is_plausible(new_homography_matrix, img_pts, probe_points)
                        orientation_ok = homography_is_unmirrored(new_homography_matrix, img_pts)
                        enough_probes = len(probe_points) >= MIN_CONTAINMENT_PROBES
                        fresh_containment = pitch_containment(new_homography_matrix, probe_points)
                        carried_containment = pitch_containment(homography_matrix, probe_points)
                        carried_is_stale = (
                            enough_probes
                            and fresh_containment is not None
                            and carried_containment is not None
                            and fresh_containment >= MIN_FRESH_CONTAINMENT
                            and carried_containment < MIN_CARRIED_CONTAINMENT
                        )
                        prediction_has_aged_out = (
                            last_accepted_index is not None
                            and i - last_accepted_index >= prediction_max_age
                            and enough_probes
                            and fresh_containment is not None
                            and fresh_containment >= MIN_FRESH_CONTAINMENT
                        )
                        if plausible and orientation_ok and (
                            homography_matrix is None
                            or camera_changed
                            or (drift_median <= MAX_HOMOGRAPHY_DRIFT and drift_p90 <= MAX_HOMOGRAPHY_DRIFT_P90)
                            or carried_is_stale
                            or prediction_has_aged_out
                        ):
                            if mask is not None and mask.size == len(used_labels):
                                keypoints = {
                                    k: v
                                    for k, v, m in zip(used_labels, img_pts.tolist(), mask.flatten())
                                    if m
                                }
                                prev_keypoints = keypoints
                            accepted_homography = new_homography_matrix
                            motion_to_accepted = np.eye(3)
                            homography_matrix = new_homography_matrix
                            if first_accepted is None:
                                first_accepted = (i, new_homography_matrix)
                            camera_changed = False
                            last_accepted_index = i
                            compute_homography = False
                        else:
                            compute_homography = False
                    else:
                        compute_homography = True

            frame_containment = pitch_containment(homography_matrix, probe_points)
            calibration_usable = (
                homography_matrix is not None
                and not camera_changed
                and (
                    frame_containment is None
                    or len(probe_points) < MIN_CONTAINMENT_PROBES
                    or frame_containment >= MIN_USABLE_CONTAINMENT
                )
            )
            indiv = {}
            for class_name, class_dict in objects.items():
                for obj_id, obj_dict in class_dict.items():
                    bottom_center = obj_dict["Bottom_center"]
                    bbox_coords = np.array(obj_dict["BBox"], dtype=np.uint16).tolist()
                    conf = obj_dict["Confidence"]
                    if not calibration_usable:
                        curr = {
                            int(obj_id): {
                                "BBox": bbox_coords,
                                "Confidence": conf,
                                "Transformed_Coordinates": None,
                                "Image_Bottom_center": bottom_center,
                            }
                        }
                    else:
                        coords = np.array([[bottom_center]], dtype=np.float32)
                        transformed_coords = cv2.perspectiveTransform(coords, homography_matrix)[0]
                        tx, ty = transformed_coords[0, 0], transformed_coords[0, 1]
                        if tx < 0 or tx > PITCH_WIDTH or ty < 0 or ty > PITCH_HEIGHT:
                            curr = {
                                int(obj_id): {
                                    "BBox": bbox_coords,
                                    "Confidence": conf,
                                    "Transformed_Coordinates": None,
                                    "Image_Bottom_center": bottom_center,
                                }
                            }
                        else:
                            curr = {
                                int(obj_id): {
                                    "BBox": bbox_coords,
                                    "Confidence": conf,
                                    "Transformed_Coordinates": [float(tx), float(PITCH_HEIGHT - ty)],
                                }
                            }
                    if class_name not in indiv:
                        indiv[class_name] = curr
                    else:
                        indiv[class_name].update(curr)

            height, width = frame.shape[:2]
            boundaries = pitch_boundaries(homography_matrix, width, height) if calibration_usable else [None, None, None, None]
            res[i] = {
                "Coordinates": indiv,
                "Time": f"{i // fps // 60:02d}:{i // fps % 60:02d}",
                "Keypoints": prev_keypoints,
                "Boundaries": boundaries,
            }

        if first_accepted is not None and first_accepted[0] > 0:
            first_index, first_homography = first_accepted
            height, width = frames[0].shape[:2]
            motion_from_first = np.eye(3)
            for i in range(first_index - 1, -1, -1):
                step = frame_steps[i + 1]
                if step is None:
                    break
                motion_from_first = motion_from_first @ step
                record = res.get(i)
                if record is None:
                    continue
                bottom_centers = [
                    entry["Image_Bottom_center"]
                    for class_dict in record["Coordinates"].values()
                    for entry in class_dict.values()
                    if "Image_Bottom_center" in entry
                ]
                homography = first_homography @ motion_from_first
                containment = pitch_containment(homography, bottom_centers)
                if containment is None or containment < MIN_FRESH_CONTAINMENT:
                    continue
                for class_dict in record["Coordinates"].values():
                    for entry in class_dict.values():
                        if "Image_Bottom_center" not in entry:
                            continue
                        projected = cv2.perspectiveTransform(
                            np.array([[entry["Image_Bottom_center"]]], dtype=np.float64), homography
                        )[0, 0]
                        tx, ty = float(projected[0]), float(projected[1])
                        if 0 <= tx <= PITCH_WIDTH and 0 <= ty <= PITCH_HEIGHT:
                            entry["Transformed_Coordinates"] = [tx, PITCH_HEIGHT - ty]
                            entry.pop("Image_Bottom_center", None)
                record["Boundaries"] = pitch_boundaries(homography, width, height)

        return res
