import numpy as np
import torch
from boxmot import BotSort
from ultralytics import YOLO

from ..paths import WEIGHTS_DIR


class ObjectDetector:
    def __init__(self, device, detector_conf: float = 0.35, tracking: bool = True):
        self.device = device
        self.detector_conf = detector_conf
        if device == "cpu":
            self.model = YOLO(str(WEIGHTS_DIR / "detector_medium.onnx"), task="detect", verbose=False)
        else:
            self.model = YOLO(str(WEIGHTS_DIR / "detector_medium.pt")).to(device)
        self.class_names = {0: "Player", 1: "Goalkeeper", 2: "Ball", 3: "Referee", 4: "Staff members"}
        tracker_device = 0 if device == "cuda" else ("cpu" if device == "mps" else device)
        self.tracker = (
            BotSort(
                reid_weights=WEIGHTS_DIR / "osnet_x0_25_msmt17.pt",
                device=tracker_device,
                half=False,
                cmc_method="sof",
            )
            if tracking
            else None
        )

    def reset_tracker(self):
        tracker = self.tracker
        if tracker is None:
            return
        from boxmot.motion.kalman_filters.aabb.xywh_kf import KalmanFilterXYWH
        from boxmot.trackers.botsort.basetrack import BaseTrack

        tracker.active_tracks = []
        tracker.lost_stracks = []
        tracker.removed_stracks = []
        tracker.frame_count = 0
        tracker.kalman_filter = KalmanFilterXYWH()
        tracker._first_frame_processed = False
        tracker._first_dets_processed = False
        if tracker.per_class_active_tracks is not None:
            for tracks in tracker.per_class_active_tracks.values():
                tracks.clear()
        BaseTrack.clear_count()

    @torch.no_grad()
    def detect_objects(self, frame: np.ndarray, tracking: bool = True):
        low_conf = min(self.detector_conf, 0.15)
        detector_pred = self.model(frame, verbose=False, conf=low_conf)
        boxes = detector_pred[0].boxes
        coords = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        class_labels = boxes.cls.cpu().numpy().astype(int)

        res = {"Player": {}, "Goalkeeper": {}}
        if tracking and self.tracker is not None:
            tracks = self.tracker.update(np.hstack((coords, conf.reshape(-1, 1), class_labels.reshape(-1, 1))), frame)
            for track_item in tracks:
                x1, y1, x2, y2, id, curr_conf, class_idx, idx = track_item
                class_idx = int(class_idx)
                x1 = int(np.clip(x1, 0, frame.shape[1] - 1))
                y1 = int(np.clip(y1, 0, frame.shape[0] - 1))
                x2 = int(np.clip(x2, 0, frame.shape[1] - 1))
                y2 = int(np.clip(y2, 0, frame.shape[0] - 1))
                label_str = self.class_names.get(class_idx, None)
                if label_str not in res:
                    continue
                if float(curr_conf) < self.detector_conf:
                    continue
                res[label_str][int(id)] = {
                    "BBox": [x1, y1, x2, y2],
                    "Confidence": float(curr_conf),
                    "Bottom_center": [(x1 + x2) / 2, y2],
                }

        if (len(res["Player"]) == 0 and len(res["Goalkeeper"]) == 0) and coords.shape[0] > 0:
            for det_i in range(coords.shape[0]):
                cls = int(class_labels[det_i])
                label_str = self.class_names.get(cls, None)
                if label_str not in res:
                    continue
                x1, y1, x2, y2 = coords[det_i].astype(int)
                x1 = int(np.clip(x1, 0, frame.shape[1] - 1))
                y1 = int(np.clip(y1, 0, frame.shape[0] - 1))
                x2 = int(np.clip(x2, 0, frame.shape[1] - 1))
                y2 = int(np.clip(y2, 0, frame.shape[0] - 1))
                if float(conf[det_i]) < self.detector_conf:
                    continue
                res[label_str][det_i] = {
                    "BBox": [x1, y1, x2, y2],
                    "Confidence": float(conf[det_i]),
                    "Bottom_center": [(x1 + x2) / 2, y2],
                }

        if 2 in class_labels:
            indices = np.where(class_labels == 2)[0]
            for i, idx in enumerate(indices):
                box = coords[idx].astype(int)
                if "Ball" not in res:
                    res["Ball"] = {}
                if float(conf[idx]) < self.detector_conf:
                    continue
                res["Ball"][i] = {"BBox": box, "Confidence": float(conf[idx]), "Bottom_center": [(box[0] + box[2]) / 2, box[3]]}
        return res
