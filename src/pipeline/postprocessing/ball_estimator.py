import cv2
import numpy as np
import pandas as pd

from .interpolation import calculate_distance


class KalmanFilter:
    def __init__(self, initial_state, initial_velocity):
        self.kalman = cv2.KalmanFilter(4, 2)
        self.kalman.statePre = np.array(
            [initial_state[0], initial_state[1], initial_velocity[0], initial_velocity[1]],
            dtype=np.float32,
        ).reshape(-1, 1)
        self.kalman.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
        )
        self.kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kalman.processNoiseCov = (
            np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32) * 1e-5
        )
        self.kalman.measurementNoiseCov = np.array([[1, 0], [0, 1]], np.float32) * 1e-1
        self.kalman.errorCovPost = np.eye(4, dtype=np.float32)

    def predict(self):
        return self.kalman.predict()

    def correct(self, measurement):
        self.kalman.correct(measurement)


def estimate_ball_positions(
    detections: list,
    num_to_init: int = 5,
    filter: bool = True,
    threshold: int = 100,
    debug: bool = False,
):
    init_vals = []
    non_none_init_vals = 0
    i = 0
    num_removed = 0
    while True:
        if (non_none_init_vals >= 2) and (len(init_vals) >= num_to_init):
            break
        curr = detections[i]
        if curr is not None:
            init_vals.append(curr[0])
            non_none_init_vals += 1
        else:
            init_vals.append(None)
        i += 1
        if i == len(detections):
            break

    if non_none_init_vals < 2:
        print("Not enough non-None coordinates to initialize Kalman Filter")
        return detections

    init_x = [x[0] if x is not None else None for x in init_vals]
    init_y = [x[1] if x is not None else None for x in init_vals]
    init_x = pd.Series(init_x).interpolate(method="linear").bfill().ffill().tolist()
    init_y = pd.Series(init_y).interpolate(method="linear").bfill().ffill().tolist()
    init_vals = [(x, y) for x, y in zip(init_x, init_y)]
    velocities = [
        (init_vals[i][0] - init_vals[i - 1][0], init_vals[i][1] - init_vals[i - 1][1])
        for i in range(1, len(init_vals))
    ]
    avg_velocity = (np.mean([x[0] for x in velocities]), np.mean([x[1] for x in velocities]))
    kf = KalmanFilter(initial_state=init_vals[0], initial_velocity=avg_velocity)
    ball_positions = []
    prev_pos = None
    prev_idx = None
    for i, candidates in enumerate(detections):
        if candidates is None or len(candidates) == 0:
            ball_positions.append(None)
            continue
        if len(candidates) == 1:
            measurement = np.array(
                [[np.float32(candidates[0][0])], [np.float32(candidates[0][1])]]
            )
        else:
            prediction = kf.predict()
            predicted_pos = (prediction[0, 0], prediction[1, 0])
            distances_from_pred = [
                np.linalg.norm(np.array(candidate) - np.array(predicted_pos))
                for candidate in candidates
            ]
            if prev_pos is not None:
                distances_from_prev = [
                    np.linalg.norm(np.array(candidate) - np.array(prev_pos))
                    for candidate in candidates
                ]
                distances = [
                    0.5 * dist_pred + 0.5 * dist_prev
                    for dist_pred, dist_prev in zip(distances_from_pred, distances_from_prev)
                ]
            else:
                distances = distances_from_pred
            best_candidate = candidates[np.argmin(distances)]
            measurement = np.array(
                [[np.float32(best_candidate[0])], [np.float32(best_candidate[1])]]
            )

        if filter:
            if prev_pos is not None:
                dist = calculate_distance((measurement[0, 0], measurement[1, 0]), prev_pos)[0]
                if dist > threshold * (i - prev_idx):
                    ball_positions.append(None)
                    num_removed += 1
                else:
                    kf.correct(measurement)
                    prediction = kf.predict()
                    ball_positions.append((measurement[0, 0], measurement[1, 0]))
                    prev_pos = measurement
                    prev_idx = i
            else:
                kf.correct(measurement)
                ball_positions.append((measurement[0, 0], measurement[1, 0]))
                prev_pos = measurement
                prev_idx = i
        else:
            ball_positions.append((measurement[0, 0], measurement[1, 0]))

    if debug and filter:
        print(f"Removed {num_removed} detections")
    return ball_positions
