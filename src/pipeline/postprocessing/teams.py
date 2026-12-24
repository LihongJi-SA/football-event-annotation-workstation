from collections import Counter

import cv2
import numpy as np
from sklearn.cluster import KMeans

COLOR_RANGES = {
    "red": [(0, 100, 100), (10, 255, 255)],
    "red2": [(160, 100, 100), (179, 255, 255)],
    "orange": [(11, 100, 100), (25, 255, 255)],
    "yellow": [(26, 100, 100), (35, 255, 255)],
    "green": [(36, 100, 100), (85, 255, 255)],
    "cyan": [(86, 100, 100), (95, 255, 255)],
    "blue": [(96, 100, 100), (125, 255, 255)],
    "purple": [(126, 100, 100), (145, 255, 255)],
    "magenta": [(146, 100, 100), (159, 255, 255)],
    "white": [(0, 0, 200), (180, 30, 255)],
    "gray": [(0, 0, 50), (180, 30, 200)],
    "black": [(0, 0, 0), (180, 255, 50)],
}


def detect_color(image):
    if image.size == 0 or image.shape[0] * image.shape[1] < 2:
        return []

    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    kmeans = KMeans(n_clusters=2, random_state=0).fit(rgb_image.reshape(-1, 3))
    labels = kmeans.labels_
    labels = labels.reshape(image.shape[:2])
    corners = [labels[0, 0], labels[0, -1], labels[-1, 0], labels[-1, -1]]
    non_player_cluster = max(set(corners), key=corners.count)
    player_cluster = 1 if non_player_cluster == 0 else 0
    mask = labels == player_cluster
    player_mask = mask.astype(np.uint8) * 255

    hsv_image = cv2.bitwise_and(hsv_image, hsv_image, mask=player_mask)
    color_count = {color: 0 for color in COLOR_RANGES.keys()}
    for color, (lower, upper) in COLOR_RANGES.items():
        lower = np.array(lower, dtype="uint8")
        upper = np.array(upper, dtype="uint8")
        color_mask = cv2.inRange(hsv_image, lower, upper)
        color_mask = cv2.bitwise_and(color_mask, color_mask, mask=player_mask)
        color_count[color] += cv2.countNonZero(color_mask)

    color_count["red"] += color_count.pop("red2")

    color_count = [(color, count) for color, count in color_count.items() if count > 0]
    color_count = sorted(color_count, key=lambda x: x[1], reverse=True)
    return color_count


def infer_team_mapping(frames, coords):
    counts = {}
    for frame, coord in zip(frames, coords):
        coords_for_frame = coords[coord]
        coordinates_dict = coords_for_frame.get("Coordinates", {})
        if "Player" not in coordinates_dict or len(coordinates_dict["Player"]) == 0:
            continue
        curr_crops = [item["BBox"] for item in coordinates_dict["Player"].values()]
        for player_id, item in coordinates_dict["Player"].items():
            player_id = int(player_id)

            bbox = item["BBox"]
            x1, y1, x2, y2 = bbox
            curr_size = (x2 - x1) * (y2 - y1)
            num_overlaps = 0
            max_overlap = 0
            for crop in curr_crops:
                if crop == bbox:
                    continue
                x1_, y1_, x2_, y2_ = crop
                x_overlap = max(0, min(x2, x2_) - max(x1, x1_))
                y_overlap = max(0, min(y2, y2_) - max(y1, y1_))
                overlap = x_overlap * y_overlap
                max_overlap = max(max_overlap, overlap)
                if overlap > 0:
                    num_overlaps += 1
            prop_overlap = max_overlap / curr_size
            if prop_overlap > 0.35:
                continue
            crop = frame[y1:y2, x1:x2]
            indiv_counts = detect_color(crop)
            if not indiv_counts:
                continue
            if player_id not in counts:
                counts[player_id] = {}
            for color, count in indiv_counts:
                if color not in counts[player_id]:
                    counts[player_id][color] = 0
                counts[player_id][color] += 1 - prop_overlap

    out = {
        player_id: max(color_count, key=color_count.get)
        for player_id, color_count in counts.items()
        if color_count
    }

    most_common = Counter(out.values()).most_common(2)
    id_map = {color: i for i, (color, _) in enumerate(most_common)}
    team_mapping = {}
    for player_id, color in out.items():
        if color in id_map:
            team_mapping[player_id] = id_map[color]
        else:
            color_count = counts[player_id]
            color_count = [(color, count) for color, count in color_count.items() if color in id_map]
            if len(color_count) == 0:
                print(f"Unable to determine team for player {player_id}")
                continue
            color_count = sorted(color_count, key=lambda x: x[1], reverse=True)
            team_mapping[player_id] = id_map[color_count[0][0]]

    return team_mapping
