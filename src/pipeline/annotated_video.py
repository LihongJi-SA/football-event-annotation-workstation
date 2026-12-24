import cv2
import numpy as np
import pandas as pd

from . import video_io

TEAM_COLORS = {0: (0, 190, 255), 1: (255, 200, 0)}
GOALKEEPER_COLOR = (255, 0, 255)
LABEL_BACKGROUND_ALPHA = 0.5


def draw_label(frame, text, bbox, color, occupied):
    scale, thickness, pad = 0.5, 1, 3
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    box_w, box_h = text_w + 2 * pad, text_h + baseline + 2 * pad
    frame_h, frame_w = frame.shape[:2]
    x1, _, x2, y2 = bbox
    placements = [
        (x2 + 6, y2 - box_h),
        (x2 + 6, y2 - box_h - 8),
        (x2 + 6, y2 + 8),
        (x1 - box_w - 6, y2 - box_h),
    ]
    for step in range(1, 5):
        placements.append((x2 + 6, y2 - box_h + step * (box_h + 2)))
        placements.append((x2 + 6, y2 - box_h - step * (box_h + 2)))
    tx = ty = 0
    for px, py in placements:
        tx = min(max(0, px), frame_w - box_w)
        ty = min(max(0, py), frame_h - box_h)
        if not any(
            tx < ox2 and tx + box_w > ox1 and ty < oy2 and ty + box_h > oy1
            for ox1, oy1, ox2, oy2 in occupied
        ):
            break
    label = frame[ty:ty + box_h, tx:tx + box_w]
    cv2.addWeighted(
        np.full_like(label, 25),
        LABEL_BACKGROUND_ALPHA,
        label,
        1 - LABEL_BACKGROUND_ALPHA,
        0,
        label,
    )
    cv2.putText(
        frame,
        text,
        (tx + pad, ty + pad + text_h),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )
    occupied.append((tx, ty, tx + box_w, ty + box_h))


def render_annotated_video(frames, df, coordinates, team_mapping, output_path, fps):
    out = []
    cols = [
        x
        for x in df.columns
        if "video" in x
        and "Ball" not in x
        and x not in ["Bottom_Left", "Top_Left", "Top_Right", "Bottom_Right"]
    ]
    raw_boxes = {
        frame: [
            item["BBox"]
            for name in ("Player", "Goalkeeper")
            for item in coordinates[frame]["Coordinates"].get(name, {}).values()
        ]
        for frame in coordinates
    }

    for i, row in df.iterrows():
        curr_frame = frames[int(i)].copy()
        occupied = []
        for col in cols:
            if row[col] is None or (np.ndim(row[col]) == 0 and pd.isna(row[col])):
                continue

            x, y = row[col]

            id = int(col.split("_")[1])
            if "Goalkeeper" in col:
                color = GOALKEEPER_COLOR
            else:
                color = TEAM_COLORS.get(team_mapping.get(id, 0), TEAM_COLORS[0])

            bbox = next(
                (
                    tuple(int(v) for v in b)
                    for b in raw_boxes[int(i)]
                    if abs((b[0] + b[2]) / 2 - x) <= 3 and abs(b[3] - y) <= 3
                ),
                None,
            )
            if bbox is None:
                continue
            cv2.rectangle(curr_frame, bbox[:2], bbox[2:], color, 1)

            pitch_col = col.replace("_video", "")
            pitch = row[pitch_col] if pitch_col in df.columns else np.nan
            if isinstance(pitch, (list, tuple, np.ndarray)) and len(pitch) == 2:
                coord_text = f"({float(pitch[0]):.1f}, {float(pitch[1]):.1f})"
                draw_label(curr_frame, coord_text, bbox, color, occupied)

        out.append(curr_frame)

    video_io.write_video(out, str(output_path), fps)
    print("Data saved to", output_path)
