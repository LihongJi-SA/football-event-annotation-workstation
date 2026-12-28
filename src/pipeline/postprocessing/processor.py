import numpy as np
import pandas as pd

from .ball_estimator import estimate_ball_positions
from .interpolation import interpolate_df, smooth_df
from .teams import infer_team_mapping
from .track_merger import merge_player_tracks


class Processor:
    def __init__(
        self,
        coords,
        frames: list,
        fps: int,
        debug: bool = False,
        filter_ball_detections: bool = False,
        use_teams: bool = True,
    ):
        assert len(coords) == len(frames), (
            f"Length of coords ({len(coords)}) and frames ({len(frames)}) should be the same"
        )
        self.coords = coords
        self.frames = frames
        self.fps = fps
        self.debug = debug
        self.filter_ball_detections = filter_ball_detections
        self.use_teams = use_teams

    def process_data(self, smooth: bool = False):
        df = self.create_dataframe()
        if df.empty:
            return df, {}
        df = interpolate_df(df, "Ball", fill=True)
        df = interpolate_df(df, "Ball_video", fill=True)
        df.index = df.index.astype(int)
        if not self.use_teams:
            return df, {}
        team_mapping = infer_team_mapping(self.frames, self.coords)
        df = merge_player_tracks(df, team_mapping, self.fps, debug=self.debug)

        for col in df.columns:
            if col not in ("Ball", "Ball_video"):
                df = interpolate_df(df, col, fill=False)
            if smooth:
                df = smooth_df(df, col)
        return df, team_mapping

    def format_data(self, df):
        out = []
        columns = list(df.columns)
        records = df.to_dict("index")
        for frame_number, row in records.items():
            indiv = {}
            indiv["Boundaries"] = [
                row["Bottom_Left"],
                row["Top_Left"],
                row["Top_Right"],
                row["Bottom_Right"],
            ]
            indiv_data = []
            indiv_data_video = []
            for col in columns:
                if col in ["Bottom_Left", "Top_Left", "Top_Right", "Bottom_Right"]:
                    continue
                val = row[col]
                if val is None or (np.ndim(val) == 0 and pd.isna(val)):
                    continue
                if "ball" in col.lower():
                    continue
                id = col.split("_")[1]
                id = int(id)
                col_type = col.split("_")[0]
                item = {"ID": id, "Coordinates": val, "Type": col_type}
                if "video" in col:
                    indiv_data_video.append(item)
                else:
                    indiv_data.append(item)

            ball = row["Ball"]
            indiv_data.append({"ID": "Ball", "Coordinates": ball})
            ball_video = row["Ball_video"]
            indiv_data_video.append({"ID": "Ball", "Coordinates": ball_video})

            indiv["Coordinates"] = indiv_data
            indiv["Coordinates_video"] = indiv_data_video

            out.append(indiv)
        return pd.DataFrame(out)

    def create_dataframe(self):
        ball_coords_image_all = []
        ball_coords_all = []
        out = {}
        kept_frame_numbers = []
        frame_keys = list(self.coords.keys())

        for frame_number in frame_keys:
            indiv = {}
            curr = self.coords[frame_number]
            boundaries = curr["Boundaries"]
            indiv["Bottom_Left"] = boundaries[0]
            indiv["Top_Left"] = boundaries[1]
            indiv["Top_Right"] = boundaries[2]
            indiv["Bottom_Right"] = boundaries[3]

            has_person_detection = False
            coordinates_dict = curr.get("Coordinates", {})

            for name in ["Player", "Goalkeeper"]:
                if name not in coordinates_dict or len(coordinates_dict[name]) == 0:
                    continue
                curr_coords = coordinates_dict[name]
                for id, item in curr_coords.items():
                    x1, y1, x2, y2 = item["BBox"]
                    indiv[f"{name}_{id}"] = (
                        item.get("Transformed_Coordinates")
                        if item.get("Transformed_Coordinates")
                        else np.nan
                    )
                    indiv[f"{name}_{id}_video"] = ((x1 + x2) / 2, y2)
                    has_person_detection = True

            if "Ball" in coordinates_dict and len(coordinates_dict["Ball"]) > 0:
                curr_coords = coordinates_dict["Ball"]
                indiv_img = []
                indiv_real = []
                for id, item in curr_coords.items():
                    confidence = float(item["Confidence"])
                    transformed_coords = item["Transformed_Coordinates"]
                    x1, y1, x2, y2 = item["BBox"]
                    center = ((x1 + x2) / 2, y2)
                    if not transformed_coords:
                        transformed_coords = center
                    indiv_real.append((transformed_coords, confidence))
                    indiv_img.append((center, confidence))

                indiv_img = sorted(indiv_img, key=lambda x: x[1], reverse=True)
                indiv_real = sorted(indiv_real, key=lambda x: x[1], reverse=True)
                ball_coords_all.append([x[0] for x in indiv_real])
                ball_coords_image_all.append([x[0] for x in indiv_img])
            else:
                ball_coords_all.append(None)
                ball_coords_image_all.append(None)

            if has_person_detection:
                out[frame_number] = indiv
                kept_frame_numbers.append(frame_number)

        h, w, _ = self.frames[0].shape
        final_ball_coords_img_all = estimate_ball_positions(
            ball_coords_image_all,
            filter=self.filter_ball_detections,
            threshold=0.1 * w,
            debug=self.debug,
        )
        final_ball_coords_all = estimate_ball_positions(
            ball_coords_all,
            filter=False,
            debug=self.debug,
        )
        final_ball_coords_all = [
            final_ball_coords_all[i] if final_ball_coords_img_all[i] is not None else None
            for i in range(len(final_ball_coords_img_all))
        ]

        df = pd.DataFrame(out).T
        if len(df) > 0:
            ball_series_real = pd.Series(
                [x if x is not None else np.nan for x in final_ball_coords_all],
                index=frame_keys,
            )
            ball_series_img = pd.Series(
                [x if x is not None else np.nan for x in final_ball_coords_img_all],
                index=frame_keys,
            )
            df["Ball"] = ball_series_real.loc[df.index]
            df["Ball_video"] = ball_series_img.loc[df.index]

            if self.use_teams:
                sparse = [
                    c
                    for c in df.columns
                    if "Ball" not in c and df[c].notna().sum() < 0.01 * len(df)
                ]
                df = df.drop(columns=sparse)
        return df
