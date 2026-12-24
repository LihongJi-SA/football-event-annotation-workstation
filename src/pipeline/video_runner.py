import json

from . import video_io
from .annotated_video import render_annotated_video
from .coordinate_model import CoordinateModel
from .postprocessing.processor import Processor
from .video_files import output_paths


def process_video(video_path, args, model: CoordinateModel):
    annotated_path, json_dir, json_prefix = output_paths(video_path, args.output_dir)

    frames, fps = video_io.read_video(str(video_path), args.fps)

    coordinates = model.get_coordinates(
        frames,
        fps,
        num_homography=1,
        num_keypoint_detection=3,
        calibration=True,
        tracking=not args.no_tracking,
    )

    print("Processing Data")

    processor = Processor(
        coordinates,
        frames,
        fps,
        filter_ball_detections=False,
        use_teams=not args.no_teams,
    )
    df, team_mapping = processor.process_data(smooth=False)
    if args.save_json:
        json_dir.mkdir(parents=True, exist_ok=True)
        with open(json_dir / f"{json_prefix}raw_coordinates.json", "w") as f:
            json.dump(coordinates, f, default=float)
        with open(json_dir / f"{json_prefix}metadata.json", "w") as f:
            json.dump(
                {
                    "fps": fps,
                    "team_mapping": team_mapping,
                    "tracking": not args.no_tracking,
                    "teams": not args.no_teams,
                },
                f,
                default=str,
            )
        if not getattr(args, "no_data_json", False):
            df.to_json(json_dir / f"{json_prefix}raw_data.json", orient="records")
            processor.format_data(df).to_json(
                json_dir / f"{json_prefix}processed_data.json", orient="records"
            )

    player_coordinates = sum(
        sum(
            1
            for item in frame.get("Coordinates", {}).get(name, {}).values()
            if item.get("Transformed_Coordinates") is not None
        )
        for frame in coordinates.values()
        for name in ("Player", "Goalkeeper")
    )
    ball_coordinates = sum(
        1
        for frame in coordinates.values()
        for item in frame.get("Coordinates", {}).get("Ball", {}).values()
        if item.get("Transformed_Coordinates") is not None
    )
    print(
        "summary: "
        f"frames={len(frames)} fps={fps} drawn={len(df)} "
        f"player_coordinates={player_coordinates} ball_coordinates={ball_coordinates} "
        f"team_ids={len(team_mapping)} tracking={int(not args.no_tracking)} teams={int(not args.no_teams)}"
    )

    if args.no_video:
        print("Data saved to", json_dir / f"{json_prefix}raw_coordinates.json")
        return

    render_annotated_video(frames, df, coordinates, team_mapping, annotated_path, fps)
