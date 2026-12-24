import traceback
import warnings
from argparse import ArgumentParser

warnings.filterwarnings("ignore")

from .coordinate_model import CoordinateModel
from .video_files import existing_json_outputs, find_videos, output_paths
from .video_runner import process_video


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "--video_path",
        type=str,
        nargs="+",
        required=True,
        help="one or more video files or folders of videos to process in order; "
        "relative paths are resolved against the repository root; "
        "the models are loaded once for the whole batch",
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--no_tracking",
        action="store_true",
        help="one id per detection per frame instead of track ids",
    )
    parser.add_argument(
        "--no_teams",
        action="store_true",
        help="skip team clustering, id merging and gap interpolation",
    )
    parser.add_argument(
        "--save_json",
        action="store_true",
        help="also write the raw/processed coordinate JSON files",
    )
    parser.add_argument(
        "--no_data_json",
        action="store_true",
        help="with --save_json, skip raw_data.json and processed_data.json",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="write <stem>_annotated.mp4 directly into this folder",
    )
    parser.add_argument(
        "--no_video",
        action="store_true",
        help="skip rendering and writing the annotated video; requires --save_json",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="skip videos whose annotated output already exists",
    )
    args = parser.parse_args()
    if args.no_video and not args.save_json:
        parser.error("--no_video requires --save_json")
    if args.no_tracking and not args.no_teams:
        print("tracking is off, so team clustering and id merging are off too")
        args.no_teams = True

    videos = find_videos(args.video_path)
    model: CoordinateModel | None = None
    failed: list[str] = []
    for index, video_path in enumerate(videos, 1):
        annotated_path, json_dir, json_prefix = output_paths(video_path, args.output_dir)
        if args.skip_existing:
            if args.no_video:
                skip = existing_json_outputs(json_dir, json_prefix)
                skip_message = f"{video_path.name}: coordinate JSON outputs already exist"
            else:
                skip = annotated_path.exists() and annotated_path.stat().st_size > 0
                skip_message = f"{video_path.name}: {annotated_path} already exists"
            if skip:
                print(f"Skipping {skip_message}")
                continue
        if len(videos) > 1:
            print(f"[{index}/{len(videos)}] {video_path.name}")
        try:
            if model is None:
                model = CoordinateModel(tracking=not args.no_tracking)
            else:
                model.reset_tracker()
            process_video(video_path, args, model)
        except Exception:
            if len(videos) == 1:
                raise
            traceback.print_exc()
            print(f"failed: {video_path.name}")
            failed.append(video_path.name)
    if failed:
        raise SystemExit(f"{len(failed)} video(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
