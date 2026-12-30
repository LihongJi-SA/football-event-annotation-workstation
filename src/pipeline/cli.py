import json
import re
import traceback
import warnings
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from .coordinate_model import CoordinateModel
from .video_files import existing_json_outputs, find_videos, output_paths
from .video_runner import process_video


def _previous_clip_homography(video_path, json_dir, json_prefix):
    match = re.match(r"^(.*)_(\d+)$", video_path.stem)
    if match is None:
        return None
    prefix = match.group(1)
    number_text = match.group(2)
    if int(number_text) <= 0:
        return None
    previous_number = int(number_text) - 1
    previous_stem = f"{prefix}_{previous_number:0{len(number_text)}d}"
    candidates = []
    if json_prefix:
        suffix = json_prefix[len(video_path.stem) :] if json_prefix.startswith(video_path.stem) else "_"
        candidates.append(Path(json_dir) / f"{previous_stem}{suffix}raw_coordinates.json")
    else:
        candidates.append(Path(json_dir).parent / previous_stem / "raw_coordinates.json")
        candidates.append(Path(json_dir) / f"{previous_stem}_raw_coordinates.json")
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            with candidate.open("r", encoding="utf-8") as reader:
                raw = json.load(reader)
            if not isinstance(raw, dict) or not raw:
                continue
            last_key = max(raw, key=lambda key: int(str(key).strip()))
            values = raw[last_key].get("Homography")
            if values is None or len(values) != 9:
                continue
            flip = np.array(
                [[1.0, 0.0, 0.0], [0.0, -1.0, 68.0], [0.0, 0.0, 1.0]], dtype=np.float64
            )
            matrix = flip @ np.asarray(values, dtype=np.float64).reshape(3, 3)
            scale = float(np.max(np.abs(matrix)))
            if np.isfinite(matrix).all() and scale > 1e-12:
                return matrix / scale
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue
    return None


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
    previous_stem: str | None = None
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
                previous_stem = None
                continue
        if len(videos) > 1:
            print(f"[{index}/{len(videos)}] {video_path.name}")
        initial_homography = None
        if model is not None and previous_stem is not None:
            current_match = re.match(r"^(.*)_(\d+)$", video_path.stem)
            previous_match = re.match(r"^(.*)_(\d+)$", previous_stem)
            if (
                current_match is not None
                and previous_match is not None
                and current_match.group(1) == previous_match.group(1)
                and int(current_match.group(2)) == int(previous_match.group(2)) + 1
            ):
                initial_homography = getattr(model, "last_calibration", None)
        if initial_homography is None:
            initial_homography = _previous_clip_homography(video_path, json_dir, json_prefix)
        try:
            if model is None:
                model = CoordinateModel(tracking=not args.no_tracking)
            else:
                model.reset_tracker()
            process_video(video_path, args, model, initial_homography=initial_homography)
            previous_stem = video_path.stem
        except Exception:
            if len(videos) == 1:
                raise
            traceback.print_exc()
            print(f"failed: {video_path.name}")
            failed.append(video_path.name)
            previous_stem = None
    if failed:
        raise SystemExit(f"{len(failed)} video(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
