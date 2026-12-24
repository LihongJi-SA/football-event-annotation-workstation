from pathlib import Path

from .paths import REPO_ROOT

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".ts", ".m4v"}


def find_videos(paths) -> list[Path]:
    sources = [paths] if isinstance(paths, (str, Path)) else list(paths)
    videos: list[Path] = []
    for path in sources:
        source = Path(path)
        if not source.is_absolute():
            source = REPO_ROOT / source
        if source.is_file():
            videos.append(source)
            continue
        if not source.is_dir():
            raise SystemExit(f"No such video or directory: {source}")
        found = sorted(
            p
            for p in source.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES and not p.stem.endswith("_annotated")
        )
        if not found:
            raise SystemExit(f"No videos found in {source}")
        videos.extend(found)
    return videos


def output_paths(video_path: Path, output_dir: str | None):
    if output_dir is not None:
        out_dir = Path(output_dir)
        if not out_dir.is_absolute():
            out_dir = REPO_ROOT / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / f"{video_path.stem}_annotated.mp4", out_dir, f"{video_path.stem}_"
    output_root = REPO_ROOT / "output"
    output_root.mkdir(parents=True, exist_ok=True)
    return output_root / f"{video_path.stem}_annotated.mp4", output_root / video_path.stem, ""


def existing_json_outputs(json_dir: Path, json_prefix: str) -> bool:
    raw = json_dir / f"{json_prefix}raw_coordinates.json"
    metadata = json_dir / f"{json_prefix}metadata.json"
    try:
        return (
            raw.is_file()
            and raw.stat().st_size > 0
            and metadata.is_file()
            and metadata.stat().st_size > 0
        )
    except OSError:
        return False
