from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from app.detection.detection_loader import find_detection_metadata_path
from app.project_config import PROJECT_DATA_DIRNAME

PROJECT_DETECTION_FILENAME = "raw_coordinates.json"
PROJECT_METADATA_FILENAME = "metadata.json"
PROJECT_DATABASE_SUFFIXES = (".sqlite", ".sqlite3", ".db")
PROJECT_VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".avi", ".m4v")
STRUCTURED_INPUT_DIRNAME = "input"
STRUCTURED_OUTPUT_DIRNAME = "output"
STRUCTURED_DATABASE_FILENAME = "project.sqlite"
STRUCTURED_DATABASE_DIRNAME = PROJECT_DATA_DIRNAME
STRUCTURED_VIDEO_PARTS = ("input", "videos")
STRUCTURED_EVENT_PARTS = ("input", "events")
STRUCTURED_DETECTION_DIRS = (
    ("input", "detections"),
    ("output", "annotation", "first_half"),
    ("output", "annotation", "second_half"),
    ("output", "annotation"),
    ("input",),
)
FIRST_HALF_VIDEO_MARKERS = (
    "上半场",
    "上半",
    "first_half",
    "first half",
    "first-half",
    "1st_half",
    "1st half",
    "1st-half",
)
SECOND_HALF_VIDEO_MARKERS = (
    "下半场",
    "下半",
    "second_half",
    "second half",
    "second-half",
    "2nd_half",
    "2nd half",
    "2nd-half",
)
HALF_NAMES = {1: "first_half", 2: "second_half"}


class ProjectAssetError(ValueError):
    pass


def is_structured_project_root(project_root: str | Path) -> bool:
    root = Path(project_root)
    return (
        root.is_dir()
        and (root / STRUCTURED_INPUT_DIRNAME).is_dir()
        and (root / STRUCTURED_OUTPUT_DIRNAME).is_dir()
    )


def project_root_for(project_path: str | Path) -> Path:
    resolved = Path(project_path).resolve()
    parent = resolved.parent
    if parent.name == STRUCTURED_DATABASE_DIRNAME and is_structured_project_root(parent.parent):
        return parent.parent
    if (
        parent.name == "events"
        and parent.parent.name == "input"
        and is_structured_project_root(parent.parent.parent)
    ):
        return parent.parent.parent
    if (
        parent.name == "annotation"
        and parent.parent.name == "output"
        and is_structured_project_root(parent.parent.parent)
    ):
        return parent.parent.parent
    return parent


def sanitize_project_filename(name: str) -> str:
    invalid = set('<>:"/\\|?*')
    cleaned = "".join("_" if ch in invalid or ord(ch) < 32 else ch for ch in name).strip()
    cleaned = cleaned.rstrip(". ")
    return cleaned or "project"


def project_events_csv_path(project_root: str | Path, project_name: str) -> Path:
    root = Path(project_root)
    safe_name = sanitize_project_filename(project_name or root.name or "project")
    if is_structured_project_root(root):
        events_dir = root.joinpath(*STRUCTURED_EVENT_PARTS)
        candidates = _events_csv_candidates(events_dir)
        if len(candidates) == 1:
            return candidates[0]
        return events_dir / f"{safe_name}-event-data.csv"
    return root / f"{safe_name}-events-autosave.csv"


def _resolve_database_candidates(root: Path, candidates: list[Path]) -> Path | None:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    preferred = [path for path in candidates if path.stem == root.name]
    if len(preferred) == 1:
        return preferred[0]
    preferred = [path for path in candidates if path.stem == "project"]
    if len(preferred) == 1:
        return preferred[0]
    names = ", ".join(path.name for path in candidates)
    raise ProjectAssetError(
        f"Multiple project databases found in {root}: {names}. Keep one database per project root."
    )


def _database_candidates(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in PROJECT_DATABASE_SUFFIXES
    )


def find_project_database(project_root: str | Path) -> Path | None:
    root = Path(project_root)
    if not root.is_dir():
        return None
    direct = _database_candidates(root)
    if direct:
        return _resolve_database_candidates(root, direct)
    if not is_structured_project_root(root):
        return None
    data_dir = root / STRUCTURED_DATABASE_DIRNAME
    if data_dir.is_dir():
        found = _database_candidates(data_dir)
        if found:
            return _resolve_database_candidates(root, found)
    events_dir = root.joinpath(*STRUCTURED_EVENT_PARTS)
    if events_dir.is_dir():
        found = _database_candidates(events_dir)
        if found:
            return _resolve_database_candidates(root, found)
    legacy_dir = root / STRUCTURED_OUTPUT_DIRNAME / "annotation"
    if legacy_dir.is_dir():
        legacy = _database_candidates(legacy_dir)
        if legacy:
            return _resolve_database_candidates(root, legacy)
    return None


def default_project_database_path(project_root: str | Path) -> Path:
    root = Path(project_root)
    existing = find_project_database(root)
    if existing is not None:
        return existing
    if is_structured_project_root(root):
        return root / STRUCTURED_DATABASE_DIRNAME / STRUCTURED_DATABASE_FILENAME
    stem = root.name or "project"
    return root / f"{stem}.sqlite"


def _detection_in_directory(directory: Path) -> Path | None:
    if not directory.is_dir():
        return None
    canonical = directory / PROJECT_DETECTION_FILENAME
    if canonical.is_file():
        return canonical
    for candidate in sorted(directory.glob("*_raw_coordinates.json")):
        if candidate.is_file():
            return candidate
    return None


def find_project_detection(project_root: str | Path, half: int | None = None) -> Path | None:
    root = Path(project_root)
    canonical = root / PROJECT_DETECTION_FILENAME
    if canonical.is_file():
        return canonical
    prefixed = sorted(root.glob("*_raw_coordinates.json"))
    for candidate in prefixed:
        if candidate.is_file():
            return candidate
    if not is_structured_project_root(root):
        return None
    if half in (1, 2):
        candidate_dirs = (
            ("input", "detections"),
            ("output", "annotation", HALF_NAMES[half]),
            ("output", "annotation"),
            ("input",),
        )
    else:
        candidate_dirs = STRUCTURED_DETECTION_DIRS
    seen: set[Path] = set()
    for parts in candidate_dirs:
        directory = root.joinpath(*parts)
        resolved = directory.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        found = _detection_in_directory(directory)
        if found is not None:
            return found
    return None


def discover_project_videos(project_root: str | Path) -> dict[int, Path]:
    root = Path(project_root)
    if not root.is_dir():
        return {}
    candidates = sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in PROJECT_VIDEO_SUFFIXES
    )
    if len(candidates) == 1:
        return {1: candidates[0]}
    if candidates:
        return {}
    if not is_structured_project_root(root):
        return {}
    video_dir = root.joinpath(*STRUCTURED_VIDEO_PARTS)
    if not video_dir.is_dir():
        return {}
    structured_candidates = sorted(
        path
        for path in video_dir.iterdir()
        if path.is_file() and path.suffix.lower() in PROJECT_VIDEO_SUFFIXES
    )
    if len(structured_candidates) == 1:
        return {1: structured_candidates[0]}
    if not structured_candidates:
        return {}
    first_half = [
        path
        for path in structured_candidates
        if any(marker in path.name.casefold() for marker in FIRST_HALF_VIDEO_MARKERS)
    ]
    second_half = [
        path
        for path in structured_candidates
        if path not in first_half
        and any(marker in path.name.casefold() for marker in SECOND_HALF_VIDEO_MARKERS)
    ]
    if len(first_half) == 1 and len(second_half) == 1:
        return {1: first_half[0], 2: second_half[0]}
    if not first_half and not second_half and len(structured_candidates) == 2:
        return {1: structured_candidates[0], 2: structured_candidates[1]}
    if len(first_half) == 1:
        return {1: first_half[0]}
    return {}


def find_project_video(project_root: str | Path, half: int | None = None) -> Path | None:
    videos = discover_project_videos(project_root)
    if not videos:
        return None
    if half in (1, 2):
        return videos.get(half)
    return videos.get(1) or videos.get(min(videos))


def _events_csv_candidates(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".csv"
    )


def find_project_events_csv(project_root: str | Path) -> Path | None:
    root = Path(project_root)
    if not is_structured_project_root(root):
        return None
    candidates = _events_csv_candidates(root.joinpath(*STRUCTURED_EVENT_PARTS))
    if len(candidates) == 1:
        return candidates[0]
    return None


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(handle)
    temp_path = Path(temp_name)
    try:
        shutil.copyfile(source, temp_path)
        os.replace(temp_path, destination)
    except OSError as exc:
        temp_path.unlink(missing_ok=True)
        raise ProjectAssetError(
            f"Cannot copy detection asset {source} to {destination}: {exc}"
        ) from exc


def copy_detection_assets(source_json: str | Path, project_root: str | Path) -> Path:
    source = Path(source_json)
    if not source.is_file():
        raise ProjectAssetError(f"Raw coordinates file not found: {source}")
    root = Path(project_root)
    if is_structured_project_root(root):
        root.joinpath(*STRUCTURED_DETECTION_DIRS[0]).mkdir(parents=True, exist_ok=True)
        destination_dir = root.joinpath(*STRUCTURED_DETECTION_DIRS[0])
    else:
        root.mkdir(parents=True, exist_ok=True)
        destination_dir = root
    destination = destination_dir / PROJECT_DETECTION_FILENAME
    metadata_source = find_detection_metadata_path(source)
    metadata_destination = destination_dir / PROJECT_METADATA_FILENAME

    if source.resolve() != destination.resolve():
        _atomic_copy(source, destination)
    if metadata_source is not None and metadata_source.resolve() != metadata_destination.resolve():
        _atomic_copy(metadata_source, metadata_destination)
    return destination
