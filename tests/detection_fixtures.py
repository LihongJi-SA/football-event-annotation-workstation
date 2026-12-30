from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_METADATA: dict[str, Any] = {
    "fps": 30,
    "team_mapping": {},
    "tracking": True,
    "teams": False,
}


def detection_entry(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    confidence: float | None = 0.9,
    pitch: tuple[float, float] | None = (52.4, 31.8),
    bottom_center: tuple[float, float] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {"BBox": [x1, y1, x2, y2]}
    if confidence is not None:
        entry["Confidence"] = confidence
    if pitch is None:
        entry["Transformed_Coordinates"] = None
        entry["Image_Bottom_center"] = (
            list(bottom_center) if bottom_center is not None else [(x1 + x2) / 2.0, float(y2)]
        )
    else:
        entry["Transformed_Coordinates"] = [float(pitch[0]), float(pitch[1])]
    return entry


_UNSET = object()


def reference_frame(
    coordinates: dict[str, dict[str, Any]] | None = None,
    *,
    time: str = "00:00",
    keypoints: dict[str, Any] | None = None,
    boundaries: list[Any] | None = None,
    homography: Any = _UNSET,
) -> dict[str, Any]:
    frame: dict[str, Any] = {
        "Coordinates": coordinates if coordinates is not None else {},
        "Time": time,
        "Keypoints": keypoints if keypoints is not None else {},
        "Boundaries": boundaries if boundaries is not None else [None, None, None, None],
    }
    if homography is not _UNSET:
        frame["Homography"] = homography
    return frame


def write_detection_file(
    directory: Path,
    frames: dict[Any, Any],
    *,
    filename: str = "raw_coordinates.json",
    include_metadata: bool = True,
    metadata_filename: str = "metadata.json",
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path | None]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / filename
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(frames, handle)
    metadata_path: Path | None = None
    if include_metadata:
        metadata_path = directory / metadata_filename
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(DEFAULT_METADATA if metadata is None else metadata, handle)
    return (json_path, metadata_path)


def sample_reference_frames() -> dict[int, dict[str, Any]]:
    return {
        0: reference_frame(
            {
                "Player": {
                    7: detection_entry(100, 200, 140, 300, confidence=0.91, pitch=(52.4, 31.8)),
                    3: detection_entry(
                        10,
                        20,
                        30,
                        60,
                        confidence=0.7,
                        pitch=None,
                        bottom_center=(20.0, 60.0),
                    ),
                },
                "Goalkeeper": {
                    1: detection_entry(500, 250, 560, 340, confidence=0.88, pitch=(98.5, 34.0)),
                },
                "Ball": {
                    0: detection_entry(320, 400, 330, 410, confidence=0.61, pitch=(48.2, 22.9)),
                },
            },
            time="00:00",
            keypoints={"top_left": [0, 0]},
            boundaries=[[0, 68], [0, 0], [105, 0], [105, 68]],
        ),
        2: reference_frame({}, time="00:00"),
        10: reference_frame(
            {
                "Player": {
                    7: detection_entry(120, 210, 160, 310, confidence=0.93, pitch=(60.0, 20.0)),
                },
            },
            time="00:01",
        ),
    }
