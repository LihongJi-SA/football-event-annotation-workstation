from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.annotation.event_model import EventRecord
from app.annotation.schema import EventSchema
from app.annotation.validation import validate_event_record
from app.video.time_mapping import format_clock

EXPORT_FORMAT = "football-event-export"
EXPORT_FORMAT_VERSION = 1

COORDINATE_SYSTEM: dict[str, Any] = {
    "unit": "m",
    "pitch_dimensions_m": {"length": 105.0, "width": 68.0},
    "origin": "top-left of the video frame",
    "x_axis": "along the pitch length, 0 to 105 growing rightward",
    "y_axis": "across the pitch width, 0 to 68 growing downward from the top touchline",
    "note": "Values are exported unchanged; no half-based flipping is applied.",
}

TIME_CONVENTION: dict[str, str] = {
    "time": "match-clock display text MM:SS",
    "match_time_ms": "exact integer milliseconds (source of truth)",
    "legacy_csv_time": "MM.SS",
}


class JsonExportError(ValueError):
    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = tuple(errors)
        preview = "; ".join(self.errors[:8])
        if len(self.errors) > 8:
            preview += f"; ... and {len(self.errors) - 8} more"
        super().__init__(f"JSON export failed ({len(self.errors)} error(s)): {preview}")


def event_to_export_dict(record: EventRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "project_id": record.project_id,
        "half": record.half,
        "frame": record.frame_index,
        "time": format_clock(record.match_time_ms) if record.match_time_ms is not None else None,
        "match_time_ms": record.match_time_ms,
        "team": record.team,
        "from": record.from_player,
        "from_x": record.from_x,
        "from_y": record.from_y,
        "to": record.to_player,
        "to_x": record.to_x,
        "to_y": record.to_y,
        "event": record.event_type,
        "score": record.score,
        "extra": record.extra,
        "video_context": {
            "elapsed_ms": record.video_elapsed_ms,
            "frame_index": record.frame_index,
            "pts": record.video_pts,
            "time_base": record.video_time_base,
        },
        "template_version": record.template_version,
        "template_snapshot": record.template_snapshot,
        "record_version": record.record_version,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }


def build_json_export_document(
    events: Sequence[EventRecord], schema: EventSchema
) -> dict[str, Any]:
    errors: list[str] = []
    exported: list[dict[str, Any]] = []
    for index, record in enumerate(events, start=1):
        label = f"event row {index}" + (f" (id={record.id})" if record.id is not None else "")
        issues = validate_event_record(record, schema)
        if issues:
            errors.extend(f"{label}: {issue}" for issue in issues)
            continue
        exported_record = event_to_export_dict(record)
        try:
            json.dumps(exported_record, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            errors.append(f"{label}: additional attributes cannot be serialized as JSON: {exc}")
            continue
        exported.append(exported_record)
    if errors:
        raise JsonExportError(errors)
    return {
        "format": EXPORT_FORMAT,
        "format_version": EXPORT_FORMAT_VERSION,
        "schema_version": schema.schema_version,
        "coordinate_system": COORDINATE_SYSTEM,
        "time_convention": TIME_CONVENTION,
        "event_count": len(exported),
        "events": exported,
    }


def export_events_json(
    path: str | Path,
    events: Sequence[EventRecord],
    schema: EventSchema,
) -> int:
    document = build_json_export_document(events, schema)
    try:
        text = json.dumps(
            document,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise JsonExportError([f"cannot serialize export document: {exc}"]) from exc

    json_path = Path(path)
    temp_path = json_path.with_name(json_path.name + ".tmp")
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.write("\n")
        os.replace(temp_path, json_path)
    except OSError as exc:
        raise JsonExportError([f"cannot write file: {exc}"]) from exc
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
    return len(document["events"])
