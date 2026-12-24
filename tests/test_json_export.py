from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from app.annotation.event_model import EventRecord
from app.annotation.event_service import EventService
from app.annotation.schema import load_event_schema
from app.annotation.templates import TemplateManager
from app.core.paths import CONFIG_DIR
from app.export.json_export import (
    EXPORT_FORMAT,
    EXPORT_FORMAT_VERSION,
    JsonExportError,
    export_events_json,
)


@pytest.fixture
def schema():
    return load_event_schema()


@pytest.fixture
def service(tmp_path: Path, schema) -> EventService:
    templates_path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", templates_path)
    return EventService.open(
        tmp_path / "export.sqlite",
        schema=schema,
        templates=TemplateManager(schema, templates_path),
        project_name="Export Test",
    )


def valid_pass(**overrides) -> EventRecord:
    values = dict(
        half=1,
        match_time_ms=20_000,
        event_type="pass",
        team=1,
        from_player=7,
        from_x=20.0,
        from_y=30.0,
    )
    values.update(overrides)
    return EventRecord(**values)


def test_json_export_preserves_fields_precision_metadata_and_is_deterministic(
    service: EventService, tmp_path: Path
) -> None:
    created = service.create_event(
        valid_pass(
            half=2,
            match_time_ms=97 * 60_000 + 49_000,
            team=2,
            from_player=7,
            from_x=12.123456789012345,
            from_y=30.987654321098765,
            to_player=11,
            to_x=40.50000000000001,
            to_y=22.25,
            extra={"note": "左路传中", "custom_metric": 1.25, "flag": True},
        )
    )
    shot = service.create_event(
        valid_pass(
            half=2,
            match_time_ms=98 * 60_000,
            event_type="shot",
            team=2,
            from_player=9,
            from_x=90.0,
            from_y=30.0,
            score=1,
        )
    )

    first_path = tmp_path / "events.json"
    second_path = tmp_path / "events-again.json"
    assert service.export_json(first_path) == 2
    assert service.export_json(second_path) == 2
    assert first_path.read_bytes() == second_path.read_bytes()

    document = json.loads(first_path.read_text(encoding="utf-8"))
    assert document["format"] == EXPORT_FORMAT
    assert document["format_version"] == EXPORT_FORMAT_VERSION
    assert document["schema_version"] == service.schema.schema_version
    assert document["event_count"] == 2
    coordinate_system = document["coordinate_system"]
    assert coordinate_system["unit"] == "m"
    assert coordinate_system["pitch_dimensions_m"] == {"length": 105.0, "width": 68.0}
    assert "top-left" in coordinate_system["origin"]
    assert "0 to 105" in coordinate_system["x_axis"]
    assert "0 to 68" in coordinate_system["y_axis"]
    time_convention = document["time_convention"]
    assert time_convention == {
        "time": "match-clock display text MM:SS",
        "match_time_ms": "exact integer milliseconds (source of truth)",
        "legacy_csv_time": "MM.SS",
    }
    assert first_path.read_text(encoding="utf-8").endswith("\n")

    first, second = document["events"]
    assert first["id"] == created.id
    assert first["project_id"] == service.project.id
    assert first["half"] == 2
    assert first["frame"] is None
    assert first["time"] == "97:49"
    keys = list(first.keys())
    assert keys.index("half") < keys.index("frame") < keys.index("time")
    assert keys.index("time") < keys.index("match_time_ms")
    assert first["match_time_ms"] == 97 * 60_000 + 49_000
    assert first["team"] == 2
    assert first["from"] == 7
    assert first["from_x"] == 12.123456789012345
    assert first["from_y"] == 30.987654321098765
    assert first["to"] == 11
    assert first["to_x"] == 40.50000000000001
    assert first["to_y"] == 22.25
    assert first["event"] == "pass"
    assert first["score"] is None
    assert first["extra"] == {"note": "左路传中", "custom_metric": 1.25, "flag": True}
    assert first["template_version"] == created.template_version == 3
    assert first["template_snapshot"] == created.template_snapshot
    assert first["record_version"] == created.record_version == 1
    assert first["created_at"] == created.created_at
    assert first["updated_at"] == created.updated_at
    assert first["video_context"] == {
        "elapsed_ms": None,
        "frame_index": None,
        "pts": None,
        "time_base": None,
    }
    assert second["id"] == shot.id
    assert second["event"] == "shot" and second["score"] == 1
    assert second["time"] == "98:00"


def test_json_export_rejects_invalid_events_and_unserializable_extra(
    tmp_path: Path, schema
) -> None:
    output = tmp_path / "events.json"
    output.write_text("keep-me", encoding="utf-8")

    with pytest.raises(JsonExportError) as excinfo:
        export_events_json(
            output,
            [EventRecord(half=1, match_time_ms=0, event_type="pass")],
            schema,
        )
    message = str(excinfo.value)
    assert "JSON export failed" in message
    assert "team" in message
    assert output.read_text(encoding="utf-8") == "keep-me"
    assert not output.with_name("events.json.tmp").exists()

    with pytest.raises(JsonExportError, match="only applies to"):
        export_events_json(output, [valid_pass(event_type="corner", score=1)], schema)
    with pytest.raises(JsonExportError, match="must contain only valid JSON values"):
        export_events_json(output, [valid_pass(extra={"bad": float("nan")})], schema)
    with pytest.raises(JsonExportError, match="must contain only valid JSON values"):
        export_events_json(output, [valid_pass(extra={"bad": object()})], schema)
    assert output.read_text(encoding="utf-8") == "keep-me"


def test_json_export_includes_top_level_frame_between_half_and_time(service: EventService) -> None:
    created = service.create_event(valid_pass(frame_index=1234, video_elapsed_ms=1500))
    from app.export.json_export import event_to_export_dict

    exported = event_to_export_dict(created)
    keys = list(exported.keys())
    assert keys.index("half") + 1 == keys.index("frame")
    assert keys.index("frame") + 1 == keys.index("time")
    assert exported["frame"] == 1234
    assert exported["video_context"]["frame_index"] == 1234


def test_json_export_empty_project_writes_empty_document(tmp_path: Path, schema) -> None:
    output = tmp_path / "empty.json"
    assert export_events_json(output, [], schema) == 0
    document = json.loads(output.read_text(encoding="utf-8"))
    assert document["event_count"] == 0
    assert document["events"] == []
