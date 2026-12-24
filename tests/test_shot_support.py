from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from app.annotation.event_model import EventRecord
from app.annotation.event_service import EventService
from app.annotation.schema import load_event_schema
from app.annotation.templates import TemplateManager
from app.annotation.validation import validate_event_record
from app.core.paths import CONFIG_DIR
from app.detection.coordinate_service import DetectionDragPayload
from app.export.csv_export import CsvExportError, export_legacy_csv
from app.export.shot_json import (
    ShotJsonError,
    build_shot_json_document,
    export_shot_json,
    parse_shot_json_file,
    parse_shot_json_text,
    shot_entry_from_record,
)
from app.ui.event_editor import (
    CoordinateListWidget,
    CoordinatePairWidget,
    EventEditorWidget,
    VideoFrameContext,
)


@pytest.fixture
def schema():
    return load_event_schema()


@pytest.fixture
def config_paths(tmp_path: Path):
    schema_path = tmp_path / "event_schema.json"
    templates_path = tmp_path / "event_templates.json"
    shutil.copyfile(CONFIG_DIR / "event_schema.json", schema_path)
    shutil.copyfile(CONFIG_DIR / "event_templates.json", templates_path)
    return schema_path, templates_path


@pytest.fixture
def service(tmp_path: Path, schema, config_paths) -> EventService:
    _, templates_path = config_paths
    return EventService.open(
        tmp_path / "project.db",
        schema=schema,
        templates=TemplateManager(schema, templates_path),
        project_name="Shot match",
    )


def shot_extras(**overrides):
    values = {
        "goalkeeper_x": 3.5,
        "goalkeeper_y": 36.1,
        "defenders": [[18.3, 45.3], [14.6, 42.1]],
        "teammates": [[25.0, 30.0]],
        "shot_body_part": "Right Foot",
        "play_pattern": "Regular Play",
        "shot_technique": "Normal",
        "shot_first_time": True,
        "under_pressure": False,
    }
    values.update(overrides)
    return values


def shot_record(**overrides) -> EventRecord:
    values: dict[str, object] = {
        "half": 1,
        "match_time_ms": 23 * 60_000 + 15_000,
        "event_type": "shot",
        "team": 2,
        "from_player": 11,
        "from_x": 20.0,
        "from_y": 41.8,
        "score": 0,
        "extra": shot_extras(),
    }
    values.update(overrides)
    return EventRecord(**values)


def pass_record(**overrides) -> EventRecord:
    values: dict[str, object] = {
        "half": 1,
        "match_time_ms": 20_000,
        "event_type": "pass",
        "team": 1,
        "from_player": 7,
        "from_x": 20.0,
        "from_y": 30.0,
    }
    values.update(overrides)
    return EventRecord(**values)


def make_editor(qtbot) -> EventEditorWidget:
    schema = load_event_schema()
    manager = TemplateManager(schema, CONFIG_DIR / "event_templates.json")
    editor = EventEditorWidget(schema, manager)
    qtbot.addWidget(editor)
    return editor


def frame_context(*, half: int = 1, match_time_ms: int = 23 * 60_000 + 15_000) -> VideoFrameContext:
    return VideoFrameContext(
        half=half,
        match_time_ms=match_time_ms,
        elapsed_ms=match_time_ms,
        frame_index=100,
        pts=100,
        time_base="1/30",
    )


def detection_payload(
    *, pitch: tuple[float, float] | None = (52.5, 31.0), source_id: str = "7"
) -> DetectionDragPayload:
    return DetectionDragPayload(
        frame_index=0,
        detection_id=f"player:{source_id}",
        kind="player",
        source_id=source_id,
        bbox=(8.0, 8.0, 24.0, 32.0),
        confidence=0.91,
        pitch_coordinates=pitch,
        image_bottom_center=(16.0, 32.0),
        half=1,
        match_time_ms=0,
    )


def test_shot_schema_defines_annotation_fields_and_choices(schema) -> None:
    assert schema.field("goalkeeper_coordinates").field_type == "coordinate"
    assert schema.field("goalkeeper_coordinates").components == (
        "goalkeeper_x",
        "goalkeeper_y",
    )
    assert schema.field("defenders").field_type == "coordinate_list"
    assert schema.field("teammates").field_type == "coordinate_list"
    assert schema.field("defenders").bounds == (105.0, 68.0)
    assert schema.field("shot_body_part").choices == (
        "Head",
        "Left Foot",
        "Other",
        "Right Foot",
    )
    assert schema.field("play_pattern").choices == (
        "From Corner",
        "From Counter",
        "From Free Kick",
        "From Goal Kick",
        "From Keeper",
        "From Kick Off",
        "From Throw In",
        "Other",
        "Regular Play",
    )
    assert schema.field("shot_technique").choices == (
        "Backheel",
        "Diving Header",
        "Half Volley",
        "Lob",
        "Normal",
        "Overhead Kick",
        "Volley",
    )
    for name in (
        "defenders",
        "teammates",
        "shot_body_part",
        "play_pattern",
        "shot_technique",
        "shot_first_time",
        "under_pressure",
    ):
        assert schema.field(name).constraints["allowed_event_types"] == ["shot"]
        assert schema.field(name).nullable is True


def test_event_record_extension_coordinates_and_lists_roundtrip(schema) -> None:
    record = EventRecord(half=1, match_time_ms=1000, event_type="shot", team=2)
    record = record.set_values({"goalkeeper_coordinates": (3.5, 36.1)})
    assert record.get_value("goalkeeper_coordinates") == (3.5, 36.1)
    assert record.extra == {"goalkeeper_x": 3.5, "goalkeeper_y": 36.1}
    assert record.has_partial_coordinates() == []

    record = record.set_values({"defenders": [[10.0, 20.0], [11.5, 21.5]]})
    assert record.get_value("defenders") == [[10.0, 20.0], [11.5, 21.5]]
    assert record.get_value("teammates") is None

    partial = record.set_values({"goalkeeper_y": None})
    assert partial.has_partial_coordinates() == ["goalkeeper_coordinates"]
    cleared = record.set_values({"goalkeeper_coordinates": None})
    assert cleared.get_value("goalkeeper_coordinates") is None
    assert "goalkeeper_x" not in (cleared.extra or {})
    assert "goalkeeper_y" not in (cleared.extra or {})

    restored = EventRecord.from_dict(record.to_dict())
    assert restored == record
    assert validate_event_record(restored, schema) == []


def test_validation_rejects_wrong_event_type_bad_values_and_partial_coords(schema) -> None:
    pass_with_shot_fields = pass_record(extra={"defenders": [[10.0, 20.0]]})
    messages = [str(issue) for issue in validate_event_record(pass_with_shot_fields, schema)]
    assert any("defenders" in message and "only applies to shot" in message for message in messages)

    bad_choice = shot_record(extra=shot_extras(shot_body_part="Chest"))
    assert any(
        "shot_body_part" in str(issue) for issue in validate_event_record(bad_choice, schema)
    )

    out_of_bounds = shot_record(extra=shot_extras(defenders=[[110.0, 20.0]]))
    messages = [str(issue) for issue in validate_event_record(out_of_bounds, schema)]
    assert any("defenders" in message and "within 0..105" in message for message in messages)

    bad_list = shot_record(extra=shot_extras(teammates="not a list"))
    assert any("teammates" in str(issue) for issue in validate_event_record(bad_list, schema))

    partial = shot_record(extra=shot_extras(goalkeeper_y=None))
    messages = [str(issue) for issue in validate_event_record(partial, schema)]
    assert any(
        "goalkeeper_coordinates" in message and "both x and y" in message for message in messages
    )

    negative = shot_record(extra=shot_extras(under_pressure=None))
    assert validate_event_record(negative, schema) == []


def test_shot_editor_renders_and_saves_annotation_fields(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context(), event_type="shot")
    assert editor.current_record().score == 0
    assert editor.field_widget("score").currentData() == 0
    assert editor.field_names_visible() == [
        "half",
        "frame",
        "time",
        "team",
        "from",
        "from_coordinates",
        "score",
        "goalkeeper_coordinates",
        "defenders",
        "teammates",
        "shot_body_part",
        "play_pattern",
        "shot_technique",
        "shot_first_time",
        "under_pressure",
    ]
    assert isinstance(editor.coordinate_widget("goalkeeper_coordinates"), CoordinatePairWidget)
    defenders_widget = editor.coordinate_list_widget("defenders")
    teammates_widget = editor.coordinate_list_widget("teammates")
    assert isinstance(defenders_widget, CoordinateListWidget)
    assert isinstance(teammates_widget, CoordinateListWidget)
    assert defenders_widget.row_count() == 0
    assert editor.badge_text("defenders") == "manual"

    team = editor.field_widget("team")
    assert team is not None and team.findData(2) >= 0
    team.setCurrentIndex(team.findData(2))
    from_widget = editor.field_widget("from")
    assert from_widget is not None
    from_widget.setText("11")
    coords = editor.coordinate_widget("from_coordinates")
    assert coords is not None
    coords.x_edit.setText("20")
    coords.y_edit.setText("41.8")

    gk = editor.coordinate_widget("goalkeeper_coordinates")
    assert gk is not None
    gk.x_edit.setText("3.5")
    gk.y_edit.setText("36.1")

    defenders_widget.add_row("18.3", "45.3")
    defenders_widget.add_row("14.6", "42.1")
    teammates_widget.add_row("25", "30")

    def set_choice(name: str, value: object) -> None:
        widget = editor.field_widget(name)
        assert widget is not None
        index = widget.findData(value)
        assert index >= 0
        widget.setCurrentIndex(index)

    set_choice("shot_body_part", "Right Foot")
    set_choice("play_pattern", "Regular Play")
    set_choice("shot_technique", "Normal")
    set_choice("shot_first_time", True)
    set_choice("under_pressure", False)
    set_choice("score", 1)

    assert editor.validate_draft() == []
    draft = editor.current_record()
    assert draft.get_value("goalkeeper_coordinates") == (3.5, 36.1)
    assert draft.get_value("defenders") == [[18.3, 45.3], [14.6, 42.1]]
    assert draft.get_value("teammates") == [[25.0, 30.0]]
    assert draft.get_value("shot_body_part") == "Right Foot"
    assert draft.get_value("play_pattern") == "Regular Play"
    assert draft.get_value("shot_technique") == "Normal"
    assert draft.get_value("shot_first_time") is True
    assert draft.get_value("under_pressure") is False
    assert draft.score == 1

    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)
    editor.save_button.click()
    assert len(saved) == 1
    assert saved[0].event_type == "shot"
    assert saved[0].get_value("goalkeeper_coordinates") == (3.5, 36.1)
    assert saved[0].get_value("defenders") == [[18.3, 45.3], [14.6, 42.1]]

    editor.start_new_event(context=frame_context(), event_type="shot")
    fresh = editor.current_record()
    assert fresh.score == 0
    assert fresh.get_value("goalkeeper_coordinates") is None
    assert fresh.get_value("defenders") is None
    assert fresh.get_value("shot_body_part") is None
    assert fresh.get_value("shot_first_time") is None
    assert editor.coordinate_list_widget("defenders").row_count() == 0


def test_coordinate_list_validation_removal_and_detection_drop_append(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context(), event_type="shot")
    defenders = editor.coordinate_list_widget("defenders")
    assert defenders is not None
    messages: list[str] = []
    editor.statusMessage.connect(messages.append)

    defenders.add_row("10", "")
    assert "requires both x and y" in editor.field_error_text("defenders")
    assert editor.current_record().get_value("defenders") is None
    defenders.remove_row(0)
    assert editor.field_error_text("defenders") == ""

    defenders.add_row("110", "20")
    assert "between 0 and 105" in editor.field_error_text("defenders")
    defenders.remove_row(0)

    widget_ok = defenders.handle_mime(
        _mime_for(detection_payload(pitch=(52.5, 31.0), source_id="9"))
    )
    assert widget_ok is True
    assert editor.current_record().get_value("defenders") == [[52.5, 31.0]]
    assert defenders.row_count() == 1
    assert defenders.pairs_text() == [("52.5", "31")]
    assert any("drag-and-drop" in message for message in messages)

    assert editor.handle_detection_drop(
        "defenders", detection_payload(pitch=(60.0, 24.5), source_id="10")
    )
    assert editor.current_record().get_value("defenders") == [[52.5, 31.0], [60.0, 24.5]]
    assert defenders.row_count() == 2

    dropped = editor.handle_detection_drop(
        "goalkeeper_coordinates", detection_payload(pitch=(3.5, 36.1), source_id="1")
    )
    assert dropped is True
    record = editor.current_record()
    assert record.get_value("goalkeeper_coordinates") == (3.5, 36.1)
    assert record.extra["goalkeeper_x"] == 3.5
    assert record.extra["goalkeeper_y"] == 36.1
    assert editor.badge_text("goalkeeper_coordinates") == "manual *"

    before = editor.current_record().get_value("defenders")
    accepted = defenders.handle_mime(_mime_for(detection_payload(pitch=None, source_id="11")))
    assert accepted is False
    assert editor.current_record().get_value("defenders") == before
    assert any("no pitch coordinates" in message for message in messages)

    filled, _message = editor.fill_coordinates_from_detection((70.0, 20.0), "player:12")
    assert filled is True
    assert editor.current_record().from_x == 70.0
    assert editor.current_record().from_y == 20.0
    assert editor.current_record().get_value("defenders") == before
    assert editor.current_record().get_value("goalkeeper_coordinates") == (3.5, 36.1)


def _mime_for(payload: DetectionDragPayload):
    from PySide6.QtCore import QMimeData

    from app.detection.coordinate_service import DETECTION_MIME_TYPE

    mime = QMimeData()
    mime.setData(DETECTION_MIME_TYPE, payload.to_json_bytes())
    return mime


def test_shot_json_export_shape_order_and_blank_defaults(schema, tmp_path: Path) -> None:
    full = shot_record(
        half=1,
        match_time_ms=23 * 60_000 + 15_000,
        team=2,
        score=1,
    )
    blank_extra = shot_record(
        half=1,
        match_time_ms=32 * 60_000 + 56_000,
        team=1,
        from_player=9,
        from_x=35.7,
        from_y=19.8,
        score=None,
        extra=None,
    )
    penalty = EventRecord(
        half=2,
        match_time_ms=57 * 60_000 + 36_000,
        event_type="penalty",
        team=2,
        from_player=5,
        from_x=90.0,
        from_y=34.0,
        score=1,
    )
    pass_event = pass_record()

    document = build_shot_json_document([blank_extra, penalty, full, pass_event], schema)
    assert list(document) == ["shots"]
    assert len(document["shots"]) == 2
    assert [entry["time"] for entry in document["shots"]] == ["23:15", "32:56"]

    first = document["shots"][0]
    assert list(first) == [
        "time",
        "team",
        "score",
        "shot",
        "goalkeeper",
        "defenders",
        "teammates",
        "shot_body_part",
        "play_pattern",
        "shot_technique",
        "shot_first_time",
        "under_pressure",
    ]
    assert first == {
        "time": "23:15",
        "team": "team2",
        "score": 1,
        "shot": [20, 41.8],
        "goalkeeper": [3.5, 36.1],
        "defenders": [[18.3, 45.3], [14.6, 42.1]],
        "teammates": [[25, 30]],
        "shot_body_part": "Right Foot",
        "play_pattern": "Regular Play",
        "shot_technique": "Normal",
        "shot_first_time": True,
        "under_pressure": False,
    }
    second = document["shots"][1]
    assert "teammates" not in second
    assert second["score"] is None
    assert second["shot"] == [35.7, 19.8]
    assert second["goalkeeper"] == []
    assert second["defenders"] == []
    assert second["shot_body_part"] == ""
    assert second["play_pattern"] == ""
    assert second["shot_technique"] == ""
    assert second["shot_first_time"] is None
    assert second["under_pressure"] is None


def test_export_shot_json_is_deterministic_crlf_utf8_atomic_and_lossless(
    schema, tmp_path: Path
) -> None:
    events = [
        shot_record(half=1, match_time_ms=23 * 60_000 + 15_000, team=2),
        shot_record(
            half=1,
            match_time_ms=32 * 60_000 + 56_000,
            team=1,
            extra=None,
        ),
    ]
    path = tmp_path / "shot.json"
    assert export_shot_json(path, list(events), schema) == 2
    first_bytes = path.read_bytes()
    second_path = tmp_path / "shot-copy.json"
    assert export_shot_json(second_path, list(reversed(events)), schema) == 2
    assert second_path.read_bytes() == first_bytes
    assert not path.with_name(path.name + ".tmp").exists()
    assert first_bytes.startswith(b"{")
    assert not first_bytes.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in first_bytes
    assert b"\n" not in first_bytes.replace(b"\r\n", b"")
    assert first_bytes.endswith(b"\r\n")
    parsed = json.loads(first_bytes.decode("utf-8"))
    assert parsed == json.loads(
        json.dumps(build_shot_json_document(events, schema), ensure_ascii=False)
    )

    imported = parse_shot_json_file(path, schema)
    assert len(imported.entries) == 2
    first_entry = imported.entries[0]
    assert first_entry.time == "23:15" and first_entry.team == 2
    assert first_entry.shot_coordinates == (20.0, 41.8)
    assert first_entry.goalkeeper_coordinates == (3.5, 36.1)
    assert first_entry.defenders == ((18.3, 45.3), (14.6, 42.1))
    assert first_entry.teammates == ((25.0, 30.0),)
    assert first_entry.shot_body_part == "Right Foot"
    assert first_entry.play_pattern == "Regular Play"
    assert first_entry.shot_technique == "Normal"
    assert first_entry.shot_first_time is True
    assert first_entry.under_pressure is False
    blank_entry = imported.entries[1]
    assert blank_entry.shot_body_part is None
    assert blank_entry.defenders is None
    assert blank_entry.shot_first_time is None


def test_export_shot_json_rejects_unknown_extra_and_invalid_records_without_clobber(
    schema, tmp_path: Path
) -> None:
    path = tmp_path / "shot.json"
    path.write_text('{"shots": [{"existing": true}]}\n', encoding="utf-8")
    original = path.read_bytes()
    unknown_extra = shot_record(extra=shot_extras(note="keep me"))
    with pytest.raises(ShotJsonError, match="note"):
        export_shot_json(path, [unknown_extra], schema)
    assert path.read_bytes() == original
    assert not path.with_name(path.name + ".tmp").exists()

    invalid = shot_record(extra=shot_extras(shot_body_part="Chest"))
    with pytest.raises(ShotJsonError, match="shot_body_part"):
        export_shot_json(path, [invalid], schema)
    assert path.read_bytes() == original

    empty = tmp_path / "empty.json"
    assert export_shot_json(empty, [], schema) == 0
    assert json.loads(empty.read_text(encoding="utf-8")) == {"shots": []}


def test_parse_shot_json_blank_values_and_optional_teammates(schema) -> None:
    text = json.dumps(
        {
            "shots": [
                {
                    "time": "23:15",
                    "team": "team2",
                    "score": None,
                    "shot": [],
                    "goalkeeper": [],
                    "defenders": [],
                    "teammates": [],
                    "shot_body_part": "",
                    "play_pattern": "",
                    "shot_technique": "",
                    "shot_first_time": None,
                    "under_pressure": None,
                },
                {
                    "time": "23.32",
                    "team": "team1",
                    "score": 1,
                    "shot": [17.5, 34.9],
                    "goalkeeper": [2.6, 34.6],
                    "defenders": [16.4, 37.4],
                    "teammates": [[30, 20]],
                    "shot_body_part": "Head",
                    "play_pattern": "From Corner",
                    "shot_technique": "Volley",
                    "shot_first_time": False,
                    "under_pressure": True,
                },
            ]
        }
    )
    parsed = parse_shot_json_text(text, schema)
    assert len(parsed.entries) == 2
    blank = parsed.entries[0]
    assert blank.event_values() == {}
    assert blank.time == "23:15" and blank.team == 2
    full = parsed.entries[1]
    assert full.time == "23:32" and full.time_ms == (23 * 60 + 32) * 1000
    assert full.team == 1
    assert full.event_values() == {
        "from_coordinates": (17.5, 34.9),
        "goalkeeper_coordinates": (2.6, 34.6),
        "defenders": [[16.4, 37.4]],
        "teammates": [[30.0, 20.0]],
        "shot_body_part": "Head",
        "play_pattern": "From Corner",
        "shot_technique": "Volley",
        "shot_first_time": False,
        "under_pressure": True,
    }


def test_parse_shot_json_strict_errors_are_collected(schema) -> None:
    bad = {
        "shots": [
            "not an object",
            {"time": "bad", "team": "team3", "unknown": 1, "score": 2},
            {
                "time": "20:00",
                "team": "team1",
                "shot": [110, 20],
                "goalkeeper": [1],
                "defenders": [[10, 20], [1, 2, 3]],
                "teammates": "bad",
                "shot_body_part": "Chest",
                "play_pattern": 5,
                "shot_technique": "Normal",
                "shot_first_time": "yes",
                "under_pressure": 0,
            },
            {"time": "20:00", "team": "team1"},
        ]
    }
    with pytest.raises(ShotJsonError) as excinfo:
        parse_shot_json_text(json.dumps(bad), schema)
    errors = "\n".join(excinfo.value.errors)
    assert "entry 1: must be a JSON object" in errors
    assert "entry 2" in errors and "unknown field(s): unknown" in errors
    assert "time:" in errors
    assert "team must be 'team1' or 'team2'" in errors
    assert "score must be 0, 1, or null" in errors
    assert "shot x must be between 0 and 105 m" in errors
    assert "goalkeeper must be a pair [x, y]" in errors
    assert "defenders[2] must be a pair [x, y]" in errors
    assert "teammates must be a list of [x, y] pairs" in errors
    assert "shot_body_part must be one of" in errors
    assert "play_pattern must be text" in errors
    assert "shot_first_time must be true, false, or null" in errors
    assert "under_pressure must be true, false, or null" in errors
    assert "duplicate entry for 20:00 team1" in errors

    for payload, fragment in (
        ("not json", "invalid JSON"),
        ("[]", "top level must be a JSON object"),
        ('{"shoots": []}', "missing required 'shots' array"),
        ('{"shots": [], "extra": 1}', "unknown top-level key(s): extra"),
        ('{"shots": {}}', "'shots' must be an array"),
    ):
        with pytest.raises(ShotJsonError) as bad_exc:
            parse_shot_json_text(payload, schema)
        assert fragment in str(bad_exc.value)


def test_parse_shot_json_file_missing_and_non_utf8(tmp_path: Path, schema) -> None:
    with pytest.raises(ShotJsonError, match="cannot read file"):
        parse_shot_json_file(tmp_path / "missing.json", schema)
    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(ShotJsonError, match="not valid UTF-8"):
        parse_shot_json_file(binary, schema)


def _json_text(entries) -> str:
    return json.dumps({"shots": entries}, ensure_ascii=False, indent=2)


def test_import_shot_json_updates_matching_events_and_reports_unmatched(
    service: EventService, tmp_path: Path
) -> None:
    first = service.create_event(
        shot_record(
            half=1,
            match_time_ms=23 * 60_000 + 15_000,
            team=2,
            score=0,
            extra=None,
        )
    )
    second = service.create_event(
        shot_record(
            half=1,
            match_time_ms=23 * 60_000 + 32_000,
            team=2,
            from_x=17.5,
            from_y=34.9,
            score=0,
            extra={"defenders": [[1.0, 2.0]], "shot_body_part": "Head"},
        )
    )
    penalty = service.create_event(
        EventRecord(
            half=2,
            match_time_ms=57 * 60_000 + 36_000,
            event_type="penalty",
            team=2,
            from_player=5,
            from_x=90.0,
            from_y=34.0,
            score=1,
        )
    )
    duplicate_a = service.create_event(
        shot_record(half=2, match_time_ms=30 * 60_000, team=1, extra=None)
    )
    duplicate_b = service.create_event(
        shot_record(
            half=2,
            frame_index=1,
            match_time_ms=30 * 60_000,
            team=1,
            from_x=50.0,
            from_y=30.0,
            extra=None,
        )
    )
    unchanged = service.create_event(
        shot_record(half=2, match_time_ms=40 * 60_000, team=2, extra=None)
    )
    pass_event = service.create_event(pass_record(half=1, match_time_ms=10 * 60_000, team=1))

    shot_file = tmp_path / "shot.json"
    shot_file.write_text(
        _json_text(
            [
                {
                    "time": "23:15",
                    "team": "team2",
                    "score": 1,
                    "shot": [20.0, 41.8],
                    "goalkeeper": [3.5, 36.1],
                    "defenders": [[18.3, 45.3], [14.6, 42.1]],
                    "teammates": [[25.0, 30.0]],
                    "shot_body_part": "Right Foot",
                    "play_pattern": "Regular Play",
                    "shot_technique": "Normal",
                    "shot_first_time": True,
                    "under_pressure": False,
                },
                {
                    "time": "23:32",
                    "team": "team2",
                    "score": 0,
                    "shot": [],
                    "goalkeeper": [2.6, 34.6],
                    "defenders": [],
                    "shot_body_part": "",
                    "play_pattern": "From Counter",
                    "shot_technique": "",
                    "shot_first_time": False,
                },
                {
                    "time": "30:00",
                    "team": "team1",
                    "shot": [55.0, 20.0],
                },
                {
                    "time": "40:00",
                    "team": "team2",
                    "shot": [],
                    "goalkeeper": [],
                    "defenders": [],
                    "shot_body_part": "",
                    "play_pattern": "",
                    "shot_technique": "",
                    "shot_first_time": None,
                    "under_pressure": None,
                },
                {
                    "time": "61:12",
                    "team": "team2",
                    "shot": [90.0, 40.0],
                },
                {
                    "time": "10:00",
                    "team": "team1",
                    "shot": [50.0, 30.0],
                },
            ]
        ),
        encoding="utf-8",
    )
    result = service.import_shot_json(shot_file)
    assert result.entry_count == 6
    assert result.matched_count == 3
    assert result.updated_count == 2
    assert result.unchanged_count == 1
    assert [record.id for record in result.updated_records] == [first.id, second.id]
    assert len(result.unmatched) == 2
    assert any("61:12 team2" in message for message in result.unmatched)
    assert any("10:00 team1" in message for message in result.unmatched)
    assert len(result.ambiguous) == 1
    assert "30:00 team1" in result.ambiguous[0]
    assert f"ids {duplicate_a.id}, {duplicate_b.id}" in result.ambiguous[0]

    updated_first = service.get_event(first.id)
    assert updated_first is not None
    assert updated_first.from_x == 20.0 and updated_first.from_y == 41.8
    assert updated_first.get_value("goalkeeper_coordinates") == (3.5, 36.1)
    assert updated_first.get_value("defenders") == [[18.3, 45.3], [14.6, 42.1]]
    assert updated_first.get_value("teammates") == [[25.0, 30.0]]
    assert updated_first.get_value("shot_body_part") == "Right Foot"
    assert updated_first.get_value("play_pattern") == "Regular Play"
    assert updated_first.get_value("shot_technique") == "Normal"
    assert updated_first.get_value("shot_first_time") is True
    assert updated_first.get_value("under_pressure") is False
    assert updated_first.score == 0

    updated_second = service.get_event(second.id)
    assert updated_second is not None
    assert updated_second.from_x == 17.5 and updated_second.from_y == 34.9
    assert updated_second.get_value("defenders") == [[1.0, 2.0]]
    assert updated_second.get_value("shot_body_part") == "Head"
    assert updated_second.get_value("goalkeeper_coordinates") == (2.6, 34.6)
    assert updated_second.get_value("play_pattern") == "From Counter"
    assert updated_second.get_value("shot_first_time") is False
    assert updated_second.get_value("under_pressure") is None

    untouched = service.get_event(unchanged.id)
    assert untouched == unchanged
    assert service.get_event(penalty.id) == penalty
    assert service.get_event(pass_event.id) == pass_event
    assert service.get_event(duplicate_a.id) == duplicate_a

    history = [entry for entry in service.history() if entry.operation == "update"]
    assert len(history) == 2
    assert service.can_undo is True

    def content(record: EventRecord) -> tuple:
        return (
            record.from_x,
            record.from_y,
            record.score,
            record.extra,
            record.match_time_ms,
            record.team,
            record.event_type,
        )

    service.undo()
    assert content(service.get_event(second.id)) == content(second)
    assert content(service.get_event(first.id)) == content(updated_first)
    service.undo()
    assert content(service.get_event(first.id)) == content(first)
    assert service.redo().event is not None
    assert content(service.get_event(first.id)) == content(updated_first)
    assert service.redo().event is not None
    assert content(service.get_event(second.id)) == content(updated_second)


def test_import_shot_json_parse_errors_leave_events_and_history_untouched(
    service: EventService, tmp_path: Path
) -> None:
    existing = service.create_event(shot_record(extra=None))
    before_history = service.history()
    bad_file = tmp_path / "shot.json"
    bad_file.write_text(
        _json_text(
            [
                {
                    "time": "23:15",
                    "team": "team2",
                    "shot": [20.0, 41.8],
                    "shot_body_part": "Right Foot",
                },
                {
                    "time": "24:00",
                    "team": "team2",
                    "shot": [200.0, 10.0],
                },
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ShotJsonError, match="entry 2"):
        service.import_shot_json(bad_file)
    assert service.get_event(existing.id) == existing
    assert service.history() == before_history
    assert service.event_count() == 1


def test_export_shot_json_service_roundtrip_and_reopen(
    service: EventService, tmp_path: Path
) -> None:
    first = service.create_event(shot_record(extra=shot_extras()))
    second = service.create_event(
        shot_record(
            half=2,
            match_time_ms=70 * 60_000 + 36_000,
            team=1,
            from_x=74.2,
            from_y=49.4,
            extra=None,
        )
    )
    output = tmp_path / "shot.json"
    assert service.export_shot_json(output) == 2
    document = json.loads(output.read_text(encoding="utf-8"))
    assert [entry["time"] for entry in document["shots"]] == ["23:15", "70:36"]
    assert document["shots"][0]["goalkeeper"] == [3.5, 36.1]
    assert "teammates" not in document["shots"][1]

    history_count = len([entry for entry in service.history() if entry.operation == "update"])
    result = service.import_shot_json(output)
    assert result.matched_count == 2
    assert result.updated_count == 0
    assert result.unchanged_count == 2
    assert (
        len([entry for entry in service.history() if entry.operation == "update"]) == history_count
    )

    reopened = EventService.open(
        service.database.path,
        schema=service.schema,
        templates=service.templates,
        project_name="Shot match",
    )
    loaded = reopened.get_event(first.id)
    assert loaded is not None
    assert loaded.get_value("goalkeeper_coordinates") == (3.5, 36.1)
    assert loaded.get_value("defenders") == [[18.3, 45.3], [14.6, 42.1]]
    assert loaded.get_value("teammates") == [[25.0, 30.0]]
    assert loaded.get_value("shot_body_part") == "Right Foot"
    assert loaded.get_value("shot_first_time") is True
    assert loaded.get_value("under_pressure") is False
    assert reopened.get_event(second.id) is not None


def test_legacy_csv_export_preserves_project_shot_fields_and_rejects_unknown_extra(
    schema, tmp_path: Path
) -> None:
    output = tmp_path / "events.csv"
    assert export_legacy_csv(output, [shot_record()], schema) == 1
    header = output.read_bytes().split(b"\r\n", 1)[0]
    assert header == b"half,frame,time,team,from,from_x,from_y,to ,to_x,to_y,event,score"
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2

    with pytest.raises(CsvExportError, match="additional attribute"):
        export_legacy_csv(
            output,
            [shot_record(extra=shot_extras(note="unknown"))],
            schema,
        )


def test_shot_entry_from_record_uses_schema_defaults_for_blank_categoricals(schema) -> None:
    entry = shot_entry_from_record(shot_record(extra=None), schema)
    assert entry["shot"] == [20, 41.8]
    assert entry["goalkeeper"] == []
    assert entry["defenders"] == []
    assert entry["shot_body_part"] == ""
    assert entry["play_pattern"] == ""
    assert entry["shot_technique"] == ""
    assert entry["shot_first_time"] is None
    assert "teammates" not in entry
