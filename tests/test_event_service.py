from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from app.annotation.event_controller import EventTaskRunner
from app.annotation.event_model import EventRecord
from app.annotation.event_service import EventService
from app.annotation.schema import load_event_schema
from app.annotation.templates import TemplateField, TemplateManager
from app.annotation.validation import EventValidationError
from app.core.paths import CONFIG_DIR
from app.database.repositories import RecordConflictError, RecordNotFoundError
from app.export.csv_export import CsvImportError
from app.export.shot_json import shot_event_key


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
        project_name="Test match",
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


def test_open_creates_project_records_templates_and_loads_events(service: EventService) -> None:
    assert service.project.name == "Test match"
    assert service.event_count() == 0
    versions = service.templates.template_set.templates
    assert set(versions) == set(service.schema.event_types)
    assert service.last_used_event_type == "pass"


def test_create_event_validates_and_persists(service: EventService) -> None:
    with pytest.raises(EventValidationError, match="is required"):
        service.create_event(EventRecord(half=1, match_time_ms=0, event_type="pass"))

    created = service.create_event(valid_pass())
    assert created.id is not None
    assert created.project_id == service.project.id
    assert created.template_version == 3
    assert created.template_snapshot is not None
    assert created.template_snapshot["event_type"] == "pass"
    assert service.event_count() == 1
    assert service.events[0] == created

    shot = service.create_event(valid_pass(event_type=" SHOT ", score=1))
    assert shot.event_type == "shot"
    assert service.last_used_event_type == "shot"

    earlier = service.create_event(valid_pass(half=1, match_time_ms=5_000))
    ordered_ids = [record.id for record in service.events]
    assert ordered_ids == [earlier.id, created.id, shot.id]

    unknown = valid_pass(event_type="freekick")
    with pytest.raises(EventValidationError, match="Unknown event type"):
        service.create_event(unknown)


def test_last_used_event_type_persists_across_reopen(tmp_path: Path, schema, config_paths) -> None:
    _, templates_path = config_paths
    db_path = tmp_path / "project.db"
    first = EventService.open(
        db_path, schema=schema, templates=TemplateManager(schema, templates_path)
    )
    first.create_event(valid_pass(event_type="dribble"))
    second = EventService.open(
        db_path, schema=schema, templates=TemplateManager(schema, templates_path)
    )
    assert second.project.id == first.project.id
    assert second.last_used_event_type == "dribble"
    assert [record.id for record in second.events] == [record.id for record in first.events]


def test_create_event_rejects_duplicate_half_frame_time_and_type(service: EventService) -> None:
    created = service.create_event(valid_pass(frame_index=120))
    assert created.id is not None
    history_count = len(service.history())
    duplicate = valid_pass(frame_index=120, event_type=" PASS ")
    assert service.find_duplicate_event(duplicate) == created
    with pytest.raises(EventValidationError, match="Duplicate event"):
        service.create_event(duplicate)
    assert service.event_count() == 1
    assert len(service.history()) == history_count
    assert service.get_event(created.id) == created

    assert service.find_duplicate_event(valid_pass(frame_index=121)) is None
    different_frame = service.create_event(valid_pass(frame_index=121))
    different_time = service.create_event(valid_pass(frame_index=120, match_time_ms=21_000))
    different_half = service.create_event(valid_pass(half=2, frame_index=120))
    different_type = service.create_event(valid_pass(event_type="shot", frame_index=120, score=0))
    assert (
        len(
            {
                created.id,
                different_frame.id,
                different_time.id,
                different_half.id,
                different_type.id,
            }
        )
        == 5
    )
    assert service.event_count() == 5
    assert len(service.history()) == history_count + 4


def test_update_event_versions_and_detects_conflicts(service: EventService) -> None:
    created = service.create_event(valid_pass())
    assert created.id is not None
    edited = service.update_event(
        created.with_metadata(from_player=11), expected_record_version=created.record_version
    )
    assert edited.record_version == created.record_version + 1
    assert edited.from_player == 11
    assert service.events[0].from_player == 11

    with pytest.raises(RecordConflictError):
        service.update_event(created.with_metadata(from_player=12))

    invalid = edited.with_metadata(from_x=None, from_y=None)
    with pytest.raises(EventValidationError):
        service.update_event(invalid, expected_record_version=edited.record_version)
    assert service.get_event(created.id).from_player == 11

    with pytest.raises(RecordNotFoundError):
        service.update_event(valid_pass(id=999))


def test_event_type_change_uses_new_active_template(service: EventService) -> None:
    created = service.create_event(valid_pass())
    assert created.id is not None
    changed = service.update_event(
        created.with_metadata(event_type="corner"),
        expected_record_version=created.record_version,
    )
    assert changed.event_type == "corner"
    assert changed.template_snapshot["event_type"] == "corner"
    assert changed.template_version == service.templates.get("corner").version


def test_delete_event_and_missing_errors(service: EventService) -> None:
    created = service.create_event(valid_pass())
    assert created.id is not None
    with pytest.raises(RecordConflictError):
        service.delete_event(created.id, expected_record_version=99)
    service.delete_event(created.id, expected_record_version=created.record_version)
    assert service.event_count() == 0
    with pytest.raises(RecordNotFoundError):
        service.delete_event(created.id)


def test_template_change_preserves_old_event_interpretation(service: EventService) -> None:
    original = service.templates.get("pass")
    old_event = service.create_event(valid_pass())
    assert old_event.id is not None
    assert old_event.template_version == 3

    changed_fields = [
        TemplateField(name="to", required=True, visible=True, order=7, source="manual")
        if field.name == "to"
        else field
        for field in original.fields
    ]
    new_template = service.save_template("pass", "Pass", changed_fields)
    assert new_template.version == 4

    versions = service.database
    from app.database.repositories import list_template_versions

    with versions.connect() as connection:
        recorded = list_template_versions(connection, "pass", project_id=service.project.id)
    assert [(item["version"], item["is_active"]) for item in recorded] == [
        (3, False),
        (4, True),
    ]

    with pytest.raises(EventValidationError, match="to: is required"):
        service.create_event(valid_pass())
    new_event = service.create_event(valid_pass(to_player=9, match_time_ms=30_000))
    assert new_event.template_version == 4
    assert new_event.template_snapshot["fields"] != old_event.template_snapshot["fields"]

    edited_old = service.update_event(
        old_event.with_metadata(from_player=21),
        expected_record_version=old_event.record_version,
    )
    assert edited_old.template_version == 3
    assert edited_old.template_snapshot == old_event.template_snapshot
    assert edited_old.from_player == 21

    reloaded = EventService.open(
        service.database.path,
        schema=service.schema,
        templates=TemplateManager(service.schema, service.templates.path),
    )
    stored_old = reloaded.get_event(old_event.id)
    assert stored_old is not None
    assert stored_old.template_version == 3
    assert reloaded.template_for_event(stored_old).version == 3


def test_reload_templates_detects_external_edits(service: EventService) -> None:
    raw_path = service.templates.path
    text = raw_path.read_text(encoding="utf-8")
    assert '"label": "Pass"' in text
    raw_path.write_text(
        text.replace('"label": "Pass"', '"label": "Pass (edited)"'), encoding="utf-8"
    )
    service.reload_templates()
    assert service.templates.get("pass").label == "Pass (edited)"


def write_legacy_csv(path: Path) -> None:
    content = (
        "half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\r\n"
        "1,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n"
        '1,23.32,2,7,17.5,34.9,,,,"shot ",0\r\n'
        "2,45.08,1,4,10,20,5,30,25,Cross,1\r\n"
        "2,57.36,2,11,,,,,,penalty,1\r\n"
    )
    path.write_bytes(content.encode("utf-8"))


def test_import_export_roundtrip_and_replace(service: EventService, tmp_path: Path) -> None:
    source = tmp_path / "events.csv"
    write_legacy_csv(source)
    result = service.import_csv(source)
    assert result.imported_count == 4
    assert len(result.records) == 4
    assert [record.event_type for record in service.events] == ["pass", "shot", "cross", "penalty"]
    assert service.events[0].from_x == 17.5 and service.events[0].to_player == 11
    assert service.events[1].score == 0
    assert service.events[2].score == 1
    assert service.events[3].team == 2 and service.events[3].from_player == 11
    assert all(record.id is not None for record in service.events)
    assert all(record.template_snapshot is not None for record in service.events)

    output = tmp_path / "exported.csv"
    assert service.export_csv(output) == 4
    assert service.import_csv(output).imported_count == 4
    assert service.event_count() == 8

    replaced = tmp_path / "replace.csv"
    write_legacy_csv(replaced)
    result = service.import_csv(replaced, replace_existing=True)
    assert result.imported_count == 4
    assert service.event_count() == 4

    raw = output.read_bytes()
    assert raw.startswith(b"half,frame,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\r\n")
    assert b"1,,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n" in raw
    assert b"1,,23.32,2,7,17.5,34.9,,,,shot,0\r\n" in raw
    assert b"2,,45.08,1,4,10,20,5,30,25,cross,1\r\n" in raw
    assert b"2,,57.36,2,11,,,,,,penalty,1\r\n" in raw


def test_import_is_all_or_nothing(service: EventService, tmp_path: Path) -> None:
    source = tmp_path / "bad.csv"
    source.write_bytes(
        b"half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\r\n"
        b"1,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n"
        b"1,bad,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n"
        b"1,20,9,7,17.5,34.9,11,40.5,22.1,pass,\r\n"
    )
    with pytest.raises(CsvImportError) as excinfo:
        service.import_csv(source)
    assert "CSV import failed" in str(excinfo.value)
    assert service.event_count() == 0

    existing = service.create_event(valid_pass())
    with pytest.raises(CsvImportError):
        service.import_csv(source, replace_existing=True)
    assert service.event_count() == 1
    assert service.get_event(existing.id) is not None


def test_project_state_is_saved(service: EventService) -> None:
    service.save_project_state({"video_path": "match.mp4", "frame_index": 120})
    assert service.project.last_state == {"video_path": "match.mp4", "frame_index": 120}


def test_real_sample_csv_if_configured(service: EventService, tmp_path: Path) -> None:
    sample = os.environ.get("FOOTBALL_TEST_EVENTS_CSV")
    if not sample:
        pytest.skip("Set FOOTBALL_TEST_EVENTS_CSV to run the real sample CSV test")
    source = Path(sample)
    assert source.is_file(), f"Configured sample CSV does not exist: {source}"
    result = service.import_csv(source)
    assert result.imported_count == 523
    counts = {}
    for record in service.events:
        counts[record.event_type] = counts.get(record.event_type, 0) + 1
    assert counts == {
        "pass": 457,
        "dribble": 28,
        "shot": 18,
        "cross": 11,
        "set-piece": 4,
        "corner": 4,
        "penalty": 1,
    }
    output = tmp_path / "roundtrip.csv"
    assert service.export_csv(output) == 523
    header = output.read_bytes().split(b"\r\n", 1)[0]
    assert header == b"half,frame,time,team,from,from_x,from_y,to ,to_x,to_y,event,score"


def test_task_runner_executes_tasks_in_order_off_gui_thread(service: EventService, qtbot) -> None:
    runner = EventTaskRunner()
    import threading

    gui_thread = threading.get_ident()
    seen_threads: list[int] = []
    succeeded: list[tuple[int, str, object]] = []
    failed: list[tuple[int, str, str]] = []

    def record_thread() -> str:
        seen_threads.append(threading.get_ident())
        return "ok"

    def boom() -> None:
        raise RuntimeError("boom")

    before = service.event_count()
    created: list[object] = []

    runner.taskSucceeded.connect(lambda tid, kind, result: succeeded.append((tid, kind, result)))
    runner.taskFailed.connect(lambda tid, kind, msg: failed.append((tid, kind, msg)))
    try:
        first = runner.submit("thread", record_thread)
        second = runner.submit("create", lambda: created.append(service.create_event(valid_pass())))
        third = runner.submit("fail", boom)
        assert first and second and third and first < second < third
        qtbot.waitUntil(lambda: len(succeeded) + len(failed) >= 3, timeout=5000)
        assert [item[1] for item in succeeded] == ["thread", "create"]
        assert succeeded[0][2] == "ok"
        assert failed == [(third, "fail", "boom")]
        assert seen_threads and seen_threads[0] != gui_thread
        assert service.event_count() == before + 1
        assert created and isinstance(created[0], EventRecord)
    finally:
        runner.shutdown()
    assert runner.submit("late", record_thread) is None


def test_real_sample_shot_json_if_configured(service: EventService, tmp_path: Path) -> None:
    sample_csv = os.environ.get("FOOTBALL_TEST_EVENTS_CSV")
    sample_shot = os.environ.get("FOOTBALL_TEST_SHOT_JSON")
    if not sample_csv or not sample_shot:
        pytest.skip(
            "Set FOOTBALL_TEST_EVENTS_CSV and FOOTBALL_TEST_SHOT_JSON "
            "to run the real shot.json test"
        )
    assert service.import_csv(Path(sample_csv)).imported_count == 523
    result = service.import_shot_json(Path(sample_shot))
    assert result.entry_count == 19
    assert result.matched_count == 18
    assert result.updated_count == 17
    assert result.unchanged_count == 1
    assert len(result.unmatched) == 1
    assert "61:12 team2" in result.unmatched[0]
    assert not result.ambiguous

    first_shot = next(event for event in service.events if shot_event_key(event) == ("23:15", 2))
    assert first_shot.get_value("goalkeeper_coordinates") == (3.5, 36.1)
    assert first_shot.get_value("defenders") == [
        [18.3, 45.3],
        [14.6, 42.1],
        [9.0, 35.7],
        [6.8, 38.4],
        [2.8, 45.2],
        [10.3, 32.4],
    ]
    assert first_shot.get_value("shot_body_part") == "Right Foot"
    assert first_shot.get_value("play_pattern") == "Regular Play"
    assert first_shot.get_value("shot_technique") == "Normal"
    assert first_shot.get_value("shot_first_time") is True
    assert first_shot.get_value("under_pressure") is False

    output = tmp_path / "roundtrip-shot.json"
    assert service.export_shot_json(output) == 18
    document = json.loads(output.read_text(encoding="utf-8"))
    assert len(document["shots"]) == 18
    assert document["shots"][0]["time"] == "23:15"
    assert list(document["shots"][0]) == [
        "time",
        "team",
        "score",
        "shot",
        "goalkeeper",
        "defenders",
        "shot_body_part",
        "play_pattern",
        "shot_technique",
        "shot_first_time",
        "under_pressure",
    ]
    assert document["shots"][0]["defenders"][0] == [18.3, 45.3]
