from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from app.annotation.event_model import EventRecord
from app.annotation.event_service import EventService
from app.annotation.schema import load_event_schema
from app.annotation.templates import TemplateManager
from app.annotation.validation import EventValidationError
from app.core.paths import APP_ROOT, CONFIG_DIR
from app.database.repositories import RecordConflictError, RepositoryError
from app.history.command import EventCommand, HistoryCorruptionError, state_to_record
from app.history.command_manager import CommandError, NothingToRedoError, NothingToUndoError
from app.history.history_repository import HistoryError


@pytest.fixture
def schema():
    return load_event_schema()


@pytest.fixture
def service(tmp_path: Path, schema) -> EventService:
    templates_path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", templates_path)
    return EventService.open(
        tmp_path / "history.sqlite",
        schema=schema,
        templates=TemplateManager(schema, templates_path),
        project_name="History Test",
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


def test_create_update_delete_append_auditable_history(service: EventService) -> None:
    assert service.can_undo is False and service.can_redo is False
    created = service.create_event(valid_pass())
    assert created.id is not None
    entries = service.history()
    assert len(entries) == 1
    create_entry = entries[0]
    assert create_entry.operation == "create"
    assert create_entry.event_id == created.id
    assert create_entry.before is None
    assert create_entry.after == created
    assert create_entry.undone is False and create_entry.superseded is False
    assert create_entry.undo_count == 0 and create_entry.redo_count == 0
    assert create_entry.schema_version == service.schema.schema_version
    assert create_entry.entity_type == "event"
    assert service.can_undo is True and service.can_redo is False
    assert service.history_availability.undo_entry.id == create_entry.id

    edited = service.update_event(
        created.with_metadata(from_player=11, team=2),
        expected_record_version=created.record_version,
    )
    entries = service.history()
    assert [entry.operation for entry in entries] == ["create", "update"]
    update_entry = entries[1]
    assert update_entry.before == created
    assert update_entry.after == edited
    assert update_entry.created_at
    assert update_entry.event_id == created.id

    service.delete_event(edited.id, expected_record_version=edited.record_version)
    entries = service.history()
    assert [entry.operation for entry in entries] == ["create", "update", "delete"]
    delete_entry = entries[2]
    assert delete_entry.before == edited
    assert delete_entry.after is None
    assert service.event_count() == 0
    assert service.can_undo is True and service.can_redo is False


def test_failed_mutations_do_not_append_history(service: EventService) -> None:
    created = service.create_event(valid_pass())
    with pytest.raises(RecordConflictError):
        service.update_event(created.with_metadata(from_player=8), expected_record_version=99)
    with pytest.raises(RecordConflictError):
        service.delete_event(created.id or 0, expected_record_version=99)
    with pytest.raises(EventValidationError):
        service.create_event(EventRecord(half=1, match_time_ms=0, event_type="pass"))
    assert [entry.operation for entry in service.history()] == ["create"]


def test_history_and_event_write_are_atomic(service: EventService, monkeypatch) -> None:
    import app.annotation.event_service as service_module

    def boom(*args, **kwargs):
        raise RuntimeError("simulated history failure")

    monkeypatch.setattr(service_module, "append_command", boom)
    with pytest.raises(RuntimeError, match="simulated history failure"):
        service.create_event(valid_pass())
    assert service.event_count() == 0
    assert service.history() == []

    monkeypatch.undo()
    created = service.create_event(valid_pass())
    assert service.event_count() == 1
    assert len(service.history()) == 1

    monkeypatch.setattr(service_module, "append_command", boom)
    with pytest.raises(RuntimeError, match="simulated history failure"):
        service.update_event(
            created.with_metadata(from_player=9),
            expected_record_version=created.record_version,
        )
    assert service.get_event(created.id).from_player == 7
    assert len(service.history()) == 1

    with pytest.raises(RuntimeError, match="simulated history failure"):
        service.delete_event(created.id, expected_record_version=created.record_version)
    assert service.event_count() == 1
    assert len(service.history()) == 1


def test_undo_redo_create_update_delete_sequence(service: EventService) -> None:
    created = service.create_event(valid_pass())
    assert created.id is not None
    edited = service.update_event(
        created.with_metadata(from_player=11), expected_record_version=created.record_version
    )
    service.delete_event(edited.id, expected_record_version=edited.record_version)
    assert service.event_count() == 0

    undo_delete = service.undo()
    assert undo_delete.action == "undo"
    assert undo_delete.event is not None and undo_delete.event.id == edited.id
    assert undo_delete.event.from_player == 11
    assert undo_delete.entry.operation == "delete"
    assert undo_delete.entry.undone is True and undo_delete.entry.undo_count == 1
    assert service.event_count() == 1
    assert service.events[0].id == edited.id
    assert service.can_undo is True and service.can_redo is True

    undo_update = service.undo()
    assert undo_update.event is not None
    assert undo_update.event.id == created.id
    assert undo_update.event.from_player == 7
    assert undo_update.event.team == 1
    assert undo_update.event.record_version == 3

    assert service.can_undo is True and service.can_redo is True

    undo_create = service.undo()
    assert undo_create.event is None
    assert service.event_count() == 0
    assert service.can_undo is False and service.can_redo is True

    with pytest.raises(NothingToUndoError):
        service.undo()

    redo_create = service.redo()
    assert redo_create.event is not None
    assert redo_create.event.id == created.id
    assert redo_create.event.from_player == 7
    assert redo_create.entry.operation == "create"
    assert redo_create.entry.undone is False and redo_create.entry.redo_count == 1
    assert service.event_count() == 1

    redo_update = service.redo()
    assert redo_update.event is not None
    assert redo_update.event.id == created.id
    assert redo_update.event.from_player == 11
    assert redo_update.event.record_version == 2
    assert redo_update.entry.redo_count == 1

    redo_delete = service.redo()
    assert redo_delete.event is None
    assert service.event_count() == 0
    assert service.can_redo is False
    with pytest.raises(NothingToRedoError):
        service.redo()

    entries = service.history()
    assert [entry.operation for entry in entries] == ["create", "update", "delete"]
    assert all(entry.undo_count == 1 and entry.redo_count == 1 for entry in entries)
    assert all(entry.undone is False and entry.superseded is False for entry in entries)


def test_undo_keeps_template_snapshot_and_event_type_changes(service: EventService) -> None:
    created = service.create_event(valid_pass())
    assert created.id is not None
    changed = service.update_event(
        created.with_metadata(event_type="shot", score=1),
        expected_record_version=created.record_version,
    )
    assert changed.template_version == 2
    assert changed.template_snapshot["event_type"] == "shot"

    undone = service.undo()
    assert undone.event is not None
    assert undone.event.event_type == "pass"
    assert undone.event.template_snapshot == created.template_snapshot
    assert undone.event.score is None

    redone = service.redo()
    assert redone.event is not None
    assert redone.event.event_type == "shot"
    assert redone.event.template_snapshot == changed.template_snapshot
    assert redone.event.score == 1


def test_new_operation_after_undo_invalidates_redo_but_keeps_history(
    service: EventService,
) -> None:
    created = service.create_event(valid_pass())
    assert created.id is not None
    edited = service.update_event(
        created.with_metadata(from_player=11), expected_record_version=created.record_version
    )
    undone = service.undo()
    assert undone.entry.id == service.history()[1].id
    assert service.history()[1].undone is True
    assert service.can_redo is True

    replacement = service.update_event(
        edited.with_metadata(from_player=12), expected_record_version=3
    )
    entries = service.history()
    assert entries[1].undone is True and entries[1].superseded is True
    assert entries[1].operation == "update"
    assert entries[2].operation == "update"
    assert entries[2].after == replacement
    assert service.can_redo is False
    with pytest.raises(NothingToRedoError):
        service.redo()

    service.undo()
    assert service.events[0].from_player == 7
    service.undo()
    assert service.event_count() == 0
    assert [entry.operation for entry in service.history()] == [
        "create",
        "update",
        "update",
    ]


def test_history_and_undo_stack_survive_reopen(tmp_path: Path, schema) -> None:
    templates_path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", templates_path)
    db_path = tmp_path / "reopen.sqlite"
    first = EventService.open(
        db_path,
        schema=schema,
        templates=TemplateManager(schema, templates_path),
        project_name="Reopen",
    )
    created = first.create_event(valid_pass())
    assert created.id is not None
    first.update_event(
        created.with_metadata(from_player=11), expected_record_version=created.record_version
    )
    first.undo()
    assert first.events[0].from_player == 7
    assert first.can_undo is True and first.can_redo is True

    reopened = EventService.open(
        db_path,
        schema=schema,
        templates=TemplateManager(schema, templates_path),
    )
    assert reopened.project.name == "Reopen"
    assert reopened.events[0].from_player == 7
    assert reopened.can_undo is True and reopened.can_redo is True
    assert [entry.operation for entry in reopened.history()] == ["create", "update"]
    assert reopened.history_availability.redo_entry.operation == "update"
    redone = reopened.redo()
    assert redone.event is not None and redone.event.from_player == 11
    assert reopened.can_redo is False


def test_forced_process_exit_keeps_committed_events_and_history(tmp_path: Path) -> None:
    db_path = tmp_path / "killed.sqlite"
    script = """
import os
from app.annotation.event_model import EventRecord
from app.annotation.event_service import EventService

service = EventService.open(os.environ["FOOTBALL_TEST_DB"])
service.create_event(
    EventRecord(
        half=1,
        match_time_ms=20_000,
        event_type="pass",
        team=1,
        from_player=7,
        from_x=20.0,
        from_y=30.0,
    )
)
os._exit(0)
"""
    env = dict(
        os.environ,
        FOOTBALL_TEST_DB=str(db_path),
        PYTHONPATH=str(APP_ROOT / "src"),
    )
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=APP_ROOT,
        env=env,
        check=True,
        timeout=60,
    )
    reopened = EventService.open(db_path)
    assert reopened.event_count() == 1
    assert [entry.operation for entry in reopened.history()] == ["create"]
    assert reopened.can_undo is True
    undone = reopened.undo()
    assert undone.event is None
    assert reopened.event_count() == 0


def test_recover_deleted_and_edited_event_from_history(service: EventService) -> None:
    first = service.create_event(valid_pass())
    assert first.id is not None
    edited = service.update_event(
        first.with_metadata(from_player=11), expected_record_version=first.record_version
    )
    service.delete_event(edited.id, expected_record_version=edited.record_version)
    second = service.create_event(valid_pass(match_time_ms=5_000))
    assert second.id is not None
    service.update_event(
        second.with_metadata(from_player=42), expected_record_version=second.record_version
    )
    entries = service.history()
    delete_entry = next(entry for entry in entries if entry.operation == "delete")
    update_entry = next(
        entry for entry in entries if entry.operation == "update" and entry.event_id == second.id
    )

    recovered = service.recover_event(delete_entry.id)
    assert recovered.action == "recover"
    assert recovered.event is not None
    assert recovered.event.id == first.id
    assert recovered.event.team == first.team
    assert recovered.event.from_player == 11
    assert recovered.entry.operation == "restore"
    assert service.event_count() == 2
    assert service.get_event(first.id) is not None
    with pytest.raises(CommandError, match="still exists"):
        service.recover_event(delete_entry.id)

    restored_edit = service.recover_event(update_entry.id)
    assert restored_edit.event is not None
    assert restored_edit.event.id == second.id
    assert restored_edit.event.from_player == 7
    assert restored_edit.entry.operation == "update"
    assert service.get_event(second.id).from_player == 7

    service.undo()
    assert service.get_event(second.id).from_player == 42
    service.undo()
    assert service.get_event(first.id) is None
    assert service.event_count() == 1

    already = next(
        entry
        for entry in service.history()
        if entry.operation == "update"
        and entry.event_id == second.id
        and entry.undone
        and not entry.superseded
    )
    with pytest.raises(CommandError, match="already matches"):
        service.recover_event(already.id)


def test_history_corruption_and_invalid_commands_are_reported(service: EventService) -> None:
    created = service.create_event(valid_pass())
    assert created.id is not None
    with service.database.connect() as connection:
        connection.execute(
            "UPDATE event_history SET after_json = ? WHERE id = 1",
            ("{not json",),
        )
    with pytest.raises(HistoryCorruptionError):
        service.history()
    with pytest.raises((HistoryError, HistoryCorruptionError)):
        service.undo()
    assert service.event_count() == 1

    with pytest.raises(ValueError):
        state_to_record({"half": 1, "time_ms": 1})
    with pytest.raises(ValueError):
        EventCommand(operation="unknown", event_id=1, before=None, after=None)
    with pytest.raises(ValueError):
        EventCommand(operation="create", event_id=1, before=None, after=None)
    with pytest.raises(ValueError):
        EventCommand(operation="update", event_id=1, before=created, after=None)


def test_workspace_state_and_backup(service: EventService, tmp_path: Path) -> None:
    service.create_event(valid_pass())
    state = {
        "version": 1,
        "video_path": str(tmp_path / "match.mp4"),
        "video_half": 2,
        "anchor_ms": 2_700_000,
        "frame_index": 123,
        "elapsed_ms": 4_100,
        "detection_path": str(tmp_path / "raw_coordinates.json"),
        "editor_visible": False,
        "splitter_sizes": [800, 500],
    }
    service.save_project_state(state)

    reopened = EventService.open(service.database.path)
    assert reopened.workspace_state() == state
    assert reopened.project.last_state == state

    backup_path = service.backup_database(tmp_path / "backups" / "manual.sqlite")
    assert backup_path.is_file()
    restored = EventService.open(backup_path)
    assert restored.event_count() == 1
    assert restored.workspace_state() == state
    assert [entry.operation for entry in restored.history()] == ["create"]

    service.create_event(valid_pass(match_time_ms=9_000))
    assert restored.event_count() == 1
    assert service.event_count() == 2

    with pytest.raises(RepositoryError, match="must differ"):
        service.backup_database(service.database.path)


def test_import_records_history_and_supports_undo(service: EventService, tmp_path: Path) -> None:
    csv_path = tmp_path / "import.csv"
    csv_path.write_bytes(
        b"half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\r\n"
        b"1,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n"
        b"1,45,1,9,105,0,,,,shot,1\r\n"
    )
    result = service.import_csv(csv_path)
    assert result.imported_count == 2
    entries = service.history()
    assert [entry.operation for entry in entries] == ["create", "create"]
    assert all(entry.after is not None for entry in entries)
    service.undo()
    assert service.event_count() == 1
    service.undo()
    assert service.event_count() == 0
    service.redo()
    service.redo()
    assert service.event_count() == 2


def test_import_replace_undo_restores_original_events_and_redo_reapplies(
    service: EventService, tmp_path: Path
) -> None:
    original = service.create_event(valid_pass())
    assert original.id is not None
    csv_path = tmp_path / "replace.csv"
    csv_path.write_bytes(
        b"half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\r\n"
        b"1,20,2,8,25.0,35.0,,,,pass,\r\n"
    )
    result = service.import_csv(csv_path, replace_existing=True)
    assert result.imported_count == 1
    imported = result.records[0]
    assert imported.id is not None and imported.id != original.id
    assert service.event_count() == 1
    assert service.events[0].id == imported.id
    assert [entry.operation for entry in service.history()] == [
        "create",
        "delete",
        "create",
    ]

    service.undo()
    assert service.event_count() == 0
    service.undo()
    assert service.event_count() == 1
    restored_original = service.events[0]
    assert restored_original.id == original.id
    assert restored_original.from_player == 7
    service.undo()
    assert service.event_count() == 0

    service.redo()
    assert service.events[0].id == original.id
    service.redo()
    assert service.event_count() == 0
    service.redo()
    assert service.events[0].id == imported.id
    assert service.events[0].from_player == 8


def test_history_schema_roundtrip_and_extra_fields(tmp_path: Path, schema) -> None:
    templates_path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", templates_path)
    service = EventService.open(
        tmp_path / "extra.sqlite",
        schema=schema,
        templates=TemplateManager(schema, templates_path),
    )
    created = service.create_event(valid_pass(extra={"note": "left foot", "nested": {"a": 1}}))
    assert created.id is not None
    stored = service.history()[0]
    raw_after = json.loads(
        json.dumps(stored.after.to_dict()) if stored.after is not None else "null"
    )
    assert raw_after["extra"] == {"note": "left foot", "nested": {"a": 1}}
    service.delete_event(created.id, expected_record_version=created.record_version)
    restored = service.undo().event
    assert restored is not None and restored.id == created.id
    assert restored.extra == {"note": "left foot", "nested": {"a": 1}}
    assert restored.created_at == created.created_at
