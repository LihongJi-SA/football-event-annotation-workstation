from __future__ import annotations

from pathlib import Path

import pytest

from app.annotation.event_model import EventRecord
from app.database import MIGRATIONS, Database
from app.database.repositories import (
    EventRepository,
    ProjectRepository,
    RecordConflictError,
    RecordNotFoundError,
    RepositoryError,
    TemplateRepository,
    create_event,
    get_app_state,
    list_events,
    set_app_state,
)


def make_event(project_id: int, **overrides) -> EventRecord:
    values = dict(
        project_id=project_id,
        half=1,
        match_time_ms=10_000,
        event_type="pass",
        team=1,
        from_player=7,
        from_x=10.0,
        from_y=20.0,
    )
    values.update(overrides)
    return EventRecord(**values)


@pytest.fixture
def database(tmp_path: Path) -> Database:
    db = Database(tmp_path / "project.db")
    db.initialize()
    return db


def test_migrations_add_template_snapshot_and_history_columns(database: Database) -> None:
    with database.connect() as connection:
        event_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(events)").fetchall()
        }
        history_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(event_history)").fetchall()
        }
    assert "template_snapshot_json" in event_columns
    assert {"superseded", "undo_count", "redo_count"} <= history_columns
    assert database.schema_version == max(m.version for m in MIGRATIONS)


def test_project_repository_create_list_and_state(database: Database) -> None:
    repository = ProjectRepository(database)
    first = repository.create("Match A")
    assert first.id == 1 and first.name == "Match A"
    default = repository.get_or_create_default("Ignored")
    assert default.id == first.id
    assert [project.name for project in repository.list()] == ["Match A"]
    assert repository.get(999) is None
    with pytest.raises(RepositoryError):
        repository.create("   ")


def test_event_repository_crud_ordering_and_metadata(database: Database) -> None:
    project = ProjectRepository(database).get_or_create_default()
    repo = EventRepository(database)
    snapshot = {"event_type": "pass", "version": 1, "fields": []}
    second = repo.create(
        make_event(
            project.id,
            half=2,
            match_time_ms=46_000,
            template_version=1,
            template_snapshot=snapshot,
            extra={"note": "x"},
            frame_index=12,
        )
    )
    first = repo.create(make_event(project.id, half=1, match_time_ms=20_000))
    same_time = repo.create(make_event(project.id, half=1, match_time_ms=10_000))
    assert second.id and first.id and same_time.id
    assert first.record_version == 1
    assert first.created_at and first.updated_at
    listed = repo.list(project.id)
    assert [record.id for record in listed] == [same_time.id, first.id, second.id]
    loaded = repo.get(second.id)
    assert loaded is not None
    assert loaded.extra == {"note": "x"}
    assert loaded.template_snapshot == snapshot
    assert loaded.frame_index == 12

    edited = repo.update(loaded.with_metadata(team=2, from_player=11), expected_record_version=1)
    assert edited.record_version == 2
    assert edited.team == 2 and edited.from_player == 11
    assert repo.get(second.id).record_version == 2

    with pytest.raises(RecordConflictError, match="expected version 1, current version 2"):
        repo.update(loaded.with_metadata(team=1), expected_record_version=1)
    with pytest.raises(RecordNotFoundError):
        repo.update(make_event(project.id, id=999))
    with pytest.raises(RepositoryError):
        repo.create(make_event(0, half=None))


def test_event_repository_delete_with_version_check(database: Database) -> None:
    project = ProjectRepository(database).get_or_create_default()
    repo = EventRepository(database)
    event = repo.create(make_event(project.id))
    with pytest.raises(RecordConflictError):
        repo.delete(event.id or 0, expected_record_version=99)
    repo.delete(event.id or 0, expected_record_version=1)
    assert repo.get(event.id or 0) is None
    with pytest.raises(RecordNotFoundError):
        repo.delete(event.id or 0)


def test_data_persists_across_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "project.db"
    database = Database(db_path)
    database.initialize()
    project = ProjectRepository(database).get_or_create_default("Persisted")
    EventRepository(database).create(make_event(project.id, score=1, event_type="shot"))

    reopened = Database(db_path)
    repo = EventRepository(reopened)
    events = repo.list(project.id)
    assert len(events) == 1
    assert events[0].event_type == "shot" and events[0].score == 1
    assert ProjectRepository(reopened).get(project.id).name == "Persisted"


def test_template_version_records_activate_latest(database: Database) -> None:
    project = ProjectRepository(database).get_or_create_default()
    repo = TemplateRepository(database)
    repo.record_version(project_id=project.id, event_type="pass", version=1, definition={"v": 1})
    repo.record_version(project_id=project.id, event_type="pass", version=2, definition={"v": 2})
    versions = repo.list_versions("pass", project_id=project.id)
    assert [(item["version"], item["is_active"]) for item in versions] == [
        (1, False),
        (2, True),
    ]
    repo.record_version(
        project_id=project.id,
        event_type="pass",
        version=2,
        definition={"v": 2, "edited": True},
    )
    versions = repo.list_versions("pass", project_id=project.id)
    assert len(versions) == 2
    assert versions[1]["definition"] == {"v": 2, "edited": True}
    repo.record_version(event_type="pass", version=1, definition={"g": 1})
    repo.record_version(event_type="pass", version=1, definition={"g": 2})
    global_versions = repo.list_versions("pass")
    assert len(global_versions) == 1
    assert global_versions[0]["definition"] == {"g": 2}


def test_app_state_roundtrip(database: Database) -> None:
    with database.connect() as connection:
        assert get_app_state(connection, "missing", "fallback") == "fallback"
        set_app_state(connection, "last_event_type", "shot")
        set_app_state(connection, "last_event_type", "cross")
        assert get_app_state(connection, "last_event_type") == "cross"


def test_list_events_only_returns_project_events(database: Database) -> None:
    projects = ProjectRepository(database)
    first = projects.create("First")
    second = projects.create("Second")
    with database.connect() as connection:
        create_event(connection, make_event(first.id))
        create_event(connection, make_event(second.id))
        create_event(connection, make_event(second.id))
        assert len(list_events(connection, first.id)) == 1
        assert len(list_events(connection, second.id)) == 2
