from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pytest

from app.annotation.event_model import EventRecord
from app.annotation.event_service import EventService
from app.annotation.schema import load_event_schema
from app.annotation.templates import TemplateManager
from app.core.paths import CONFIG_DIR


@pytest.fixture
def schema():
    return load_event_schema()


@pytest.fixture
def service(tmp_path: Path, schema) -> EventService:
    templates_path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", templates_path)
    return EventService.open(
        tmp_path / "integrity.sqlite",
        schema=schema,
        templates=TemplateManager(schema, templates_path),
        project_name="Integrity Test",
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


def test_integrity_report_passes_after_normal_operations(service: EventService) -> None:
    created = service.create_event(valid_pass())
    service.update_event(
        created.with_metadata(from_player=11),
        expected_record_version=created.record_version,
    )
    service.undo()
    service.redo()
    service.delete_event(1)
    service.undo()
    service.save_project_state({"version": 1, "video_half": 1, "frame_index": 0})

    report = service.integrity_report()
    assert report.ok is True
    assert report.issues == ()
    assert report.summary() == "All integrity checks passed."
    assert [check.name for check in report.checks] == [
        "sqlite integrity",
        "foreign keys",
        "schema version",
        "templates",
        "project state",
        "events",
        "event history",
    ]
    assert all(check.ok and check.messages == () for check in report.checks)


def test_integrity_detects_bad_event_history_and_project_state(service: EventService) -> None:
    created = service.create_event(valid_pass())
    assert created.id is not None
    service.save_project_state({"version": 1, "video_half": 1})
    with service.database.connect() as connection:
        connection.execute(
            "UPDATE events SET event_type = 'corner', score = 1, "
            "extra_json = '[1, 2]' WHERE id = ?",
            (created.id,),
        )
        connection.execute(
            "UPDATE event_history SET before_json = '{not-json' WHERE id = "
            "(SELECT MIN(id) FROM event_history WHERE project_id = ?)",
            (service.project.id,),
        )
        connection.execute(
            "UPDATE projects SET last_state_json = 'not-json' WHERE id = ?",
            (service.project.id,),
        )

    report = service.integrity_report()
    assert report.ok is False
    issues = "\n".join(report.issues)
    assert "event #1" in issues
    assert "additional attributes must be a JSON object" in issues
    assert "only applies to" in issues
    assert "event history:" in issues
    assert "history rows cannot be decoded" in issues
    assert "project state:" in issues
    assert "workspace state is invalid JSON" in issues
    assert "integrity problem(s) found." in report.summary()
    failed_names = {check.name for check in report.checks if not check.ok}
    assert {"events", "event history", "project state"} <= failed_names


def test_integrity_detects_corrupt_template_and_migration_version(
    service: EventService,
) -> None:
    with service.database.connect() as connection:
        connection.execute("UPDATE templates SET definition_json = 'not-json' WHERE id = 1")
        connection.execute("DELETE FROM schema_migrations WHERE version = 3")

    report = service.integrity_report()
    assert report.ok is False
    issues = "\n".join(report.issues)
    assert "templates:" in issues
    assert "invalid definition JSON" in issues
    assert "schema version:" in issues
    assert "does not match expected version" in issues


def test_integrity_detects_foreign_key_violation(service: EventService) -> None:
    connection = sqlite3.connect(service.database.path)
    try:
        connection.execute("PRAGMA foreign_keys = OFF")
        connection.execute(
            """
            INSERT INTO videos (project_id, half, path, created_at, updated_at)
            VALUES (999, 1, 'orphan.mp4', 'now', 'now')
            """
        )
        connection.commit()
    finally:
        connection.close()

    report = service.integrity_report()
    assert report.ok is False
    issues = "\n".join(report.issues)
    assert "foreign keys:" in issues
    assert "references missing row" in issues
