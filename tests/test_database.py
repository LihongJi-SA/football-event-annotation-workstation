from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest

from app.database import MIGRATIONS, Database, apply_migrations

EXPECTED_TABLES = {
    "projects",
    "videos",
    "templates",
    "events",
    "event_history",
    "app_state",
    "schema_migrations",
}


def table_names(database: Database) -> set[str]:
    with database.connect() as connection:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {row["name"] for row in rows}


def insert_project(database: Database, name: str = "match") -> int:
    with database.connect() as connection:
        cursor = connection.execute(
            "INSERT INTO projects (name, created_at, updated_at) VALUES (?, ?, ?)",
            (name, "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00"),
        )
        return int(cursor.lastrowid)


def test_initialize_creates_tables_and_schema_version(tmp_path: Path) -> None:
    database = Database(tmp_path / "project.db")
    assert database.schema_version == 0
    database.initialize()
    assert database.schema_version == max(m.version for m in MIGRATIONS)
    assert EXPECTED_TABLES <= table_names(database)
    assert database.journal_mode == "wal"


def test_initialize_is_idempotent(tmp_path: Path) -> None:
    database = Database(tmp_path / "project.db")
    database.initialize()
    project_id = insert_project(database)
    database.initialize()
    database.initialize()
    with database.connect() as connection:
        count = connection.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        versions = connection.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0]
    assert count == 1
    assert versions == len(MIGRATIONS)
    assert project_id == 1


def test_foreign_keys_are_enforced(tmp_path: Path) -> None:
    database = Database(tmp_path / "project.db")
    database.initialize()
    with pytest.raises(sqlite3.IntegrityError):
        with database.connect() as connection:
            connection.execute(
                """
                INSERT INTO videos (project_id, half, path, created_at, updated_at)
                VALUES (999, 1, 'missing.mp4', 'now', 'now')
                """
            )


def test_data_persists_across_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "project.db"
    database = Database(db_path)
    database.initialize()
    project_id = insert_project(database, "第二轮-阿坝-广元")
    with database.connect() as connection:
        connection.execute(
            """
            INSERT INTO events (project_id, half, match_time_ms, event_type, created_at, updated_at)
            VALUES (?, 1, 92000, 'pass', 'now', 'now')
            """,
            (project_id,),
        )

    reopened = Database(db_path)
    with reopened.connect() as connection:
        row = connection.execute("SELECT match_time_ms, event_type FROM events").fetchone()
    assert row["match_time_ms"] == 92000
    assert row["event_type"] == "pass"


def test_connection_can_be_used_from_worker_thread(tmp_path: Path) -> None:
    db_path = tmp_path / "project.db"
    database = Database(db_path)
    database.initialize()
    results: list[int] = []

    def worker() -> None:
        with Database(db_path).connect() as connection:
            results.append(int(connection.execute("SELECT COUNT(*) FROM projects").fetchone()[0]))

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert results == [0]


def test_backup_restores_committed_data(tmp_path: Path) -> None:
    database = Database(tmp_path / "project.db")
    database.initialize()
    project_id = insert_project(database, "backup-test")
    backup_path = database.backup(tmp_path / "backups" / "project-backup.db")
    assert backup_path.is_file()

    restored = Database(backup_path)
    with restored.connect() as connection:
        row = connection.execute("SELECT id, name FROM projects").fetchone()
    assert row["id"] == project_id
    assert row["name"] == "backup-test"
    assert restored.schema_version == max(m.version for m in MIGRATIONS)

    insert_project(database, "after-backup")
    with restored.connect() as connection:
        count = connection.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
    assert count == 1


def test_migration_failure_rolls_back(tmp_path: Path) -> None:
    connection = sqlite3.connect(tmp_path / "rollback.db")
    connection.row_factory = sqlite3.Row
    from app.database.migrations import Migration

    broken = Migration(version=1, name="broken", sql="CREATE TABLE ok (id INTEGER); INVALID SQL;")
    with pytest.raises(sqlite3.OperationalError):
        apply_migrations(connection, [broken])
    tables = {
        row["name"]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert "ok" not in tables
    applied = connection.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0]
    assert applied == 0
    connection.close()
