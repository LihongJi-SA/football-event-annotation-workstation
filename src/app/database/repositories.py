from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from app.annotation.event_model import EventRecord
from app.database.connection import Database


class RepositoryError(RuntimeError):
    pass


class RecordNotFoundError(RepositoryError):
    pass


class RecordConflictError(RepositoryError):
    pass


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class ProjectRecord:
    id: int
    name: str
    created_at: str
    updated_at: str
    schema_version: int = 1
    last_state: dict[str, Any] | None = None


def _project_from_row(row: sqlite3.Row) -> ProjectRecord:
    last_state_raw = row["last_state_json"]
    last_state = json.loads(last_state_raw) if last_state_raw else None
    return ProjectRecord(
        id=int(row["id"]),
        name=str(row["name"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        schema_version=int(row["schema_version"]),
        last_state=last_state,
    )


def create_project(
    connection: sqlite3.Connection, name: str, *, now: str | None = None
) -> ProjectRecord:
    timestamp = now or utc_now_iso()
    clean_name = name.strip()
    if not clean_name:
        raise RepositoryError("Project name cannot be empty")
    cursor = connection.execute(
        "INSERT INTO projects (name, created_at, updated_at) VALUES (?, ?, ?)",
        (clean_name, timestamp, timestamp),
    )
    project_id = int(cursor.lastrowid)
    return ProjectRecord(id=project_id, name=clean_name, created_at=timestamp, updated_at=timestamp)


def get_project(connection: sqlite3.Connection, project_id: int) -> ProjectRecord | None:
    row = connection.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    return _project_from_row(row) if row is not None else None


def list_projects(connection: sqlite3.Connection) -> list[ProjectRecord]:
    rows = connection.execute("SELECT * FROM projects ORDER BY id ASC").fetchall()
    return [_project_from_row(row) for row in rows]


def get_or_create_default_project(
    connection: sqlite3.Connection, name: str = "Untitled project"
) -> ProjectRecord:
    row = connection.execute("SELECT * FROM projects ORDER BY id ASC LIMIT 1").fetchone()
    if row is not None:
        return _project_from_row(row)
    return create_project(connection, name)


def update_project_state(
    connection: sqlite3.Connection,
    project_id: int,
    state: dict[str, Any],
    *,
    now: str | None = None,
) -> None:
    timestamp = now or utc_now_iso()
    cursor = connection.execute(
        "UPDATE projects SET last_state_json = ?, updated_at = ? WHERE id = ?",
        (json.dumps(state, ensure_ascii=False, sort_keys=True), timestamp, project_id),
    )
    if cursor.rowcount == 0:
        raise RecordNotFoundError(f"Project {project_id} does not exist")


def get_app_state(connection: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = connection.execute("SELECT value_json FROM app_state WHERE key = ?", (key,)).fetchone()
    if row is None:
        return default
    try:
        return json.loads(row["value_json"])
    except (TypeError, json.JSONDecodeError):
        return default


def set_app_state(
    connection: sqlite3.Connection, key: str, value: Any, *, now: str | None = None
) -> None:
    timestamp = now or utc_now_iso()
    connection.execute(
        """
        INSERT INTO app_state (key, value_json, updated_at) VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json,
                                       updated_at = excluded.updated_at
        """,
        (key, json.dumps(value, ensure_ascii=False, sort_keys=True), timestamp),
    )


def _dump_json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _row_to_event(row: sqlite3.Row) -> EventRecord:
    keys = set(row.keys())
    snapshot_raw = row["template_snapshot_json"] if "template_snapshot_json" in keys else None
    extra_raw = row["extra_json"] if "extra_json" in keys else None
    extra = json.loads(extra_raw) if extra_raw else None
    snapshot = json.loads(snapshot_raw) if snapshot_raw else None
    return EventRecord(
        id=int(row["id"]),
        project_id=int(row["project_id"]),
        half=row["half"],
        match_time_ms=row["match_time_ms"],
        event_type=str(row["event_type"]),
        team=row["team"],
        from_player=row["from_player"],
        from_x=row["from_x"],
        from_y=row["from_y"],
        to_player=row["to_player"],
        to_x=row["to_x"],
        to_y=row["to_y"],
        score=row["score"],
        video_elapsed_ms=row["video_elapsed_ms"],
        frame_index=row["frame_index"],
        video_pts=row["video_pts"],
        video_time_base=row["video_time_base"],
        extra=extra,
        template_version=row["template_version"],
        template_snapshot=snapshot,
        record_version=int(row["record_version"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def create_event(
    connection: sqlite3.Connection,
    record: EventRecord,
    *,
    now: str | None = None,
) -> EventRecord:
    if record.project_id is None:
        raise RepositoryError("Event record requires project_id")
    if record.half is None or record.match_time_ms is None:
        raise RepositoryError("Event record requires half and match_time_ms")
    timestamp = now or utc_now_iso()
    cursor = connection.execute(
        """
        INSERT INTO events (
            project_id, half, match_time_ms, video_elapsed_ms, frame_index, video_pts,
            video_time_base, team, from_player, from_x, from_y, to_player, to_x, to_y,
            event_type, score, template_version, template_snapshot_json, extra_json,
            record_version, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
        """,
        (
            record.project_id,
            record.half,
            record.match_time_ms,
            record.video_elapsed_ms,
            record.frame_index,
            record.video_pts,
            record.video_time_base,
            record.team,
            record.from_player,
            record.from_x,
            record.from_y,
            record.to_player,
            record.to_x,
            record.to_y,
            record.event_type,
            record.score,
            record.template_version,
            _dump_json(record.template_snapshot),
            _dump_json(record.extra),
            timestamp,
            timestamp,
        ),
    )
    return record.with_metadata(
        id=int(cursor.lastrowid),
        record_version=1,
        created_at=timestamp,
        updated_at=timestamp,
    )


def restore_event(
    connection: sqlite3.Connection,
    record: EventRecord,
    *,
    now: str | None = None,
) -> EventRecord:
    if record.id is None or record.project_id is None:
        raise RepositoryError("Restored event requires id and project_id")
    if record.half is None or record.match_time_ms is None:
        raise RepositoryError("Restored event requires half and match_time_ms")
    if get_event(connection, record.id) is not None:
        raise RepositoryError(f"Event {record.id} already exists")
    timestamp = now or utc_now_iso()
    created_at = record.created_at or timestamp
    updated_at = record.updated_at or timestamp
    record_version = max(1, int(record.record_version))
    connection.execute(
        """
        INSERT INTO events (
            id, project_id, half, match_time_ms, video_elapsed_ms, frame_index, video_pts,
            video_time_base, team, from_player, from_x, from_y, to_player, to_x, to_y,
            event_type, score, template_version, template_snapshot_json, extra_json,
            record_version, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.id,
            record.project_id,
            record.half,
            record.match_time_ms,
            record.video_elapsed_ms,
            record.frame_index,
            record.video_pts,
            record.video_time_base,
            record.team,
            record.from_player,
            record.from_x,
            record.from_y,
            record.to_player,
            record.to_x,
            record.to_y,
            record.event_type,
            record.score,
            record.template_version,
            _dump_json(record.template_snapshot),
            _dump_json(record.extra),
            record_version,
            created_at,
            updated_at,
        ),
    )
    return record.with_metadata(
        record_version=record_version,
        created_at=created_at,
        updated_at=updated_at,
    )


def get_event(connection: sqlite3.Connection, event_id: int) -> EventRecord | None:
    row = connection.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
    return _row_to_event(row) if row is not None else None


def list_events(connection: sqlite3.Connection, project_id: int) -> list[EventRecord]:
    rows = connection.execute(
        """
        SELECT * FROM events
        WHERE project_id = ?
        ORDER BY half ASC, match_time_ms ASC, id ASC
        """,
        (project_id,),
    ).fetchall()
    return [_row_to_event(row) for row in rows]


def update_event(
    connection: sqlite3.Connection,
    record: EventRecord,
    *,
    expected_record_version: int | None = None,
    now: str | None = None,
) -> EventRecord:
    if record.id is None or record.project_id is None:
        raise RepositoryError("Event record requires id and project_id for update")
    if record.half is None or record.match_time_ms is None:
        raise RepositoryError("Event record requires half and match_time_ms")
    expected_version = (
        expected_record_version if expected_record_version is not None else record.record_version
    )
    timestamp = now or utc_now_iso()
    cursor = connection.execute(
        """
        UPDATE events SET
            half = ?, match_time_ms = ?, video_elapsed_ms = ?, frame_index = ?,
            video_pts = ?, video_time_base = ?, team = ?, from_player = ?, from_x = ?,
            from_y = ?, to_player = ?, to_x = ?, to_y = ?, event_type = ?, score = ?,
            template_version = ?, template_snapshot_json = ?, extra_json = ?,
            record_version = record_version + 1, updated_at = ?
        WHERE id = ? AND project_id = ? AND record_version = ?
        """,
        (
            record.half,
            record.match_time_ms,
            record.video_elapsed_ms,
            record.frame_index,
            record.video_pts,
            record.video_time_base,
            record.team,
            record.from_player,
            record.from_x,
            record.from_y,
            record.to_player,
            record.to_x,
            record.to_y,
            record.event_type,
            record.score,
            record.template_version,
            _dump_json(record.template_snapshot),
            _dump_json(record.extra),
            timestamp,
            record.id,
            record.project_id,
            expected_version,
        ),
    )
    if cursor.rowcount == 0:
        existing = get_event(connection, record.id)
        if existing is None:
            raise RecordNotFoundError(f"Event {record.id} does not exist")
        raise RecordConflictError(
            f"Event {record.id} was changed by another operation "
            f"(expected version {expected_version}, current version {existing.record_version})"
        )
    return record.with_metadata(
        record_version=expected_version + 1,
        updated_at=timestamp,
    )


def delete_event(
    connection: sqlite3.Connection,
    event_id: int,
    *,
    expected_record_version: int | None = None,
) -> None:
    if expected_record_version is None:
        cursor = connection.execute("DELETE FROM events WHERE id = ?", (event_id,))
    else:
        cursor = connection.execute(
            "DELETE FROM events WHERE id = ? AND record_version = ?",
            (event_id, expected_record_version),
        )
    if cursor.rowcount == 0:
        existing = get_event(connection, event_id)
        if existing is None:
            raise RecordNotFoundError(f"Event {event_id} does not exist")
        raise RecordConflictError(
            f"Event {event_id} was changed by another operation "
            f"(expected version {expected_record_version}, "
            f"current version {existing.record_version})"
        )


def record_template_version(
    connection: sqlite3.Connection,
    *,
    event_type: str,
    version: int,
    definition: dict[str, Any],
    project_id: int | None = None,
    is_active: bool = True,
    now: str | None = None,
) -> int:
    timestamp = now or utc_now_iso()
    definition_json = json.dumps(definition, ensure_ascii=False, sort_keys=True)
    if project_id is None:
        existing = connection.execute(
            """
            SELECT id FROM templates
            WHERE project_id IS NULL AND event_type = ? AND version = ?
            """,
            (event_type, version),
        ).fetchone()
    else:
        existing = connection.execute(
            """
            SELECT id FROM templates
            WHERE project_id = ? AND event_type = ? AND version = ?
            """,
            (project_id, event_type, version),
        ).fetchone()
    if existing is not None:
        template_id = int(existing["id"])
        connection.execute(
            "UPDATE templates SET definition_json = ?, is_active = ? WHERE id = ?",
            (definition_json, int(is_active), template_id),
        )
    else:
        cursor = connection.execute(
            """
            INSERT INTO templates (
                project_id, event_type, version, definition_json, is_active, created_at
            ) VALUES (?, ?, ?, ?, 0, ?)
            """,
            (project_id, event_type, version, definition_json, timestamp),
        )
        template_id = int(cursor.lastrowid)
    if is_active:
        if project_id is None:
            connection.execute(
                """
                UPDATE templates SET is_active = CASE WHEN id = ? THEN 1 ELSE 0 END
                WHERE project_id IS NULL AND event_type = ?
                """,
                (template_id, event_type),
            )
        else:
            connection.execute(
                """
                UPDATE templates SET is_active = CASE WHEN id = ? THEN 1 ELSE 0 END
                WHERE project_id = ? AND event_type = ?
                """,
                (template_id, project_id, event_type),
            )
    return template_id


def list_template_versions(
    connection: sqlite3.Connection,
    event_type: str,
    *,
    project_id: int | None = None,
) -> list[dict[str, Any]]:
    if project_id is None:
        rows = connection.execute(
            """
            SELECT * FROM templates
            WHERE project_id IS NULL AND event_type = ?
            ORDER BY version ASC, id ASC
            """,
            (event_type,),
        ).fetchall()
    else:
        rows = connection.execute(
            """
            SELECT * FROM templates
            WHERE project_id = ? AND event_type = ?
            ORDER BY version ASC, id ASC
            """,
            (project_id, event_type),
        ).fetchall()
    return [
        {
            "id": int(row["id"]),
            "project_id": row["project_id"],
            "event_type": row["event_type"],
            "version": int(row["version"]),
            "definition": json.loads(row["definition_json"]),
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]


class ProjectRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    def create(self, name: str) -> ProjectRecord:
        with self._database.connect() as connection:
            return create_project(connection, name)

    def get(self, project_id: int) -> ProjectRecord | None:
        with self._database.connect() as connection:
            return get_project(connection, project_id)

    def list(self) -> list[ProjectRecord]:
        with self._database.connect() as connection:
            return list_projects(connection)

    def get_or_create_default(self, name: str = "Untitled project") -> ProjectRecord:
        with self._database.connect() as connection:
            return get_or_create_default_project(connection, name)


class EventRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    def create(self, record: EventRecord) -> EventRecord:
        with self._database.connect() as connection:
            return create_event(connection, record)

    def get(self, event_id: int) -> EventRecord | None:
        with self._database.connect() as connection:
            return get_event(connection, event_id)

    def list(self, project_id: int) -> list[EventRecord]:
        with self._database.connect() as connection:
            return list_events(connection, project_id)

    def update(
        self, record: EventRecord, *, expected_record_version: int | None = None
    ) -> EventRecord:
        with self._database.connect() as connection:
            return update_event(connection, record, expected_record_version=expected_record_version)

    def delete(self, event_id: int, *, expected_record_version: int | None = None) -> None:
        with self._database.connect() as connection:
            delete_event(connection, event_id, expected_record_version=expected_record_version)


class TemplateRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    def record_version(
        self,
        *,
        event_type: str,
        version: int,
        definition: dict[str, Any],
        project_id: int | None = None,
        is_active: bool = True,
    ) -> int:
        with self._database.connect() as connection:
            return record_template_version(
                connection,
                event_type=event_type,
                version=version,
                definition=definition,
                project_id=project_id,
                is_active=is_active,
            )

    def list_versions(
        self, event_type: str, *, project_id: int | None = None
    ) -> list[dict[str, Any]]:
        with self._database.connect() as connection:
            return list_template_versions(connection, event_type, project_id=project_id)
