from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from app.annotation.event_model import EventRecord
from app.history.command import (
    EventCommand,
    HistoryCorruptionError,
    record_to_state,
    state_to_record,
)


class HistoryError(RuntimeError):
    pass


class HistoryNotFoundError(HistoryError):
    pass


@dataclass(frozen=True, slots=True)
class HistoryRecord:
    id: int
    project_id: int
    event_id: int | None
    entity_type: str
    operation: str
    before: EventRecord | None
    after: EventRecord | None
    created_at: str
    undone: bool = False
    superseded: bool = False
    undo_count: int = 0
    redo_count: int = 0
    redo_of: int | None = None
    schema_version: int | None = None

    def command(self) -> EventCommand:
        return EventCommand(
            operation=self.operation,
            event_id=self.event_id,
            before=self.before,
            after=self.after,
        )

    def describe(self) -> str:
        try:
            return self.command().describe()
        except (ValueError, HistoryCorruptionError):
            return f"{self.operation} event #{self.event_id}"

    @property
    def status(self) -> str:
        if self.superseded:
            return "superseded"
        if self.undone:
            return "undone"
        return "active"


@dataclass(frozen=True, slots=True)
class HistoryAvailability:
    can_undo: bool
    can_redo: bool
    undo_entry: HistoryRecord | None
    redo_entry: HistoryRecord | None


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _encode_state(record: EventRecord | None) -> str | None:
    if record is None:
        return None
    return json.dumps(record_to_state(record), ensure_ascii=False, sort_keys=True)


def _decode_state(raw: Any, *, history_id: int, label: str) -> EventRecord | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise HistoryCorruptionError(f"History #{history_id} {label} state is not JSON text")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HistoryCorruptionError(
            f"History #{history_id} {label} state is invalid JSON: {exc}"
        ) from exc
    return state_to_record(payload)


def _row_to_history(row: sqlite3.Row) -> HistoryRecord:
    history_id = int(row["id"])
    try:
        before = _decode_state(row["before_json"], history_id=history_id, label="before")
        after = _decode_state(row["after_json"], history_id=history_id, label="after")
        return HistoryRecord(
            id=history_id,
            project_id=int(row["project_id"]),
            event_id=row["event_id"],
            entity_type=str(row["entity_type"]),
            operation=str(row["operation"]),
            before=before,
            after=after,
            created_at=str(row["created_at"]),
            undone=bool(row["undone"]),
            superseded=bool(row["superseded"]),
            undo_count=int(row["undo_count"]),
            redo_count=int(row["redo_count"]),
            redo_of=row["redo_of"],
            schema_version=row["schema_version"],
        )
    except (KeyError, TypeError, ValueError, HistoryCorruptionError) as exc:
        if isinstance(exc, HistoryCorruptionError):
            raise
        raise HistoryCorruptionError(f"History #{history_id} row is malformed: {exc}") from exc


def append_command(
    connection: sqlite3.Connection,
    *,
    project_id: int,
    command: EventCommand,
    schema_version: int | None = None,
    now: str | None = None,
    supersede_redo: bool = True,
) -> HistoryRecord:
    if command.operation in {"create", "update", "delete", "restore"} and supersede_redo:
        connection.execute(
            """
            UPDATE event_history SET superseded = 1
            WHERE project_id = ? AND entity_type = 'event'
              AND undone = 1 AND superseded = 0
            """,
            (project_id,),
        )
    timestamp = now or utc_now_iso()
    cursor = connection.execute(
        """
        INSERT INTO event_history (
            project_id, event_id, entity_type, entity_id, operation,
            before_json, after_json, created_at, undone, redo_of, schema_version,
            superseded, undo_count, redo_count
        ) VALUES (?, ?, 'event', ?, ?, ?, ?, ?, 0, NULL, ?, 0, 0, 0)
        """,
        (
            project_id,
            command.event_id,
            command.event_id,
            command.operation,
            _encode_state(command.before),
            _encode_state(command.after),
            timestamp,
            schema_version,
        ),
    )
    history_id = int(cursor.lastrowid)
    return HistoryRecord(
        id=history_id,
        project_id=project_id,
        event_id=command.event_id,
        entity_type="event",
        operation=command.operation,
        before=command.before,
        after=command.after,
        created_at=timestamp,
        undone=False,
        superseded=False,
        undo_count=0,
        redo_count=0,
        redo_of=None,
        schema_version=schema_version,
    )


def get_history_entry(connection: sqlite3.Connection, history_id: int) -> HistoryRecord | None:
    row = connection.execute(
        "SELECT * FROM event_history WHERE id = ?",
        (history_id,),
    ).fetchone()
    return _row_to_history(row) if row is not None else None


def list_history(
    connection: sqlite3.Connection,
    project_id: int,
    *,
    entity_type: str = "event",
) -> list[HistoryRecord]:
    rows = connection.execute(
        """
        SELECT * FROM event_history
        WHERE project_id = ? AND entity_type = ?
        ORDER BY id ASC
        """,
        (project_id, entity_type),
    ).fetchall()
    return [_row_to_history(row) for row in rows]


def latest_undoable(connection: sqlite3.Connection, project_id: int) -> HistoryRecord | None:
    row = connection.execute(
        """
        SELECT * FROM event_history
        WHERE project_id = ? AND entity_type = 'event'
          AND undone = 0 AND superseded = 0
        ORDER BY id DESC LIMIT 1
        """,
        (project_id,),
    ).fetchone()
    return _row_to_history(row) if row is not None else None


def latest_redoable(connection: sqlite3.Connection, project_id: int) -> HistoryRecord | None:
    row = connection.execute(
        """
        SELECT * FROM event_history
        WHERE project_id = ? AND entity_type = 'event'
          AND undone = 1 AND superseded = 0
        ORDER BY id ASC LIMIT 1
        """,
        (project_id,),
    ).fetchone()
    return _row_to_history(row) if row is not None else None


def history_availability(connection: sqlite3.Connection, project_id: int) -> HistoryAvailability:
    undo_entry = latest_undoable(connection, project_id)
    redo_entry = latest_redoable(connection, project_id)
    return HistoryAvailability(
        can_undo=undo_entry is not None,
        can_redo=redo_entry is not None,
        undo_entry=undo_entry,
        redo_entry=redo_entry,
    )


def mark_entry_undone(connection: sqlite3.Connection, history_id: int) -> HistoryRecord:
    cursor = connection.execute(
        """
        UPDATE event_history
        SET undone = 1, undo_count = undo_count + 1
        WHERE id = ?
        """,
        (history_id,),
    )
    if cursor.rowcount == 0:
        raise HistoryNotFoundError(f"History entry #{history_id} does not exist")
    entry = get_history_entry(connection, history_id)
    if entry is None:
        raise HistoryNotFoundError(f"History entry #{history_id} does not exist")
    return entry


def mark_entry_redone(connection: sqlite3.Connection, history_id: int) -> HistoryRecord:
    cursor = connection.execute(
        """
        UPDATE event_history
        SET undone = 0, redo_count = redo_count + 1
        WHERE id = ?
        """,
        (history_id,),
    )
    if cursor.rowcount == 0:
        raise HistoryNotFoundError(f"History entry #{history_id} does not exist")
    entry = get_history_entry(connection, history_id)
    if entry is None:
        raise HistoryNotFoundError(f"History entry #{history_id} does not exist")
    return entry


def update_history_record(entry: HistoryRecord, **changes: Any) -> HistoryRecord:
    return replace(entry, **changes)
