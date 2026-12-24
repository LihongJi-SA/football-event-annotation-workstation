from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

from app.annotation.schema import EventSchema
from app.annotation.validation import validate_event_record
from app.database.connection import Database
from app.database.migrations import MIGRATIONS, current_version
from app.database.repositories import list_events
from app.history.history_repository import list_history


@dataclass(frozen=True, slots=True)
class IntegrityCheck:
    name: str
    ok: bool
    messages: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class IntegrityReport:
    checks: tuple[IntegrityCheck, ...]

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    @property
    def issues(self) -> tuple[str, ...]:
        items: list[str] = []
        for check in self.checks:
            if check.ok:
                continue
            messages = check.messages or ("check failed",)
            items.extend(f"{check.name}: {message}" for message in messages)
        return tuple(items)

    def summary(self) -> str:
        if self.ok:
            return "All integrity checks passed."
        count = len(self.issues)
        return f"{count} integrity problem(s) found."


def _check_sqlite_integrity(connection: sqlite3.Connection) -> list[str]:
    rows = connection.execute("PRAGMA integrity_check").fetchall()
    return [str(row[0]) for row in rows if str(row[0]).strip().lower() != "ok"]


def _check_foreign_keys(connection: sqlite3.Connection) -> list[str]:
    rows = connection.execute("PRAGMA foreign_key_check").fetchall()
    return [
        f"table {row[0]} row {row[1]} references missing row in {row[2]} (fk {row[3]})"
        for row in rows
    ]


def _check_schema_version(connection: sqlite3.Connection) -> list[str]:
    current = current_version(connection)
    expected = max((migration.version for migration in MIGRATIONS), default=0)
    if current != expected:
        return [f"database schema version {current} does not match expected version {expected}"]
    return []


def _check_templates(connection: sqlite3.Connection) -> list[str]:
    messages: list[str] = []
    rows = connection.execute(
        "SELECT id, event_type, version, definition_json FROM templates ORDER BY id ASC"
    ).fetchall()
    for row in rows:
        label = f"template #{row['id']} ({row['event_type']} v{row['version']})"
        try:
            definition = json.loads(row["definition_json"])
        except (TypeError, json.JSONDecodeError) as exc:
            messages.append(f"{label}: invalid definition JSON: {exc}")
            continue
        if not isinstance(definition, dict):
            messages.append(f"{label}: definition must be a JSON object")
    return messages


def _check_events(
    connection: sqlite3.Connection, project_id: int, schema: EventSchema
) -> list[str]:
    messages: list[str] = []
    try:
        events = list_events(connection, project_id)
    except (sqlite3.Error, ValueError, TypeError, KeyError) as exc:
        return [f"event rows cannot be decoded: {exc}"]
    for record in events:
        if record.extra is not None and not isinstance(record.extra, dict):
            messages.append(f"event #{record.id}: additional attributes must be a JSON object")
        if record.template_snapshot is not None and not isinstance(record.template_snapshot, dict):
            messages.append(f"event #{record.id}: template snapshot must be a JSON object")
        for issue in validate_event_record(record, schema):
            messages.append(f"event #{record.id} ({record.event_type}): {issue}")
    return messages


def _check_history(connection: sqlite3.Connection, project_id: int) -> list[str]:
    messages: list[str] = []
    try:
        entries = list_history(connection, project_id)
    except (sqlite3.Error, ValueError, TypeError, KeyError) as exc:
        return [f"history rows cannot be decoded: {exc}"]
    for entry in entries:
        try:
            entry.command()
        except (ValueError, TypeError) as exc:
            messages.append(f"history #{entry.id}: invalid command: {exc}")
        if entry.undo_count < 0 or entry.redo_count < 0:
            messages.append(f"history #{entry.id}: audit counters must not be negative")
    return messages


def _check_project_state(connection: sqlite3.Connection) -> list[str]:
    messages: list[str] = []
    rows = connection.execute("SELECT id, last_state_json FROM projects ORDER BY id ASC").fetchall()
    for row in rows:
        raw = row["last_state_json"]
        if raw is None:
            continue
        try:
            state = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            messages.append(f"project #{row['id']}: workspace state is invalid JSON: {exc}")
            continue
        if not isinstance(state, dict):
            messages.append(f"project #{row['id']}: workspace state must be a JSON object")
    app_rows = connection.execute(
        "SELECT key, value_json FROM app_state ORDER BY key ASC"
    ).fetchall()
    for row in app_rows:
        try:
            json.loads(row["value_json"])
        except (TypeError, json.JSONDecodeError) as exc:
            messages.append(f"app_state {row['key']!r}: invalid JSON: {exc}")
    return messages


def _run_check(name: str, check: Callable[[], list[str]]) -> IntegrityCheck:
    try:
        messages = check()
    except sqlite3.Error as exc:
        messages = [f"query failed: {exc}"]
    except Exception as exc:
        messages = [f"check failed: {exc}"]
    return IntegrityCheck(name=name, ok=not messages, messages=tuple(messages))


def check_project_integrity(
    database: Database, project_id: int, schema: EventSchema
) -> IntegrityReport:
    with database.connect() as connection:
        checks = (
            _run_check("sqlite integrity", lambda: _check_sqlite_integrity(connection)),
            _run_check("foreign keys", lambda: _check_foreign_keys(connection)),
            _run_check("schema version", lambda: _check_schema_version(connection)),
            _run_check("templates", lambda: _check_templates(connection)),
            _run_check("project state", lambda: _check_project_state(connection)),
            _run_check("events", lambda: _check_events(connection, project_id, schema)),
            _run_check("event history", lambda: _check_history(connection, project_id)),
        )
    return IntegrityReport(checks=checks)
