from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from app.annotation.event_model import EventRecord
from app.database.connection import Database
from app.database.repositories import RecordConflictError
from app.database.repositories import delete_event as repo_delete_event
from app.database.repositories import get_event as repo_get_event
from app.database.repositories import restore_event as repo_restore_event
from app.database.repositories import update_event as repo_update_event
from app.history.command import (
    OPERATION_CREATE,
    OPERATION_DELETE,
    OPERATION_RESTORE,
    OPERATION_UPDATE,
    EventCommand,
    HistoryCorruptionError,
)
from app.history.history_repository import (
    HistoryAvailability,
    HistoryError,
    HistoryNotFoundError,
    HistoryRecord,
    append_command,
    get_history_entry,
    history_availability,
    latest_redoable,
    latest_undoable,
    list_history,
    mark_entry_redone,
    mark_entry_undone,
)


class CommandError(HistoryError):
    pass


class NothingToUndoError(CommandError):
    pass


class NothingToRedoError(CommandError):
    pass


@dataclass(frozen=True, slots=True)
class HistoryActionResult:
    action: str
    entry: HistoryRecord
    event: EventRecord | None
    description: str


def _content_key(record: EventRecord) -> tuple:
    return (
        record.half,
        record.match_time_ms,
        record.event_type,
        record.team,
        record.from_player,
        record.from_x,
        record.from_y,
        record.to_player,
        record.to_x,
        record.to_y,
        record.score,
        record.video_elapsed_ms,
        record.frame_index,
        record.video_pts,
        record.video_time_base,
        record.extra,
        record.template_version,
        record.template_snapshot,
    )


class CommandManager:
    def __init__(self, database: Database, project_id: int, schema_version: int) -> None:
        self._database = database
        self._project_id = project_id
        self._schema_version = schema_version

    @property
    def project_id(self) -> int:
        return self._project_id

    def history(self) -> list[HistoryRecord]:
        with self._database.connect() as connection:
            return list_history(connection, self._project_id)

    def availability(self) -> HistoryAvailability:
        with self._database.connect() as connection:
            return history_availability(connection, self._project_id)

    def get_entry(self, history_id: int) -> HistoryRecord | None:
        with self._database.connect() as connection:
            return get_history_entry(connection, history_id)

    def _delete_existing(self, connection: sqlite3.Connection, event_id: int | None) -> None:
        if event_id is None:
            raise CommandError("History entry does not reference an event")
        existing = repo_get_event(connection, event_id)
        if existing is None:
            raise CommandError(
                f"Event #{event_id} no longer exists; cannot apply history operation."
            )
        try:
            repo_delete_event(
                connection,
                event_id,
                expected_record_version=existing.record_version,
            )
        except RecordConflictError as exc:
            raise CommandError(str(exc)) from exc

    def _update_existing(
        self,
        connection: sqlite3.Connection,
        event_id: int | None,
        target: EventRecord,
    ) -> EventRecord:
        if event_id is None:
            raise CommandError("History entry does not reference an event")
        existing = repo_get_event(connection, event_id)
        if existing is None:
            raise CommandError(
                f"Event #{event_id} no longer exists; cannot restore its history state."
            )
        prepared = target.with_metadata(
            id=existing.id,
            project_id=existing.project_id,
            record_version=existing.record_version,
            created_at=existing.created_at,
            updated_at=existing.updated_at,
        )
        try:
            return repo_update_event(
                connection,
                prepared,
                expected_record_version=existing.record_version,
            )
        except RecordConflictError as exc:
            raise CommandError(str(exc)) from exc

    def _restore_record(self, connection: sqlite3.Connection, record: EventRecord) -> EventRecord:
        if record.project_id is not None and record.project_id != self._project_id:
            raise CommandError("History event belongs to a different project")
        if record.id is not None and repo_get_event(connection, record.id) is not None:
            raise CommandError(
                f"Event #{record.id} already exists; cannot restore it from history."
            )
        prepared = record.with_metadata(project_id=self._project_id)
        return repo_restore_event(connection, prepared)

    def _apply_reverse(
        self, connection: sqlite3.Connection, command: EventCommand
    ) -> EventRecord | None:
        if command.operation == OPERATION_CREATE:
            self._delete_existing(connection, command.event_id)
            return None
        if command.operation == OPERATION_UPDATE:
            assert command.before is not None
            return self._update_existing(connection, command.event_id, command.before)
        if command.operation == OPERATION_DELETE:
            assert command.before is not None
            return self._restore_record(connection, command.before)
        self._delete_existing(connection, command.event_id)
        return None

    def _apply_forward(
        self, connection: sqlite3.Connection, command: EventCommand
    ) -> EventRecord | None:
        if command.operation in (OPERATION_CREATE, OPERATION_RESTORE):
            assert command.after is not None
            return self._restore_record(connection, command.after)
        if command.operation == OPERATION_UPDATE:
            assert command.after is not None
            return self._update_existing(connection, command.event_id, command.after)
        self._delete_existing(connection, command.event_id)
        return None

    def _command_for(self, entry: HistoryRecord) -> EventCommand:
        try:
            return entry.command()
        except (ValueError, HistoryCorruptionError) as exc:
            raise CommandError(f"History entry #{entry.id} is corrupt: {exc}") from exc

    def undo(self) -> HistoryActionResult:
        with self._database.connect() as connection:
            entry = latest_undoable(connection, self._project_id)
            if entry is None:
                raise NothingToUndoError("Nothing to undo.")
            command = self._command_for(entry)
            event = self._apply_reverse(connection, command)
            updated = mark_entry_undone(connection, entry.id)
        return HistoryActionResult(
            action="undo",
            entry=updated,
            event=event,
            description=f"Undid {command.describe()}",
        )

    def redo(self) -> HistoryActionResult:
        with self._database.connect() as connection:
            entry = latest_redoable(connection, self._project_id)
            if entry is None:
                raise NothingToRedoError("Nothing to redo.")
            command = self._command_for(entry)
            event = self._apply_forward(connection, command)
            updated = mark_entry_redone(connection, entry.id)
        return HistoryActionResult(
            action="redo",
            entry=updated,
            event=event,
            description=f"Redid {command.describe()}",
        )

    def recover(self, history_id: int) -> HistoryActionResult:
        with self._database.connect() as connection:
            entry = get_history_entry(connection, history_id)
            if entry is None or entry.project_id != self._project_id:
                raise HistoryNotFoundError(f"History entry #{history_id} does not exist.")
            command = self._command_for(entry)
            current = (
                repo_get_event(connection, entry.event_id) if entry.event_id is not None else None
            )
            if command.operation == OPERATION_DELETE:
                if current is not None:
                    raise CommandError(f"Event #{entry.event_id} still exists; nothing to recover.")
                assert command.before is not None
                target = command.before
                restored = self._restore_record(connection, target)
                new_command = EventCommand(
                    operation=OPERATION_RESTORE,
                    event_id=restored.id,
                    before=None,
                    after=restored,
                )
            elif command.operation == OPERATION_UPDATE:
                assert command.before is not None
                target = command.before
                if current is not None:
                    if _content_key(current) == _content_key(target):
                        raise CommandError(
                            f"Event #{entry.event_id} already matches the selected history state."
                        )
                    restored = self._update_existing(connection, entry.event_id, target)
                    new_command = EventCommand(
                        operation=OPERATION_UPDATE,
                        event_id=restored.id,
                        before=current,
                        after=restored,
                    )
                else:
                    restored = self._restore_record(connection, target)
                    new_command = EventCommand(
                        operation=OPERATION_RESTORE,
                        event_id=restored.id,
                        before=None,
                        after=restored,
                    )
            elif command.operation in (OPERATION_CREATE, OPERATION_RESTORE):
                if current is not None:
                    raise CommandError(
                        f"Event #{entry.event_id} already exists; nothing to recover."
                    )
                assert command.after is not None
                restored = self._restore_record(connection, command.after)
                new_command = EventCommand(
                    operation=OPERATION_RESTORE,
                    event_id=restored.id,
                    before=None,
                    after=restored,
                )
            else:
                raise CommandError(f"History entry #{history_id} cannot be recovered.")
            new_entry = append_command(
                connection,
                project_id=self._project_id,
                command=new_command,
                schema_version=self._schema_version,
                supersede_redo=True,
            )
        return HistoryActionResult(
            action="recover",
            entry=new_entry,
            event=restored,
            description=f"Recovered event #{restored.id} from history #{history_id}",
        )
