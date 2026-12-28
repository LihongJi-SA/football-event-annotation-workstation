from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from app.annotation.event_model import EventRecord
from app.annotation.schema import EventSchema, load_event_schema
from app.annotation.templates import EventTemplate, TemplateField, TemplateManager
from app.annotation.validation import (
    EventValidationError,
    ValidationIssue,
    ensure_valid_event,
    validate_event_record,
)
from app.database.connection import Database
from app.database.integrity import IntegrityReport, check_project_integrity
from app.database.repositories import (
    ProjectRecord,
    RecordNotFoundError,
    RepositoryError,
    create_event,
    delete_event,
    get_app_state,
    get_event,
    get_or_create_default_project,
    get_project,
    list_events,
    record_template_version,
    set_app_state,
    update_event,
    update_project_state,
)
from app.export.csv_export import export_legacy_csv, parse_legacy_csv_file
from app.export.json_export import export_events_json
from app.export.shot_json import (
    ShotJsonError,
    parse_shot_json_file,
    shot_event_key,
)
from app.export.shot_json import export_shot_json as export_shot_json_file
from app.history.command import (
    OPERATION_CREATE,
    OPERATION_DELETE,
    OPERATION_UPDATE,
    EventCommand,
)
from app.history.command_manager import CommandManager, HistoryActionResult
from app.history.history_repository import (
    HistoryAvailability,
    HistoryRecord,
    append_command,
    history_availability,
)


@dataclass(frozen=True, slots=True)
class ImportResult:
    imported_count: int
    records: tuple[EventRecord, ...]


@dataclass(frozen=True, slots=True)
class ShotImportResult:
    entry_count: int
    matched_count: int
    updated_count: int
    unchanged_count: int
    updated_records: tuple[EventRecord, ...]
    unmatched: tuple[str, ...]
    ambiguous: tuple[str, ...]


def _event_sort_key(record: EventRecord) -> tuple[int, int, int]:
    return (
        record.half if record.half is not None else 0,
        record.match_time_ms if record.match_time_ms is not None else 0,
        record.id if record.id is not None else 0,
    )


def _duplicate_event_in(
    events: list[EventRecord] | tuple[EventRecord, ...],
    half: int | None,
    frame_index: int | None,
    match_time_ms: int | None,
    event_type: str,
) -> EventRecord | None:
    for existing in events:
        if (
            existing.half == half
            and existing.frame_index == frame_index
            and existing.match_time_ms == match_time_ms
            and existing.event_type == event_type
        ):
            return existing
    return None


def duplicate_event_message(existing: EventRecord) -> str:
    return (
        "Duplicate event: Half, Frame, Match time, and Event type match "
        f"existing event #{existing.id}"
    )


class EventService:
    def __init__(
        self,
        database: Database,
        schema: EventSchema,
        templates: TemplateManager,
        project: ProjectRecord,
        events: list[EventRecord] | tuple[EventRecord, ...] = (),
    ) -> None:
        self._database = database
        self._schema = schema
        self._templates = templates
        self._project = project
        self._status_history_key = f"status_history:{project.id}"
        self._events: list[EventRecord] = sorted(events, key=_event_sort_key)
        self._history_manager = CommandManager(database, project.id, schema.schema_version)
        with self._database.connect() as connection:
            last = get_app_state(connection, "last_event_type")
            stored_history = get_app_state(connection, self._status_history_key, [])
            self._status_history: list[dict[str, str]] = (
                [dict(item) for item in stored_history if isinstance(item, dict)]
                if isinstance(stored_history, list)
                else []
            )
            self._history_availability = history_availability(connection, project.id)
        if isinstance(last, str) and last in schema.event_types:
            self.last_used_event_type = last
        elif schema.event_types:
            self.last_used_event_type = schema.event_types[0]
        else:
            self.last_used_event_type = ""

    @classmethod
    def open(
        cls,
        database_path: str | Path,
        *,
        schema: EventSchema | None = None,
        templates: TemplateManager | None = None,
        project_name: str = "Untitled project",
        progress: Callable[[str], None] | None = None,
        load_events: bool = True,
    ) -> EventService:
        loaded_schema = schema if schema is not None else load_event_schema()
        manager = templates if templates is not None else TemplateManager(loaded_schema)
        database = Database(database_path)
        database.initialize()
        if load_events and progress is not None:
            progress("events")
        with database.connect() as connection:
            project = get_or_create_default_project(connection, project_name)
            events = list_events(connection, project.id) if load_events else []
        if progress is not None:
            progress("history")
        service = cls(database, loaded_schema, manager, project, events)
        service.sync_active_templates()
        return service

    @property
    def database(self) -> Database:
        return self._database

    @property
    def schema(self) -> EventSchema:
        return self._schema

    @property
    def templates(self) -> TemplateManager:
        return self._templates

    @property
    def project(self) -> ProjectRecord:
        return self._project

    @property
    def events(self) -> tuple[EventRecord, ...]:
        return tuple(self._events)

    def event_count(self) -> int:
        return len(self._events)

    def reload_events(self) -> tuple[EventRecord, ...]:
        with self._database.connect() as connection:
            events = list_events(connection, self._project.id)
        self._events = sorted(events, key=_event_sort_key)
        return tuple(self._events)

    def _normalize_event_type(self, value: Any) -> str:
        if value is None or (isinstance(value, str) and not value.strip()):
            raise EventValidationError([ValidationIssue("event", "is required")])
        if not isinstance(value, str):
            raise EventValidationError([ValidationIssue("event", "must be text")])
        try:
            return self._schema.normalize_event_type(value)
        except ValueError as exc:
            raise EventValidationError([ValidationIssue("event", str(exc))]) from exc

    def template_for_event(self, record: EventRecord) -> EventTemplate:
        if record.template_snapshot is not None:
            return self._templates.template_from_snapshot(record.template_snapshot)
        active = self._templates.maybe_get(record.event_type)
        if active is not None:
            return active
        raise EventValidationError(
            [ValidationIssue("event", f"no template defined for {record.event_type!r}")]
        )

    def active_template(self, event_type: str) -> EventTemplate:
        active = self._templates.maybe_get(event_type)
        if active is None:
            raise EventValidationError(
                [ValidationIssue("event", f"no template defined for {event_type!r}")]
            )
        return active

    def validate(
        self, record: EventRecord, template: EventTemplate | None = None
    ) -> list[ValidationIssue]:
        return validate_event_record(record, self._schema, template)

    def find_duplicate_event(self, record: EventRecord) -> EventRecord | None:
        event_type = record.event_type
        if isinstance(event_type, str):
            try:
                event_type = self._schema.normalize_event_type(event_type)
            except ValueError:
                pass
        return _duplicate_event_in(
            self._events,
            record.half,
            record.frame_index,
            record.match_time_ms,
            event_type,
        )

    def create_event(self, record: EventRecord) -> EventRecord:
        if record.project_id is not None and record.project_id != self._project.id:
            raise RepositoryError("Event record belongs to a different project")
        event_type = self._normalize_event_type(record.event_type)
        template = self.active_template(event_type)
        working = replace(record, event_type=event_type)
        ensure_valid_event(working, self._schema, template)
        prepared = working.with_metadata(
            project_id=self._project.id,
            template_version=template.version,
            template_snapshot=template.to_snapshot(self._schema),
            id=None,
            record_version=1,
            created_at=None,
            updated_at=None,
        )
        with self._database.connect() as connection:
            existing_events = list_events(connection, self._project.id)
            duplicate = _duplicate_event_in(
                existing_events,
                working.half,
                working.frame_index,
                working.match_time_ms,
                event_type,
            )
            if duplicate is not None:
                raise EventValidationError(
                    [ValidationIssue("event", duplicate_event_message(duplicate))]
                )
            saved = create_event(connection, prepared)
            append_command(
                connection,
                project_id=self._project.id,
                command=EventCommand(
                    operation=OPERATION_CREATE,
                    event_id=saved.id,
                    before=None,
                    after=saved,
                ),
                schema_version=self._schema.schema_version,
            )
            set_app_state(connection, "last_event_type", event_type)
            events = list_events(connection, self._project.id)
        self._events = sorted(events, key=_event_sort_key)
        self.last_used_event_type = event_type
        self._refresh_history_availability()
        return saved

    def update_event(
        self, record: EventRecord, *, expected_record_version: int | None = None
    ) -> EventRecord:
        if record.id is None:
            raise RepositoryError("Event record requires id for update")
        with self._database.connect() as connection:
            existing = get_event(connection, record.id)
            if existing is None:
                raise RecordNotFoundError(f"Event {record.id} does not exist")
            if existing.project_id != self._project.id:
                raise RepositoryError("Event record belongs to a different project")
            event_type = self._normalize_event_type(record.event_type)
            working = replace(record, event_type=event_type)
            if event_type == existing.event_type:
                template = self._templates.template_for_event(
                    existing.event_type, existing.template_snapshot
                )
                template_version = (
                    existing.template_version
                    if existing.template_version is not None
                    else template.version
                )
                template_snapshot = (
                    existing.template_snapshot
                    if existing.template_snapshot is not None
                    else template.to_snapshot(self._schema)
                )
            else:
                template = self.active_template(event_type)
                template_version = template.version
                template_snapshot = template.to_snapshot(self._schema)
            ensure_valid_event(working, self._schema, template)
            prepared = working.with_metadata(
                project_id=self._project.id,
                template_version=template_version,
                template_snapshot=template_snapshot,
            )
            expected = (
                expected_record_version
                if expected_record_version is not None
                else record.record_version
            )
            saved = update_event(connection, prepared, expected_record_version=expected)
            append_command(
                connection,
                project_id=self._project.id,
                command=EventCommand(
                    operation=OPERATION_UPDATE,
                    event_id=saved.id,
                    before=existing,
                    after=saved,
                ),
                schema_version=self._schema.schema_version,
            )
            events = list_events(connection, self._project.id)
        self._events = sorted(events, key=_event_sort_key)
        self._refresh_history_availability()
        return saved

    def delete_event(self, event_id: int, *, expected_record_version: int | None = None) -> None:
        with self._database.connect() as connection:
            existing = get_event(connection, event_id)
            if existing is None:
                raise RecordNotFoundError(f"Event {event_id} does not exist")
            if existing.project_id != self._project.id:
                raise RepositoryError("Event record belongs to a different project")
            delete_event(
                connection,
                event_id,
                expected_record_version=expected_record_version,
            )
            append_command(
                connection,
                project_id=self._project.id,
                command=EventCommand(
                    operation=OPERATION_DELETE,
                    event_id=event_id,
                    before=existing,
                    after=None,
                ),
                schema_version=self._schema.schema_version,
            )
            events = list_events(connection, self._project.id)
        self._events = sorted(events, key=_event_sort_key)
        self._refresh_history_availability()

    def get_event(self, event_id: int) -> EventRecord | None:
        with self._database.connect() as connection:
            return get_event(connection, event_id)

    def _refresh_history_availability(self) -> None:
        with self._database.connect() as connection:
            self._history_availability = history_availability(connection, self._project.id)

    @property
    def history_manager(self) -> CommandManager:
        return self._history_manager

    @property
    def history_availability(self) -> HistoryAvailability:
        return self._history_availability

    @property
    def can_undo(self) -> bool:
        return self._history_availability.can_undo

    @property
    def can_redo(self) -> bool:
        return self._history_availability.can_redo

    def history(self) -> list[HistoryRecord]:
        return self._history_manager.history()

    def undo(self) -> HistoryActionResult:
        result = self._history_manager.undo()
        self.reload_events()
        self._refresh_history_availability()
        return result

    def redo(self) -> HistoryActionResult:
        result = self._history_manager.redo()
        self.reload_events()
        self._refresh_history_availability()
        return result

    def recover_event(self, history_id: int) -> HistoryActionResult:
        result = self._history_manager.recover(history_id)
        self.reload_events()
        self._refresh_history_availability()
        return result

    def backup_database(self, destination: str | Path) -> Path:
        destination_path = Path(destination)
        try:
            same_file = destination_path.resolve() == self._database.path.resolve()
        except OSError:
            same_file = False
        if same_file:
            raise RepositoryError("Backup destination must differ from the live project database")
        return self._database.backup(destination_path)

    def integrity_report(self) -> IntegrityReport:
        return check_project_integrity(self._database, self._project.id, self._schema)

    def workspace_state(self) -> dict[str, Any] | None:
        state = self._project.last_state
        return dict(state) if isinstance(state, dict) else None

    def import_csv(
        self,
        path: str | Path,
        *,
        profile_name: str = "legacy",
        replace_existing: bool = False,
    ) -> ImportResult:
        parsed = parse_legacy_csv_file(
            path,
            self._schema,
            self._templates.maybe_get,
            profile_name=profile_name,
        )
        saved_records: list[EventRecord] = []
        with self._database.connect() as connection:
            if replace_existing:
                for existing in list_events(connection, self._project.id):
                    connection.execute(
                        "DELETE FROM events WHERE project_id = ? AND id = ?",
                        (self._project.id, existing.id),
                    )
                    append_command(
                        connection,
                        project_id=self._project.id,
                        command=EventCommand(
                            operation=OPERATION_DELETE,
                            event_id=existing.id,
                            before=existing,
                            after=None,
                        ),
                        schema_version=self._schema.schema_version,
                    )
            for draft in parsed:
                prepared = draft.with_metadata(
                    project_id=self._project.id,
                    id=None,
                    record_version=1,
                    created_at=None,
                    updated_at=None,
                )
                saved = create_event(connection, prepared)
                saved_records.append(saved)
                append_command(
                    connection,
                    project_id=self._project.id,
                    command=EventCommand(
                        operation=OPERATION_CREATE,
                        event_id=saved.id,
                        before=None,
                        after=saved,
                    ),
                    schema_version=self._schema.schema_version,
                )
            events = list_events(connection, self._project.id)
        self._events = sorted(events, key=_event_sort_key)
        self._refresh_history_availability()
        return ImportResult(imported_count=len(saved_records), records=tuple(saved_records))

    def export_csv(self, path: str | Path, *, profile_name: str = "legacy") -> int:
        with self._database.connect() as connection:
            events = list_events(connection, self._project.id)
        return export_legacy_csv(path, events, self._schema, profile_name=profile_name)

    def export_json(self, path: str | Path) -> int:
        with self._database.connect() as connection:
            events = list_events(connection, self._project.id)
        return export_events_json(path, events, self._schema)

    def export_shot_json(self, path: str | Path) -> int:
        with self._database.connect() as connection:
            events = list_events(connection, self._project.id)
        return export_shot_json_file(path, events, self._schema)

    def import_shot_json(self, path: str | Path) -> ShotImportResult:
        parsed = parse_shot_json_file(path, self._schema)
        updated_records: list[EventRecord] = []
        unmatched: list[str] = []
        ambiguous: list[str] = []
        validation_errors: list[str] = []
        matched_count = 0
        unchanged_count = 0
        with self._database.connect() as connection:
            events = list_events(connection, self._project.id)
            by_key: dict[tuple[str, int], list[EventRecord]] = {}
            for event in events:
                key = shot_event_key(event)
                if key is not None:
                    by_key.setdefault(key, []).append(event)
            for entry in parsed.entries:
                candidates = by_key.get(entry.match_key, [])
                if not candidates:
                    unmatched.append(f"{entry.label}: no matching shot event")
                    continue
                if len(candidates) > 1:
                    ids = ", ".join(
                        str(event.id) for event in sorted(candidates, key=lambda item: item.id or 0)
                    )
                    ambiguous.append(f"{entry.label}: matches multiple shot events (ids {ids})")
                    continue
                matched_count += 1
                existing = candidates[0]
                values = entry.event_values()
                candidate = existing.set_values(values) if values else existing
                if candidate == existing:
                    unchanged_count += 1
                    continue
                try:
                    template = self.template_for_event(existing)
                    ensure_valid_event(candidate, self._schema, template)
                except EventValidationError as exc:
                    validation_errors.append(f"{entry.label}: {exc}")
                    continue
                saved = update_event(
                    connection, candidate, expected_record_version=existing.record_version
                )
                append_command(
                    connection,
                    project_id=self._project.id,
                    command=EventCommand(
                        operation=OPERATION_UPDATE,
                        event_id=saved.id,
                        before=existing,
                        after=saved,
                    ),
                    schema_version=self._schema.schema_version,
                )
                updated_records.append(saved)
            if validation_errors:
                raise ShotJsonError(validation_errors, context="shot.json import")
            events = list_events(connection, self._project.id)
        self._events = sorted(events, key=_event_sort_key)
        self._refresh_history_availability()
        return ShotImportResult(
            entry_count=len(parsed.entries),
            matched_count=matched_count,
            updated_count=len(updated_records),
            unchanged_count=unchanged_count,
            updated_records=tuple(updated_records),
            unmatched=tuple(unmatched),
            ambiguous=tuple(ambiguous),
        )

    def sync_active_templates(self) -> None:
        templates = self._templates.all_templates()
        with self._database.connect() as connection:
            for template in templates:
                record_template_version(
                    connection,
                    project_id=self._project.id,
                    event_type=template.event_type,
                    version=template.version,
                    definition=template.to_dict(),
                    is_active=True,
                )

    def save_template(
        self, event_type: str, label: str, fields: list[TemplateField] | tuple[TemplateField, ...]
    ) -> EventTemplate:
        template = self._templates.save_template(event_type, label, fields)
        with self._database.connect() as connection:
            record_template_version(
                connection,
                project_id=self._project.id,
                event_type=template.event_type,
                version=template.version,
                definition=template.to_dict(),
                is_active=True,
            )
        return template

    def reload_templates(self) -> None:
        self._templates.reload()
        self.sync_active_templates()

    def save_project_state(self, state: dict[str, Any]) -> None:
        with self._database.connect() as connection:
            update_project_state(connection, self._project.id, state)
            refreshed = get_project(connection, self._project.id)
        if refreshed is not None:
            self._project = refreshed

    def status_history(self) -> list[dict[str, str]]:
        return [dict(item) for item in self._status_history]

    def save_status_history(self, records: list[dict[str, Any]]) -> None:
        cleaned: list[dict[str, str]] = []
        for item in records:
            if not isinstance(item, dict):
                continue
            timestamp = item.get("timestamp")
            message = item.get("message")
            if isinstance(timestamp, str) and isinstance(message, str) and message.strip():
                cleaned.append({"timestamp": timestamp, "message": message})
        with self._database.connect() as connection:
            set_app_state(connection, self._status_history_key, cleaned)
        self._status_history = cleaned
