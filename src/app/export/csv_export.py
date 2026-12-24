from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.annotation.event_model import (
    COORDINATE_COMPONENT_ATTRS,
    SCHEMA_FIELD_ATTRS,
    EventRecord,
)
from app.annotation.schema import CsvProfile, EventSchema, SchemaField
from app.annotation.templates import EventTemplate
from app.annotation.validation import format_number, parse_field_text, validate_event_record
from app.video.time_mapping import format_clock, format_legacy_clock, parse_clock


@dataclass(frozen=True, slots=True)
class CsvRowError:
    row: int
    field: str | None
    message: str

    def __str__(self) -> str:
        location = f"row {self.row}"
        if self.field:
            location += f", column '{self.field}'"
        return f"{location}: {self.message}"


class CsvImportError(ValueError):
    def __init__(self, errors: Sequence[CsvRowError]) -> None:
        self.errors = tuple(errors)
        preview = "; ".join(str(error) for error in self.errors[:8])
        if len(self.errors) > 8:
            preview += f"; ... and {len(self.errors) - 8} more"
        super().__init__(f"CSV import failed ({len(self.errors)} error(s)): {preview}")


class CsvExportError(ValueError):
    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = tuple(errors)
        preview = "; ".join(self.errors[:8])
        if len(self.errors) > 8:
            preview += f"; ... and {len(self.errors) - 8} more"
        super().__init__(f"CSV export failed ({len(self.errors)} error(s)): {preview}")


def _profile_columns(schema: EventSchema, profile_name: str) -> dict[str, SchemaField]:
    profile = schema.profile(profile_name)
    column_fields: dict[str, SchemaField] = {}
    for column in profile.columns:
        matches = [
            field_def
            for field_def in schema.fields
            if not field_def.is_coordinate_pair and column in field_def.csv_columns(profile_name)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"CSV profile {profile_name!r}: column {column!r} does not map to exactly one "
                "schema field"
            )
        column_fields[column] = matches[0]
    return column_fields


def _map_headers(
    fieldnames: Sequence[str] | None,
    schema: EventSchema,
    profile: CsvProfile,
) -> tuple[dict[str, int], list[CsvRowError]]:
    errors: list[CsvRowError] = []
    if fieldnames is None:
        return {}, [CsvRowError(1, None, "missing CSV header row")]
    lookup: dict[str, str] = {}
    ambiguous_lower: set[str] = set()
    for column in profile.columns:
        expected = profile.header_for(column).strip()
        lookup[expected] = column
        lower = expected.lower()
        if lower in lookup and lookup[lower] != column:
            ambiguous_lower.add(lower)
        else:
            lookup.setdefault(lower, column)
            ambiguous_lower.difference_update({lower})
    indices: dict[str, int] = {}
    for index, raw_header in enumerate(fieldnames):
        if raw_header is None or not raw_header.strip():
            errors.append(CsvRowError(1, None, f"empty column header at position {index + 1}"))
            continue
        stripped = raw_header.strip()
        column = lookup.get(stripped)
        if column is None and stripped.lower() not in ambiguous_lower:
            column = lookup.get(stripped.lower())
        if column is None:
            errors.append(CsvRowError(1, None, f"unknown column header {raw_header!r}"))
            continue
        if column in indices:
            errors.append(CsvRowError(1, column, f"duplicate column header for {column!r}"))
            continue
        indices[column] = index
    missing = [
        column
        for column in profile.columns
        if column not in indices and not (profile.name == "legacy" and column == "frame")
    ]
    if missing:
        errors.append(CsvRowError(1, None, "missing required column(s): " + ", ".join(missing)))
    return indices, errors


def parse_legacy_csv_file(
    path: str | Path,
    schema: EventSchema,
    template_lookup: Callable[[str], EventTemplate | None],
    *,
    profile_name: str = "legacy",
) -> list[EventRecord]:
    csv_path = Path(path)
    profile = schema.profile(profile_name)
    column_fields = _profile_columns(schema, profile_name)
    try:
        handle = csv_path.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise CsvImportError([CsvRowError(1, None, f"cannot read file: {exc}")]) from exc
    with handle:
        reader = csv.reader(handle)
        try:
            fieldnames = next(reader)
        except StopIteration:
            raise CsvImportError([CsvRowError(1, None, "file is empty")]) from None
        except csv.Error as exc:
            raise CsvImportError([CsvRowError(1, None, f"malformed CSV: {exc}")]) from exc
        column_indices, header_errors = _map_headers(fieldnames, schema, profile)
        if header_errors:
            raise CsvImportError(header_errors)
        errors: list[CsvRowError] = []
        records: list[EventRecord] = []
        expected_columns = len(column_indices)
        try:
            for raw_row in reader:
                row_number = reader.line_num
                if not raw_row or all(cell.strip() == "" for cell in raw_row):
                    continue
                if len(raw_row) != expected_columns:
                    errors.append(
                        CsvRowError(
                            row_number,
                            None,
                            f"expected {expected_columns} columns, found {len(raw_row)}",
                        )
                    )
                    continue
                record_or_errors = _parse_csv_row(
                    raw_row,
                    row_number,
                    column_indices,
                    column_fields,
                    schema,
                    template_lookup,
                )
                if isinstance(record_or_errors, list):
                    errors.extend(record_or_errors)
                else:
                    records.append(record_or_errors)
        except csv.Error as exc:
            errors.append(CsvRowError(reader.line_num, None, f"malformed CSV: {exc}"))
        if errors:
            raise CsvImportError(errors)
        return records


def _parse_csv_row(
    raw_row: Sequence[str],
    row_number: int,
    column_indices: dict[str, int],
    column_fields: dict[str, SchemaField],
    schema: EventSchema,
    template_lookup: Callable[[str], EventTemplate | None],
) -> EventRecord | list[CsvRowError]:
    errors: list[CsvRowError] = []
    values: dict[str, Any] = {}
    event_type: str | None = None
    for column, schema_field in column_fields.items():
        index = column_indices.get(column)
        if index is None:
            continue
        cell = raw_row[index]
        if column == "event":
            if not cell.strip():
                errors.append(CsvRowError(row_number, "event", "is required"))
                continue
            try:
                event_type = schema.normalize_event_type(cell)
            except ValueError as exc:
                errors.append(CsvRowError(row_number, "event", str(exc)))
                continue
            values["event"] = event_type
        elif column == "time":
            if not cell.strip():
                errors.append(CsvRowError(row_number, "time", "is required"))
                continue
            try:
                values["time"] = parse_clock(cell.strip())
            except ValueError:
                errors.append(
                    CsvRowError(
                        row_number, "time", "must be a match time in MM:SS or legacy MM.SS format"
                    )
                )
        else:
            try:
                values[schema_field.name] = parse_field_text(schema_field, cell)
            except ValueError as exc:
                errors.append(CsvRowError(row_number, schema_field.name, str(exc)))
    if errors:
        return errors
    assert event_type is not None
    template = template_lookup(event_type)
    if template is None:
        return [CsvRowError(row_number, "event", f"no template defined for {event_type!r}")]
    draft = EventRecord(
        half=values.get("half"),
        match_time_ms=values.get("time"),
        event_type=event_type,
    ).set_values(values)
    issues = validate_event_record(draft, schema, template)
    if issues:
        return [CsvRowError(row_number, issue.field or None, issue.message) for issue in issues]
    return draft.with_metadata(
        template_version=template.version,
        template_snapshot=template.to_snapshot(schema),
    )


def _format_export_value(schema_field: SchemaField, value: Any, profile: CsvProfile) -> str:
    if value is None:
        return ""
    field_type = schema_field.field_type
    if field_type == "timestamp":
        if profile.time_format == "legacy_dot":
            return format_legacy_clock(value)
        return format_clock(value)
    if field_type == "float":
        return format_number(value)
    if field_type == "boolean":
        return "true" if value else "false"
    if field_type == "json":
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def export_legacy_csv(
    path: str | Path,
    events: Sequence[EventRecord],
    schema: EventSchema,
    *,
    profile_name: str = "legacy",
) -> int:
    profile = schema.profile(profile_name)
    column_fields = _profile_columns(schema, profile_name)
    errors: list[str] = []
    serialized_rows: list[list[str]] = []
    represented_fields = {field_def.name for field_def in column_fields.values()}
    schema_extension_fields = {
        name
        for name in schema.fields_by_name
        if name not in SCHEMA_FIELD_ATTRS
        and name != "event"
        and name not in COORDINATE_COMPONENT_ATTRS
    }
    for index, record in enumerate(events, start=1):
        label = f"event row {index}" + (f" (id={record.id})" if record.id is not None else "")
        leftover_extra = (
            {
                key
                for key in record.extra
                if key not in represented_fields and key not in schema_extension_fields
            }
            if record.extra
            else set()
        )
        if leftover_extra:
            errors.append(
                f"{label}: additional attribute(s) {', '.join(sorted(leftover_extra))} cannot "
                f"be represented in CSV profile {profile_name!r} "
                "(schema event fields stay in the project, JSON, and shot.json exports)"
            )
        issues = validate_event_record(record, schema)
        if issues:
            errors.append(f"{label}: " + "; ".join(str(issue) for issue in issues))
            continue
        serialized_rows.append(
            [
                _format_export_value(field_def, record.get_value(field_def.name), profile)
                for column, field_def in column_fields.items()
            ]
        )
    if errors:
        raise CsvExportError(errors)

    header = [profile.header_for(column) for column in profile.columns]
    csv_path = Path(path)
    temp_path = csv_path.with_name(csv_path.name + ".tmp")
    try:
        with temp_path.open("w", encoding=profile.encoding, newline="") as handle:
            writer = csv.writer(handle, lineterminator=profile.newline)
            writer.writerow(header)
            writer.writerows(serialized_rows)
        os.replace(temp_path, csv_path)
    except OSError as exc:
        raise CsvExportError([f"cannot write file: {exc}"]) from exc
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
    return len(serialized_rows)
