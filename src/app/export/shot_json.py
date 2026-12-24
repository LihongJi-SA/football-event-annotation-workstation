from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.annotation.event_model import (
    COORDINATE_COMPONENT_ATTRS,
    SCHEMA_FIELD_ATTRS,
    EventRecord,
)
from app.annotation.schema import EventSchema
from app.annotation.validation import validate_event_record
from app.video.time_mapping import format_clock, parse_clock

_KNOWN_KEYS = frozenset(
    {
        "time",
        "team",
        "score",
        "shot",
        "goalkeeper",
        "defenders",
        "teammates",
        "shot_body_part",
        "play_pattern",
        "shot_technique",
        "shot_first_time",
        "under_pressure",
    }
)
_TEAM_NAMES = {"team1": 1, "team2": 2}
_CATEGORICAL_FIELDS = ("shot_body_part", "play_pattern", "shot_technique")
_BOOLEAN_FIELDS = ("shot_first_time", "under_pressure")


class ShotJsonError(ValueError):
    def __init__(self, errors: Sequence[str], *, context: str = "shot.json") -> None:
        self.errors = tuple(errors)
        preview = "; ".join(self.errors[:8])
        if len(self.errors) > 8:
            preview += f"; ... and {len(self.errors) - 8} more"
        super().__init__(f"{context} failed ({len(self.errors)} error(s)): {preview}")


@dataclass(frozen=True, slots=True)
class ShotImportEntry:
    index: int
    time_ms: int
    time: str
    team: int
    shot_coordinates: tuple[float, float] | None = None
    goalkeeper_coordinates: tuple[float, float] | None = None
    defenders: tuple[tuple[float, float], ...] | None = None
    teammates: tuple[tuple[float, float], ...] | None = None
    shot_body_part: str | None = None
    play_pattern: str | None = None
    shot_technique: str | None = None
    shot_first_time: bool | None = None
    under_pressure: bool | None = None

    @property
    def match_key(self) -> tuple[str, int]:
        return self.time, self.team

    @property
    def label(self) -> str:
        return f"entry {self.index} ({self.time} team{self.team})"

    def event_values(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        if self.shot_coordinates is not None:
            values["from_coordinates"] = self.shot_coordinates
        if self.goalkeeper_coordinates is not None:
            values["goalkeeper_coordinates"] = self.goalkeeper_coordinates
        if self.defenders is not None:
            values["defenders"] = [list(pair) for pair in self.defenders]
        if self.teammates is not None:
            values["teammates"] = [list(pair) for pair in self.teammates]
        for name in _CATEGORICAL_FIELDS + _BOOLEAN_FIELDS:
            value = getattr(self, name)
            if value is not None:
                values[name] = value
        return values


@dataclass(frozen=True, slots=True)
class ParsedShotFile:
    entries: tuple[ShotImportEntry, ...]


def shot_event_key(record: EventRecord) -> tuple[str, int] | None:
    if record.event_type is None or str(record.event_type).strip().lower() != "shot":
        return None
    if record.match_time_ms is None or record.match_time_ms < 0:
        return None
    if record.team not in (1, 2):
        return None
    return format_clock(record.match_time_ms), record.team


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _json_number(value: float) -> int | float:
    number = float(value)
    if math.isfinite(number) and number.is_integer():
        return int(number)
    return number


def _pair_to_json(x_value: Any, y_value: Any) -> list[int | float]:
    if x_value is None or y_value is None:
        return []
    return [_json_number(x_value), _json_number(y_value)]


def _pairs_to_json(value: Any) -> list[list[int | float]]:
    if not isinstance(value, (list, tuple)):
        return []
    result: list[list[int | float]] = []
    for pair in value:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            x_value, y_value = pair
            if x_value is not None and y_value is not None:
                result.append([_json_number(x_value), _json_number(y_value)])
    return result


def _schema_extension_field_names(schema: EventSchema) -> set[str]:
    return {
        name
        for name in schema.fields_by_name
        if name not in SCHEMA_FIELD_ATTRS
        and name != "event"
        and name not in COORDINATE_COMPONENT_ATTRS
    }


def shot_entry_from_record(record: EventRecord, schema: EventSchema) -> dict[str, Any]:
    goalkeeper = record.get_value("goalkeeper_coordinates")
    goalkeeper_pair = (
        _pair_to_json(goalkeeper[0], goalkeeper[1])
        if isinstance(goalkeeper, (list, tuple)) and len(goalkeeper) == 2
        else []
    )
    defenders = _pairs_to_json(record.get_value("defenders"))
    teammates = _pairs_to_json(record.get_value("teammates"))
    time_text = format_clock(record.match_time_ms) if record.match_time_ms is not None else ""
    team_text = f"team{record.team}" if record.team in (1, 2) else ""
    entry: dict[str, Any] = {
        "time": time_text,
        "team": team_text,
        "score": record.score,
        "shot": _pair_to_json(record.from_x, record.from_y),
        "goalkeeper": goalkeeper_pair,
        "defenders": defenders,
    }
    if teammates:
        entry["teammates"] = teammates
    for name in _CATEGORICAL_FIELDS:
        value = record.get_value(name)
        if value is None:
            schema_field = schema.fields_by_name.get(name)
            value = schema_field.default if schema_field is not None else None
        entry[name] = "" if value is None else str(value)
    for name in _BOOLEAN_FIELDS:
        entry[name] = record.get_value(name)
    return entry


def _shot_sort_key(record: EventRecord) -> tuple[int, int, int]:
    return (
        record.match_time_ms if record.match_time_ms is not None else 0,
        record.team if record.team is not None else 0,
        record.id if record.id is not None else 0,
    )


def build_shot_json_document(events: Sequence[EventRecord], schema: EventSchema) -> dict[str, Any]:
    errors: list[str] = []
    allowed_extra = _schema_extension_field_names(schema)
    shot_records = [
        record
        for record in events
        if record.event_type is not None and str(record.event_type).strip().lower() == "shot"
    ]
    ordered_records = sorted(shot_records, key=_shot_sort_key)
    entries: list[dict[str, Any]] = []
    for index, record in enumerate(ordered_records, start=1):
        label = f"shot event {index}" + (f" (id={record.id})" if record.id is not None else "")
        if isinstance(record.extra, Mapping):
            unknown = sorted(set(record.extra) - allowed_extra)
            if unknown:
                errors.append(
                    f"{label}: additional attribute(s) {', '.join(unknown)} cannot be "
                    "represented in shot.json"
                )
        issues = validate_event_record(record, schema)
        if issues:
            errors.extend(f"{label}: {issue}" for issue in issues)
            continue
        entry = shot_entry_from_record(record, schema)
        try:
            json.dumps(entry, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            errors.append(f"{label}: cannot serialize shot.json entry: {exc}")
            continue
        entries.append(entry)
    if errors:
        raise ShotJsonError(errors, context="shot.json export")
    return {"shots": entries}


def export_shot_json(
    path: str | Path,
    events: Sequence[EventRecord],
    schema: EventSchema,
) -> int:
    document = build_shot_json_document(events, schema)
    try:
        text = json.dumps(
            document,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ShotJsonError(
            [f"cannot serialize document: {exc}"], context="shot.json export"
        ) from exc
    payload = (text + "\n").replace("\n", "\r\n").encode("utf-8")
    json_path = Path(path)
    temp_path = json_path.with_name(json_path.name + ".tmp")
    try:
        with temp_path.open("wb") as handle:
            handle.write(payload)
        os.replace(temp_path, json_path)
    except OSError as exc:
        raise ShotJsonError([f"cannot write file: {exc}"], context="shot.json export") from exc
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
    return len(document["shots"])


def _validate_pair(
    value: Any,
    *,
    field_label: str,
    bounds: tuple[float, float],
    errors: list[str],
    allow_blank: bool,
) -> tuple[float, float] | None:
    if value is None:
        if allow_blank:
            return None
        errors.append(f"{field_label} must be a [x, y] coordinate pair")
        return None
    if not isinstance(value, list):
        errors.append(f"{field_label} must be a list, got {value!r}")
        return None
    if len(value) == 0:
        if allow_blank:
            return None
        errors.append(f"{field_label} must be a [x, y] coordinate pair")
        return None
    if len(value) != 2:
        errors.append(f"{field_label} must be a pair [x, y], got {value!r}")
        return None
    bound_x, bound_y = bounds
    parsed: list[float] = []
    for axis, item, bound in (("x", value[0], bound_x), ("y", value[1], bound_y)):
        if not _is_number(item):
            errors.append(f"{field_label} {axis} must be a number, got {item!r}")
            return None
        number = float(item)
        if not math.isfinite(number):
            errors.append(f"{field_label} {axis} must be finite, got {item!r}")
            return None
        if number < 0 or number > bound:
            errors.append(f"{field_label} {axis} must be between 0 and {bound:g} m")
            return None
        parsed.append(number)
    return parsed[0], parsed[1]


def _validate_pair_list(
    value: Any,
    *,
    field_label: str,
    bounds: tuple[float, float],
    errors: list[str],
) -> tuple[tuple[float, float], ...] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        errors.append(f"{field_label} must be a list of [x, y] pairs, got {value!r}")
        return None
    if len(value) == 0:
        return None
    if len(value) == 2 and all(_is_number(item) for item in value):
        pair = _validate_pair(
            value, field_label=field_label, bounds=bounds, errors=errors, allow_blank=False
        )
        return None if pair is None else (pair,)
    pairs: list[tuple[float, float]] = []
    for index, item in enumerate(value, start=1):
        pair = _validate_pair(
            item,
            field_label=f"{field_label}[{index}]",
            bounds=bounds,
            errors=errors,
            allow_blank=False,
        )
        if pair is not None:
            pairs.append(pair)
    if errors:
        return None
    return tuple(pairs)


def _validate_choice(
    value: Any,
    *,
    field_label: str,
    choices: tuple[Any, ...],
    errors: list[str],
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        errors.append(f"{field_label} must be text, got {value!r}")
        return None
    stripped = value.strip()
    if stripped == "":
        return None
    if stripped not in choices:
        allowed = ", ".join(repr(choice) for choice in choices)
        errors.append(f"{field_label} must be one of {allowed}, got {value!r}")
        return None
    return stripped


def _validate_boolean(value: Any, *, field_label: str, errors: list[str]) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        errors.append(f"{field_label} must be true, false, or null, got {value!r}")
        return None
    return value


def _field_choices(schema: EventSchema, name: str) -> tuple[Any, ...]:
    return tuple(schema.fields_by_name[name].choices)


def _field_bounds(schema: EventSchema, name: str) -> tuple[float, float]:
    field = schema.fields_by_name.get(name)
    if field is not None and field.bounds is not None:
        return field.bounds
    return 105.0, 68.0


def parse_shot_json_text(text: str, schema: EventSchema) -> ParsedShotFile:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ShotJsonError(
            [f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"],
            context="shot.json import",
        ) from exc
    if not isinstance(data, dict):
        raise ShotJsonError(
            ["top level must be a JSON object with a 'shots' array"],
            context="shot.json import",
        )
    top_errors: list[str] = []
    if "shots" not in data:
        top_errors.append("missing required 'shots' array")
    unknown_top = sorted(set(data) - {"shots"})
    if unknown_top:
        top_errors.append(f"unknown top-level key(s): {', '.join(unknown_top)}")
    if top_errors:
        raise ShotJsonError(top_errors, context="shot.json import")
    shots = data["shots"]
    if not isinstance(shots, list):
        raise ShotJsonError(
            ["'shots' must be an array of shot objects"], context="shot.json import"
        )

    shot_bounds = _field_bounds(schema, "shot")
    goalkeeper_bounds = _field_bounds(schema, "goalkeeper_coordinates")
    list_bounds = _field_bounds(schema, "defenders")
    choices = {
        name: _field_choices(schema, name)
        for name in _CATEGORICAL_FIELDS
        if name in schema.fields_by_name
    }

    entries: list[ShotImportEntry] = []
    errors: list[str] = []
    seen: dict[tuple[str, int], int] = {}
    for index, raw_entry in enumerate(shots, start=1):
        entry_errors: list[str] = []
        if not isinstance(raw_entry, dict):
            errors.append(f"entry {index}: must be a JSON object")
            continue
        unknown = sorted(set(raw_entry) - _KNOWN_KEYS)
        if unknown:
            entry_errors.append(f"unknown field(s): {', '.join(unknown)}")

        time_text: str | None = None
        time_ms: int | None = None
        raw_time = raw_entry.get("time")
        if "time" not in raw_entry:
            entry_errors.append("time is required")
        elif not isinstance(raw_time, str) or not raw_time.strip():
            entry_errors.append(f"time must be a non-empty MM:SS string, got {raw_time!r}")
        else:
            try:
                parsed_ms = parse_clock(raw_time)
            except ValueError as exc:
                entry_errors.append(f"time: {exc}")
            else:
                if parsed_ms < 0:
                    entry_errors.append("time must not be negative")
                else:
                    time_ms = parsed_ms
                    time_text = format_clock(parsed_ms)

        team: int | None = None
        raw_team = raw_entry.get("team")
        if "team" not in raw_entry:
            entry_errors.append("team is required")
        elif not isinstance(raw_team, str):
            entry_errors.append(f"team must be 'team1' or 'team2', got {raw_team!r}")
        else:
            normalized_team = raw_team.strip().lower()
            if normalized_team not in _TEAM_NAMES:
                entry_errors.append(f"team must be 'team1' or 'team2', got {raw_team!r}")
            else:
                team = _TEAM_NAMES[normalized_team]

        if "score" in raw_entry:
            raw_score = raw_entry["score"]
            if raw_score is not None and (
                isinstance(raw_score, bool)
                or not isinstance(raw_score, (int, float))
                or raw_score not in (0, 1)
            ):
                entry_errors.append(f"score must be 0, 1, or null, got {raw_score!r}")

        shot_coordinates = None
        if "shot" in raw_entry:
            shot_coordinates = _validate_pair(
                raw_entry["shot"],
                field_label="shot",
                bounds=shot_bounds,
                errors=entry_errors,
                allow_blank=True,
            )
        goalkeeper_coordinates = None
        if "goalkeeper" in raw_entry:
            goalkeeper_coordinates = _validate_pair(
                raw_entry["goalkeeper"],
                field_label="goalkeeper",
                bounds=goalkeeper_bounds,
                errors=entry_errors,
                allow_blank=True,
            )
        defenders = None
        if "defenders" in raw_entry:
            defenders = _validate_pair_list(
                raw_entry["defenders"],
                field_label="defenders",
                bounds=list_bounds,
                errors=entry_errors,
            )
        teammates = None
        if "teammates" in raw_entry:
            teammates = _validate_pair_list(
                raw_entry["teammates"],
                field_label="teammates",
                bounds=list_bounds,
                errors=entry_errors,
            )

        categorical_values: dict[str, str | None] = {}
        for name in _CATEGORICAL_FIELDS:
            if name in raw_entry:
                categorical_values[name] = _validate_choice(
                    raw_entry[name],
                    field_label=name,
                    choices=choices.get(name, ()),
                    errors=entry_errors,
                )
            else:
                categorical_values[name] = None
        boolean_values: dict[str, bool | None] = {}
        for name in _BOOLEAN_FIELDS:
            if name in raw_entry:
                boolean_values[name] = _validate_boolean(
                    raw_entry[name], field_label=name, errors=entry_errors
                )
            else:
                boolean_values[name] = None

        if time_text is not None and team is not None:
            key = (time_text, team)
            if key in seen:
                entry_errors.append(
                    f"duplicate entry for {time_text} team{team} (first at entry {seen[key]})"
                )
            else:
                seen[key] = index

        if entry_errors:
            errors.extend(f"entry {index}: {message}" for message in entry_errors)
            continue
        assert time_ms is not None and time_text is not None and team is not None
        entries.append(
            ShotImportEntry(
                index=index,
                time_ms=time_ms,
                time=time_text,
                team=team,
                shot_coordinates=shot_coordinates,
                goalkeeper_coordinates=goalkeeper_coordinates,
                defenders=defenders,
                teammates=teammates,
                shot_body_part=categorical_values.get("shot_body_part"),
                play_pattern=categorical_values.get("play_pattern"),
                shot_technique=categorical_values.get("shot_technique"),
                shot_first_time=boolean_values.get("shot_first_time"),
                under_pressure=boolean_values.get("under_pressure"),
            )
        )
    if errors:
        raise ShotJsonError(errors, context="shot.json import")
    return ParsedShotFile(entries=tuple(entries))


def parse_shot_json_file(path: str | Path, schema: EventSchema) -> ParsedShotFile:
    json_path = Path(path)
    try:
        raw = json_path.read_bytes()
    except OSError as exc:
        raise ShotJsonError([f"cannot read file: {exc}"], context="shot.json import") from exc
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ShotJsonError(
            [f"file is not valid UTF-8: {exc}"], context="shot.json import"
        ) from exc
    return parse_shot_json_text(text, schema)
