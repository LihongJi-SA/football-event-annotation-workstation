from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.annotation.schema import EventSchema, SchemaField
from app.core.paths import CONFIG_DIR

SUPPORTED_TEMPLATES_FORMAT_VERSION = 1
DEFAULT_TEMPLATES_PATH = CONFIG_DIR / "event_templates.json"
_ROOT_KEYS = frozenset({"event_type", "label", "version", "fields", "schema_version"})
_FIELD_KEYS = frozenset(
    {"name", "required", "visible", "order", "source", "default", "auto_fill_on_select"}
)
_EVENT_TYPE_FIELD_NAME = "event"


class TemplateValidationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class TemplateField:
    name: str
    required: bool
    visible: bool
    order: int
    source: str
    default: Any = None
    auto_fill_on_select: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "required": self.required,
            "visible": self.visible,
            "order": self.order,
            "source": self.source,
            "default": self.default,
            "auto_fill_on_select": self.auto_fill_on_select,
        }


@dataclass(frozen=True, slots=True)
class EventTemplate:
    event_type: str
    label: str
    version: int
    fields: tuple[TemplateField, ...]

    def field(self, name: str) -> TemplateField | None:
        for item in self.fields:
            if item.name == name:
                return item
        return None

    def visible_fields(self) -> tuple[TemplateField, ...]:
        return tuple(
            sorted((item for item in self.fields if item.visible), key=lambda item: item.order)
        )

    def all_fields(self) -> tuple[TemplateField, ...]:
        return tuple(sorted(self.fields, key=lambda item: item.order))

    def required_field_names(self, schema: EventSchema) -> tuple[str, ...]:
        names: list[str] = []
        for item in self.all_fields():
            schema_field = schema.fields_by_name.get(item.name)
            if item.required or (schema_field is not None and schema_field.required):
                names.append(item.name)
        return tuple(names)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "label": self.label,
            "version": self.version,
            "fields": [item.to_dict() for item in self.all_fields()],
        }

    def to_snapshot(self, schema: EventSchema) -> dict[str, Any]:
        snapshot = self.to_dict()
        snapshot["schema_version"] = schema.schema_version
        return snapshot

    @classmethod
    def from_dict(cls, raw: Any, schema: EventSchema) -> EventTemplate:
        return _parse_template(raw, schema)


@dataclass(frozen=True)
class TemplateSet:
    templates: dict[str, EventTemplate]

    def get(self, event_type: str) -> EventTemplate | None:
        return self.templates.get(event_type)

    def require(self, event_type: str) -> EventTemplate:
        try:
            return self.templates[event_type]
        except KeyError as exc:
            raise TemplateValidationError(
                f"No template defined for event type {event_type!r}"
            ) from exc

    def ordered(self, schema: EventSchema) -> list[EventTemplate]:
        order = {name: index for index, name in enumerate(schema.event_types)}
        return sorted(
            self.templates.values(),
            key=lambda item: (order.get(item.event_type, 9999), item.event_type),
        )

    def to_dict(self, schema: EventSchema) -> dict[str, Any]:
        return {
            "templates_format_version": SUPPORTED_TEMPLATES_FORMAT_VERSION,
            "templates": [item.to_dict() for item in self.ordered(schema)],
        }


def _require_bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise TemplateValidationError(f"{context} must be a boolean")
    return value


def _validate_default_value(schema_field: SchemaField, value: Any) -> None:
    context = f"Field {schema_field.name!r}: default"
    if not schema_field.nullable:
        raise TemplateValidationError(f"{context} is not allowed because the field is not nullable")
    field_type = schema_field.field_type
    if field_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise TemplateValidationError(f"{context} must be an integer")
        _validate_numeric_constraints(schema_field, value, context)
    elif field_type == "float":
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise TemplateValidationError(f"{context} must be a finite number")
        _validate_numeric_constraints(schema_field, value, context)
    elif field_type == "text":
        if not isinstance(value, str):
            raise TemplateValidationError(f"{context} must be a string")
    elif field_type == "boolean":
        if not isinstance(value, bool):
            raise TemplateValidationError(f"{context} must be a boolean")
    elif field_type == "enum":
        if not any(
            type(value) is type(choice) and value == choice for choice in schema_field.choices
        ):
            raise TemplateValidationError(f"{context} must be one of the enum choices")
        allowed_event_types = schema_field.constraints.get("allowed_event_types")
        if allowed_event_types:
            raise TemplateValidationError(
                f"{context} cannot be set because this field only applies to specific event types"
            )
    elif field_type == "timestamp":
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise TemplateValidationError(f"{context} must be non-negative integer milliseconds")
        _validate_numeric_constraints(schema_field, value, context)
    elif field_type in {"coordinate", "coordinate_list", "json"}:
        raise TemplateValidationError(f"{context} is not supported for {field_type} fields")


def _validate_numeric_constraints(schema_field: SchemaField, value: Any, context: str) -> None:
    constraints = schema_field.constraints
    minimum = constraints.get("min", constraints.get("min_ms"))
    maximum = constraints.get("max", constraints.get("max_ms"))
    if minimum is not None and value < minimum:
        raise TemplateValidationError(f"{context} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise TemplateValidationError(f"{context} must be <= {maximum}")


def _parse_template_field(raw: Any, schema: EventSchema, index: int) -> TemplateField:
    context = f"template field[{index}]"
    if not isinstance(raw, dict):
        raise TemplateValidationError(f"{context} must be an object")
    unknown = set(raw) - _FIELD_KEYS
    if unknown:
        raise TemplateValidationError(f"{context}: unknown key(s): {', '.join(sorted(unknown))}")
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise TemplateValidationError(f"{context}: name must be a non-empty string")
    context = f"Template field {name!r}"
    if name not in schema.fields_by_name:
        raise TemplateValidationError(f"{context}: not declared in the event schema")
    schema_field = schema.fields_by_name[name]
    config = schema_field.template_config

    required = _require_bool(raw.get("required"), f"{context}: required")
    if schema_field.required:
        if not required:
            raise TemplateValidationError(
                f"{context}: cannot weaken requiredness of a schema-required field"
            )
    elif required and not config.required:
        raise TemplateValidationError(
            f"{context}: the schema does not permit templates to require this field"
        )

    visible = _require_bool(raw.get("visible"), f"{context}: visible")
    if visible and not config.visible:
        raise TemplateValidationError(
            f"{context}: the schema does not permit templates to configure visibility here"
        )

    order = raw.get("order")
    if isinstance(order, bool) or not isinstance(order, int) or order < 0:
        raise TemplateValidationError(f"{context}: order must be a non-negative integer")
    if not config.order and order != 0:
        raise TemplateValidationError(
            f"{context}: the schema does not permit templates to configure field order"
        )

    source = raw.get("source")
    if source not in schema_field.allowed_sources:
        raise TemplateValidationError(
            f"{context}: source must be one of {', '.join(schema_field.allowed_sources)}"
        )
    if source != schema_field.source and not config.source:
        raise TemplateValidationError(
            f"{context}: the schema does not permit templates to override the source"
        )

    default = raw.get("default")
    if default is not None:
        if not config.default:
            raise TemplateValidationError(
                f"{context}: the schema does not permit a template default"
            )
        _validate_default_value(schema_field, default)

    auto_fill_on_select = _require_bool(
        raw.get("auto_fill_on_select", False), f"{context}: auto_fill_on_select"
    )
    if auto_fill_on_select and not config.auto_fill_on_select:
        raise TemplateValidationError(
            f"{context}: the schema does not permit auto_fill_on_select here"
        )

    return TemplateField(
        name=name,
        required=required,
        visible=visible,
        order=order,
        source=source,
        default=default,
        auto_fill_on_select=auto_fill_on_select,
    )


def _parse_template(
    raw: Any, schema: EventSchema, *, expected_event_type: str | None = None
) -> EventTemplate:
    if not isinstance(raw, dict):
        raise TemplateValidationError("Template definition must be an object")
    unknown = set(raw) - _ROOT_KEYS
    if unknown:
        raise TemplateValidationError(
            f"Template definition has unknown key(s): {', '.join(sorted(unknown))}"
        )
    event_type = raw.get("event_type")
    if not isinstance(event_type, str) or event_type not in schema.event_types:
        raise TemplateValidationError(
            f"Template event_type {event_type!r} is not one of the schema event types"
        )
    if expected_event_type is not None and event_type != expected_event_type:
        raise TemplateValidationError(
            f"Template event_type {event_type!r} does not match expected {expected_event_type!r}"
        )
    label = raw.get("label")
    if not isinstance(label, str) or not label.strip():
        raise TemplateValidationError(f"Template {event_type!r}: label must be a non-empty string")
    version = raw.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise TemplateValidationError(
            f"Template {event_type!r}: version must be a positive integer"
        )
    fields_raw = raw.get("fields")
    if not isinstance(fields_raw, list) or not fields_raw:
        raise TemplateValidationError(f"Template {event_type!r}: fields must be a non-empty list")
    parsed_fields = [
        _parse_template_field(item, schema, index) for index, item in enumerate(fields_raw)
    ]
    names = [item.name for item in parsed_fields]
    if len(names) != len(set(names)):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise TemplateValidationError(
            f"Template {event_type!r}: duplicate field(s): {', '.join(duplicates)}"
        )
    orders = [item.order for item in parsed_fields]
    if len(orders) != len(set(orders)):
        raise TemplateValidationError(f"Template {event_type!r}: field orders must be unique")
    present = set(names)
    for schema_field in schema.fields:
        if (
            schema_field.required
            and schema_field.name != _EVENT_TYPE_FIELD_NAME
            and schema_field.name not in present
        ):
            raise TemplateValidationError(
                f"Template {event_type!r}: missing schema-required field {schema_field.name!r}"
            )
    return EventTemplate(
        event_type=event_type,
        label=label,
        version=version,
        fields=tuple(sorted(parsed_fields, key=lambda item: item.order)),
    )


def parse_templates(raw: Any, schema: EventSchema) -> TemplateSet:
    if not isinstance(raw, dict):
        raise TemplateValidationError("Event templates file must contain a JSON object")
    version = raw.get("templates_format_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise TemplateValidationError("Event templates require an integer templates_format_version")
    if version != SUPPORTED_TEMPLATES_FORMAT_VERSION:
        raise TemplateValidationError(
            f"Unsupported templates format version {version}; this application supports version "
            f"{SUPPORTED_TEMPLATES_FORMAT_VERSION}"
        )
    unknown_root = set(raw) - {"templates_format_version", "templates"}
    if unknown_root:
        raise TemplateValidationError(
            f"Event templates file has unknown key(s): {', '.join(sorted(unknown_root))}"
        )
    templates_raw = raw.get("templates")
    if not isinstance(templates_raw, list) or not templates_raw:
        raise TemplateValidationError("Event templates requires a non-empty templates list")
    templates: dict[str, EventTemplate] = {}
    for item in templates_raw:
        template = _parse_template(item, schema)
        if template.event_type in templates:
            raise TemplateValidationError(
                f"Duplicate template for event type {template.event_type!r}"
            )
        templates[template.event_type] = template
    return TemplateSet(templates=templates)


def load_templates_file(path: str | Path, schema: EventSchema) -> TemplateSet:
    templates_path = Path(path)
    try:
        with templates_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError as exc:
        raise TemplateValidationError(f"Event templates file not found: {templates_path}") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TemplateValidationError(
            f"Cannot read event templates file {templates_path}: {exc}"
        ) from exc
    return parse_templates(raw, schema)


def write_templates_file(path: str | Path, template_set: TemplateSet, schema: EventSchema) -> None:
    templates_path = Path(path)
    templates_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(template_set.to_dict(schema), indent=2, ensure_ascii=False) + "\n"
    temp_path = templates_path.with_name(templates_path.name + ".tmp")
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
        os.replace(temp_path, templates_path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


class TemplateManager:
    def __init__(self, schema: EventSchema, path: str | Path | None = None) -> None:
        self._schema = schema
        self._path = Path(path) if path is not None else DEFAULT_TEMPLATES_PATH
        self._template_set = TemplateSet(templates={})
        self.reload()

    @property
    def schema(self) -> EventSchema:
        return self._schema

    @property
    def path(self) -> Path:
        return self._path

    @property
    def template_set(self) -> TemplateSet:
        return self._template_set

    def reload(self) -> TemplateSet:
        loaded = load_templates_file(self._path, self._schema)
        self._template_set = loaded
        return loaded

    def get(self, event_type: str) -> EventTemplate:
        return self._template_set.require(event_type)

    def maybe_get(self, event_type: str) -> EventTemplate | None:
        return self._template_set.get(event_type)

    def all_templates(self) -> list[EventTemplate]:
        return self._template_set.ordered(self._schema)

    def snapshot_for(self, event_type: str) -> dict[str, Any]:
        return self.get(event_type).to_snapshot(self._schema)

    def template_from_snapshot(self, snapshot: dict[str, Any]) -> EventTemplate:
        try:
            return _parse_template(snapshot, self._schema)
        except TemplateValidationError as exc:
            raise TemplateValidationError(
                f"Stored template snapshot is not valid for the current schema: {exc}"
            ) from exc

    def template_for_event(
        self, event_type: str, template_snapshot: dict[str, Any] | None
    ) -> EventTemplate:
        if template_snapshot is not None:
            return self.template_from_snapshot(template_snapshot)
        active = self.maybe_get(event_type)
        if active is not None:
            return active
        raise TemplateValidationError(f"No template defined for event type {event_type!r}")

    def save_template(
        self, event_type: str, label: str, fields: list[TemplateField] | tuple[TemplateField, ...]
    ) -> EventTemplate:
        existing = self._template_set.get(event_type)
        candidate_fields = tuple(sorted(fields, key=lambda item: item.order))
        if existing is not None:
            unchanged = existing.label == label and existing.fields == candidate_fields
            if unchanged:
                return existing
            version = existing.version + 1
        else:
            if event_type not in self._schema.event_types:
                raise TemplateValidationError(
                    f"Unknown event type {event_type!r}; expected one of: "
                    + ", ".join(self._schema.event_types)
                )
            version = 1
        candidate_raw = {
            "event_type": event_type,
            "label": label,
            "version": version,
            "fields": [item.to_dict() for item in candidate_fields],
        }
        validated = _parse_template(candidate_raw, self._schema, expected_event_type=event_type)
        new_templates = dict(self._template_set.templates)
        new_templates[event_type] = validated
        new_set = TemplateSet(templates=new_templates)
        write_templates_file(self._path, new_set, self._schema)
        self._template_set = new_set
        return validated
