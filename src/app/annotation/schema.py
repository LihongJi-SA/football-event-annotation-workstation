from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.paths import CONFIG_DIR

SUPPORTED_SCHEMA_VERSION = 1
SUPPORTED_FIELD_TYPES = frozenset(
    {
        "integer",
        "float",
        "text",
        "boolean",
        "enum",
        "timestamp",
        "coordinate",
        "coordinate_list",
        "json",
    }
)
VALID_SOURCES = frozenset({"manual", "video", "detection", "derived"})
_TEMPLATE_CONFIG_KEYS = frozenset(
    {"required", "visible", "order", "default", "source", "auto_fill_on_select"}
)
DEFAULT_SCHEMA_PATH = CONFIG_DIR / "event_schema.json"


class SchemaValidationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class TemplateConfig:
    required: bool = False
    visible: bool = False
    order: bool = False
    default: bool = False
    source: bool = False
    auto_fill_on_select: bool = False


@dataclass(frozen=True, slots=True)
class CsvFieldMapping:
    profile: str
    columns: tuple[str, ...]
    header: str | None = None


@dataclass(frozen=True, slots=True)
class SchemaField:
    name: str
    label: str
    field_type: str
    required: bool
    nullable: bool
    source: str
    allowed_sources: tuple[str, ...]
    choices: tuple[Any, ...]
    constraints: dict[str, Any]
    default: Any
    components: tuple[str, ...]
    bounds: tuple[float, float] | None
    unit: str | None
    component_of: str | None
    csv_mappings: dict[str, CsvFieldMapping]
    table_visible: bool
    table_order: int | None
    table_format: str | None
    serialization: dict[str, Any]
    template_config: TemplateConfig

    @property
    def is_coordinate_pair(self) -> bool:
        return self.field_type == "coordinate"

    @property
    def is_coordinate_list(self) -> bool:
        return self.field_type == "coordinate_list"

    def csv_columns(self, profile: str) -> tuple[str, ...]:
        mapping = self.csv_mappings.get(profile)
        return mapping.columns if mapping is not None else ()

    def csv_header(self, profile: str) -> str | None:
        mapping = self.csv_mappings.get(profile)
        if mapping is None:
            return None
        return mapping.header if mapping.header is not None else mapping.columns[0]


@dataclass(frozen=True, slots=True)
class CsvProfile:
    name: str
    label: str
    status: str
    encoding: str
    newline: str
    time_format: str
    columns: tuple[str, ...]
    headers: dict[str, str]

    def header_for(self, field_name: str) -> str:
        return self.headers.get(field_name, field_name)


@dataclass(frozen=True)
class EventSchema:
    schema_version: int
    fields: tuple[SchemaField, ...]
    fields_by_name: dict[str, SchemaField] = field(repr=False)
    event_types: tuple[str, ...]
    event_aliases: dict[str, str] = field(repr=False)
    csv_profiles: dict[str, CsvProfile] = field(repr=False)
    normalization: str = "strip_lowercase"

    def field(self, name: str) -> SchemaField:
        try:
            return self.fields_by_name[name]
        except KeyError as exc:
            raise SchemaValidationError(f"Unknown schema field: {name!r}") from exc

    def table_fields(self) -> tuple[SchemaField, ...]:
        visible = [item for item in self.fields if item.table_visible]
        return tuple(sorted(visible, key=lambda item: item.table_order or 0))

    def coordinate_fields(self) -> tuple[SchemaField, ...]:
        return tuple(item for item in self.fields if item.is_coordinate_pair)

    def profile(self, name: str = "legacy") -> CsvProfile:
        try:
            return self.csv_profiles[name]
        except KeyError as exc:
            raise SchemaValidationError(f"Unknown CSV profile: {name!r}") from exc

    def normalize_event_type(self, value: str) -> str:
        normalized = (
            value.strip().lower() if self.normalization == "strip_lowercase" else value.strip()
        )
        mapped = self.event_aliases.get(normalized, normalized)
        if mapped not in self.event_types:
            known = ", ".join(self.event_types)
            raise ValueError(f"Unknown event type {value!r}; expected one of: {known}")
        return mapped


def _require_bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise SchemaValidationError(f"{context} must be a boolean")
    return value


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _parse_template_config(raw: Any, field_name: str) -> TemplateConfig:
    if raw is None:
        return TemplateConfig()
    if not isinstance(raw, dict):
        raise SchemaValidationError(f"Field {field_name!r}: template_config must be an object")
    unknown = set(raw) - _TEMPLATE_CONFIG_KEYS
    if unknown:
        raise SchemaValidationError(
            f"Field {field_name!r}: unknown template_config key(s): {', '.join(sorted(unknown))}"
        )
    values = {
        key: _require_bool(raw.get(key, False), f"Field {field_name!r}: template_config.{key}")
        for key in _TEMPLATE_CONFIG_KEYS
    }
    return TemplateConfig(**values)


def _parse_csv_mappings(raw: Any, field_name: str) -> dict[str, CsvFieldMapping]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SchemaValidationError(f"Field {field_name!r}: csv must be an object")
    mappings: dict[str, CsvFieldMapping] = {}
    for profile_name, mapping in raw.items():
        if mapping is None:
            continue
        if not isinstance(profile_name, str) or not profile_name:
            raise SchemaValidationError(f"Field {field_name!r}: CSV profile name must be a string")
        if not isinstance(mapping, dict):
            raise SchemaValidationError(
                f"Field {field_name!r}: csv.{profile_name} must be an object or null"
            )
        columns = mapping.get("columns")
        if (
            not isinstance(columns, list)
            or not columns
            or not all(isinstance(item, str) and item for item in columns)
        ):
            raise SchemaValidationError(
                f"Field {field_name!r}: csv.{profile_name}.columns must be a non-empty "
                "list of strings"
            )
        header = mapping.get("header")
        if header is not None and not isinstance(header, str):
            raise SchemaValidationError(
                f"Field {field_name!r}: csv.{profile_name}.header must be a string"
            )
        mappings[profile_name] = CsvFieldMapping(
            profile=profile_name, columns=tuple(columns), header=header
        )
    return mappings


def _parse_field(raw: Any, index: int) -> SchemaField:
    context = f"fields[{index}]"
    if not isinstance(raw, dict):
        raise SchemaValidationError(f"{context} must be an object")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise SchemaValidationError(f"{context}.name must be a non-empty trimmed string")
    context = f"Field {name!r}"
    label = raw.get("label")
    if not isinstance(label, str) or not label.strip():
        raise SchemaValidationError(f"{context}: label must be a non-empty string")
    field_type = raw.get("type")
    if field_type not in SUPPORTED_FIELD_TYPES:
        raise SchemaValidationError(
            f"{context}: unsupported field type {field_type!r}; supported types: "
            + ", ".join(sorted(SUPPORTED_FIELD_TYPES))
        )
    required = _require_bool(raw.get("required"), f"{context}: required")
    nullable = _require_bool(raw.get("nullable"), f"{context}: nullable")
    if required and nullable:
        raise SchemaValidationError(f"{context}: required fields cannot be nullable")
    source = raw.get("source")
    if source not in VALID_SOURCES:
        raise SchemaValidationError(
            f"{context}: source must be one of {', '.join(sorted(VALID_SOURCES))}"
        )
    allowed_raw = raw.get("allowed_sources")
    if allowed_raw is None:
        allowed_sources = (source,)
    else:
        if not isinstance(allowed_raw, list) or not allowed_raw:
            raise SchemaValidationError(f"{context}: allowed_sources must be a non-empty list")
        if any(item not in VALID_SOURCES for item in allowed_raw):
            raise SchemaValidationError(f"{context}: allowed_sources contains an invalid source")
        allowed_sources = tuple(dict.fromkeys(allowed_raw))
        if source not in allowed_sources:
            raise SchemaValidationError(
                f"{context}: allowed_sources must include the default source"
            )
    choices = raw.get("choices")
    if choices is None:
        choices_tuple: tuple[Any, ...] = ()
    else:
        if field_type != "enum":
            raise SchemaValidationError(f"{context}: choices are only valid for enum fields")
        if not isinstance(choices, list) or not choices:
            raise SchemaValidationError(f"{context}: enum choices must be a non-empty list")
        if any(not _is_scalar(item) for item in choices) or any(item is None for item in choices):
            raise SchemaValidationError(f"{context}: enum choices must be scalar non-null values")
        if len(set(choices)) != len(choices):
            raise SchemaValidationError(f"{context}: enum choices must be unique")
        choices_tuple = tuple(choices)
    if field_type == "enum" and not choices_tuple:
        raise SchemaValidationError(f"{context}: enum fields require choices")
    constraints = raw.get("constraints", {})
    if not isinstance(constraints, dict):
        raise SchemaValidationError(f"{context}: constraints must be an object")
    for bound_name in ("min", "max", "min_ms", "max_ms"):
        if bound_name in constraints and not _is_number(constraints[bound_name]):
            raise SchemaValidationError(f"{context}: constraints.{bound_name} must be a number")
    if "min" in constraints and "max" in constraints and constraints["min"] > constraints["max"]:
        raise SchemaValidationError(f"{context}: constraints.min cannot exceed constraints.max")
    if (
        "min_ms" in constraints
        and "max_ms" in constraints
        and constraints["min_ms"] > constraints["max_ms"]
    ):
        raise SchemaValidationError(
            f"{context}: constraints.min_ms cannot exceed constraints.max_ms"
        )
    for type_list_key in (
        "allowed_event_types",
        "required_event_types",
        "disallowed_event_types",
    ):
        type_list = constraints.get(type_list_key)
        if type_list is not None and (
            not isinstance(type_list, list)
            or not type_list
            or any(not isinstance(item, str) for item in type_list)
        ):
            raise SchemaValidationError(
                f"{context}: constraints.{type_list_key} must be a non-empty list of strings"
            )
    required_when = constraints.get("required_when")
    if required_when is not None:
        if not isinstance(required_when, dict) or set(required_when) != {
            "field",
            "equals",
            "event_types",
        }:
            raise SchemaValidationError(
                f"{context}: constraints.required_when must contain field, equals, and event_types"
            )
        condition_field = required_when["field"]
        condition_equals = required_when["equals"]
        condition_types = required_when["event_types"]
        if not isinstance(condition_field, str) or not condition_field:
            raise SchemaValidationError(
                f"{context}: constraints.required_when.field must be a non-empty string"
            )
        if condition_equals is None or not _is_scalar(condition_equals):
            raise SchemaValidationError(
                f"{context}: constraints.required_when.equals must be a non-null scalar value"
            )
        if (
            not isinstance(condition_types, list)
            or not condition_types
            or any(not isinstance(item, str) for item in condition_types)
        ):
            raise SchemaValidationError(
                f"{context}: constraints.required_when.event_types must be a non-empty "
                "list of strings"
            )

    default = raw.get("default")
    if default is not None and not nullable:
        raise SchemaValidationError(f"{context}: non-nullable fields cannot define a default value")

    components_raw = raw.get("components")
    if field_type == "coordinate":
        if (
            not isinstance(components_raw, list)
            or len(components_raw) != 2
            or not all(isinstance(item, str) and item for item in components_raw)
        ):
            raise SchemaValidationError(
                f"{context}: coordinate fields require components [x_field, y_field]"
            )
        components = tuple(components_raw)
    else:
        if components_raw is not None:
            raise SchemaValidationError(
                f"{context}: components are only valid for coordinate fields"
            )
        components = ()

    bounds_raw = raw.get("bounds")
    if field_type in {"coordinate", "coordinate_list"}:
        if (
            not isinstance(bounds_raw, list)
            or len(bounds_raw) != 2
            or any(not _is_number(item) or item <= 0 for item in bounds_raw)
        ):
            raise SchemaValidationError(
                f"{context}: {field_type} fields require bounds [x_max, y_max]"
            )
        bounds: tuple[float, float] | None = (float(bounds_raw[0]), float(bounds_raw[1]))
    else:
        if bounds_raw is not None:
            raise SchemaValidationError(
                f"{context}: bounds are only valid for coordinate/coordinate_list fields"
            )
        bounds = None

    component_of = raw.get("component_of")
    if component_of is not None and (not isinstance(component_of, str) or not component_of):
        raise SchemaValidationError(f"{context}: component_of must be a non-empty string")

    unit = raw.get("unit")
    if unit is not None and not isinstance(unit, str):
        raise SchemaValidationError(f"{context}: unit must be a string")

    csv_mappings = _parse_csv_mappings(raw.get("csv"), name)

    table_raw = raw.get("table", {})
    if not isinstance(table_raw, dict):
        raise SchemaValidationError(f"{context}: table must be an object")
    table_visible = _require_bool(table_raw.get("visible", False), f"{context}: table.visible")
    table_order_raw = table_raw.get("order")
    if table_visible:
        if isinstance(table_order_raw, bool) or not isinstance(table_order_raw, int):
            raise SchemaValidationError(f"{context}: visible table fields require an integer order")
        table_order: int | None = table_order_raw
    else:
        table_order = None
    table_format = table_raw.get("format")
    if table_format is not None and not isinstance(table_format, str):
        raise SchemaValidationError(f"{context}: table.format must be a string")

    serialization = raw.get("serialization", {})
    if not isinstance(serialization, dict):
        raise SchemaValidationError(f"{context}: serialization must be an object")

    template_config = _parse_template_config(raw.get("template_config"), name)
    if required and template_config.required:
        raise SchemaValidationError(
            f"{context}: schema-required fields cannot expose configurable requiredness"
        )
    if not nullable and template_config.default:
        raise SchemaValidationError(
            f"{context}: non-nullable fields cannot expose configurable defaults"
        )
    if len(allowed_sources) < 2 and template_config.source:
        raise SchemaValidationError(
            f"{context}: source is only configurable when multiple sources are allowed"
        )
    if template_config.auto_fill_on_select and field_type != "coordinate":
        raise SchemaValidationError(
            f"{context}: auto_fill_on_select is only valid for coordinate fields"
        )

    return SchemaField(
        name=name,
        label=label,
        field_type=field_type,
        required=required,
        nullable=nullable,
        source=source,
        allowed_sources=allowed_sources,
        choices=choices_tuple,
        constraints=dict(constraints),
        default=default,
        components=components,
        bounds=bounds,
        unit=unit,
        component_of=component_of,
        csv_mappings=csv_mappings,
        table_visible=table_visible,
        table_order=table_order,
        table_format=table_format,
        serialization=dict(serialization),
        template_config=template_config,
    )


def _parse_csv_profiles(raw: Any, fields: dict[str, SchemaField]) -> dict[str, CsvProfile]:
    if not isinstance(raw, dict) or not raw:
        raise SchemaValidationError("csv_profiles must be a non-empty object")
    supported_time_formats = {"legacy_dot", "colon"}
    profiles: dict[str, CsvProfile] = {}
    for name, profile_raw in raw.items():
        if not isinstance(profile_raw, dict):
            raise SchemaValidationError(f"CSV profile {name!r} must be an object")
        columns = profile_raw.get("columns")
        if (
            not isinstance(columns, list)
            or not columns
            or not all(isinstance(item, str) and item for item in columns)
        ):
            raise SchemaValidationError(f"CSV profile {name!r}: columns must be a non-empty list")
        if len(set(columns)) != len(columns):
            raise SchemaValidationError(f"CSV profile {name!r}: columns must be unique")
        headers = profile_raw.get("headers")
        if not isinstance(headers, dict) or set(headers) != set(columns):
            raise SchemaValidationError(
                f"CSV profile {name!r}: headers must map every column to an export header"
            )
        if any(not isinstance(value, str) or not value for value in headers.values()):
            raise SchemaValidationError(f"CSV profile {name!r}: headers must be non-empty strings")
        time_format = profile_raw.get("time_format", "legacy_dot")
        if time_format not in supported_time_formats:
            raise SchemaValidationError(
                f"CSV profile {name!r}: unsupported time_format {time_format!r}"
            )
        encoding = profile_raw.get("encoding", "utf-8")
        newline = profile_raw.get("newline", "\r\n")
        if not isinstance(encoding, str) or not isinstance(newline, str):
            raise SchemaValidationError(f"CSV profile {name!r}: invalid encoding/newline")
        for field_def in fields.values():
            for mapping_profile, mapping in field_def.csv_mappings.items():
                if mapping_profile != name:
                    continue
                unknown = [column for column in mapping.columns if column not in columns]
                if unknown:
                    raise SchemaValidationError(
                        f"Field {field_def.name!r}: CSV profile {name!r} does not contain "
                        f"column(s): {', '.join(unknown)}"
                    )
        for column in columns:
            atomic_matches = [
                field_def
                for field_def in fields.values()
                if not field_def.is_coordinate_pair and column in field_def.csv_columns(name)
            ]
            if len(atomic_matches) != 1:
                raise SchemaValidationError(
                    f"CSV profile {name!r}: column {column!r} must belong to exactly one "
                    "non-coordinate field"
                )
        profiles[name] = CsvProfile(
            name=name,
            label=str(profile_raw.get("label", name)),
            status=str(profile_raw.get("status", "")),
            encoding=encoding,
            newline=newline,
            time_format=time_format,
            columns=tuple(columns),
            headers=dict(headers),
        )
    return profiles


def _validate_cross_references(schema: EventSchema) -> None:
    coordinate_fields = [field for field in schema.fields if field.is_coordinate_pair]
    for field_def in coordinate_fields:
        x_name, y_name = field_def.components
        for component_name in (x_name, y_name):
            component = schema.fields_by_name.get(component_name)
            if component is None:
                raise SchemaValidationError(
                    f"Field {field_def.name!r}: component {component_name!r} does not exist"
                )
            if component.field_type not in {"integer", "float"}:
                raise SchemaValidationError(
                    f"Field {field_def.name!r}: component {component_name!r} must be numeric"
                )
            if component.component_of != field_def.name:
                raise SchemaValidationError(
                    f"Field {component.name!r}: component_of must reference {field_def.name!r}"
                )
    for field_def in schema.fields:
        if field_def.is_coordinate_pair or field_def.component_of is None:
            continue
        owner = schema.fields_by_name.get(field_def.component_of)
        if owner is None or not owner.is_coordinate_pair:
            raise SchemaValidationError(
                f"Field {field_def.name!r}: component_of references an unknown coordinate field"
            )
        if field_def.name not in owner.components:
            raise SchemaValidationError(
                f"Field {field_def.name!r}: not listed in {owner.name!r} components"
            )
    for field_def in schema.fields:
        if field_def.default is not None:
            _validate_default_shape(field_def)
        for type_list_key in (
            "allowed_event_types",
            "required_event_types",
            "disallowed_event_types",
        ):
            listed_types = field_def.constraints.get(type_list_key)
            if listed_types is not None:
                unknown_types = [item for item in listed_types if item not in schema.event_types]
                if unknown_types:
                    raise SchemaValidationError(
                        f"Field {field_def.name!r}: {type_list_key} contains unknown event "
                        f"type(s): {', '.join(unknown_types)}"
                    )
        required_when = field_def.constraints.get("required_when")
        if required_when is not None:
            condition_field = required_when["field"]
            if condition_field not in schema.fields_by_name:
                raise SchemaValidationError(
                    f"Field {field_def.name!r}: required_when references unknown field "
                    f"{condition_field!r}"
                )
            if condition_field == field_def.name:
                raise SchemaValidationError(
                    f"Field {field_def.name!r}: required_when cannot reference itself"
                )
            unknown_types = [
                item for item in required_when["event_types"] if item not in schema.event_types
            ]
            if unknown_types:
                raise SchemaValidationError(
                    f"Field {field_def.name!r}: required_when contains unknown event "
                    f"type(s): {', '.join(unknown_types)}"
                )
    if "event" in schema.fields_by_name:
        event_field = schema.fields_by_name["event"]
        if event_field.field_type != "enum" or tuple(event_field.choices) != schema.event_types:
            raise SchemaValidationError(
                "Field 'event' must be an enum whose choices equal event_types.choices"
            )


def _validate_default_shape(field_def: SchemaField) -> None:
    value = field_def.default
    context = f"Field {field_def.name!r}: default"
    if field_def.field_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaValidationError(f"{context} must be an integer")
    elif field_def.field_type == "float":
        if not _is_number(value):
            raise SchemaValidationError(f"{context} must be a finite number")
    elif field_def.field_type == "text":
        if not isinstance(value, str):
            raise SchemaValidationError(f"{context} must be a string")
    elif field_def.field_type == "boolean":
        if not isinstance(value, bool):
            raise SchemaValidationError(f"{context} must be a boolean")
    elif field_def.field_type == "enum":
        if value not in field_def.choices:
            raise SchemaValidationError(f"{context} must be one of the enum choices")
    elif field_def.field_type == "timestamp":
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SchemaValidationError(f"{context} must be non-negative integer milliseconds")
    elif field_def.field_type == "json":
        if not isinstance(value, (dict, list)):
            raise SchemaValidationError(f"{context} must be structured JSON (object/list)")
    elif field_def.field_type == "coordinate_list":
        if not isinstance(value, list):
            raise SchemaValidationError(f"{context} must be a list of [x, y] pairs")
        for index, item in enumerate(value, start=1):
            if (
                not isinstance(item, list)
                or len(item) != 2
                or any(not _is_number(component) for component in item)
            ):
                raise SchemaValidationError(f"{context} item {index} must be a finite [x, y] pair")
            if field_def.bounds is not None:
                bound_x, bound_y = field_def.bounds
                if not (0 <= item[0] <= bound_x and 0 <= item[1] <= bound_y):
                    raise SchemaValidationError(
                        f"{context} item {index} must be within the pitch bounds"
                    )


def parse_event_schema(raw: Any) -> EventSchema:
    if not isinstance(raw, dict):
        raise SchemaValidationError("Event schema must be a JSON object")
    version = raw.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise SchemaValidationError("Event schema requires an integer schema_version")
    if version != SUPPORTED_SCHEMA_VERSION:
        raise SchemaValidationError(
            f"Unsupported event schema version {version}; this application supports version "
            f"{SUPPORTED_SCHEMA_VERSION}"
        )
    fields_raw = raw.get("fields")
    if not isinstance(fields_raw, list) or not fields_raw:
        raise SchemaValidationError("Event schema requires a non-empty fields list")
    parsed_fields = [_parse_field(item, index) for index, item in enumerate(fields_raw)]
    names = [item.name for item in parsed_fields]
    if len(names) != len(set(names)):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise SchemaValidationError(f"Duplicate schema field name(s): {', '.join(duplicates)}")
    fields_by_name = {item.name: item for item in parsed_fields}
    table_orders = [item.table_order for item in parsed_fields if item.table_visible]
    if len(table_orders) != len(set(table_orders)):
        raise SchemaValidationError("Visible table field orders must be unique")

    event_types_raw = raw.get("event_types")
    if not isinstance(event_types_raw, dict):
        raise SchemaValidationError("Event schema requires an event_types object")
    choices = event_types_raw.get("choices")
    if (
        not isinstance(choices, list)
        or not choices
        or any(not isinstance(item, str) or not item.strip() for item in choices)
    ):
        raise SchemaValidationError("event_types.choices must be a non-empty list of strings")
    if len(set(choices)) != len(choices):
        raise SchemaValidationError("event_types.choices must be unique")
    normalization = event_types_raw.get("normalization", "strip_lowercase")
    if normalization not in {"strip_lowercase", "strip"}:
        raise SchemaValidationError(f"Unsupported event normalization mode: {normalization!r}")
    aliases_raw = event_types_raw.get("aliases", {})
    if not isinstance(aliases_raw, dict):
        raise SchemaValidationError("event_types.aliases must be an object")
    aliases: dict[str, str] = {}
    for alias, target in aliases_raw.items():
        if not isinstance(alias, str) or not isinstance(target, str) or target not in choices:
            raise SchemaValidationError(
                f"Invalid event alias {alias!r}: target must be one of the configured event types"
            )
        normalized_alias = (
            alias.strip().lower() if normalization == "strip_lowercase" else alias.strip()
        )
        aliases[normalized_alias] = target
    for event_type in choices:
        normalized = (
            event_type.strip().lower() if normalization == "strip_lowercase" else event_type.strip()
        )
        aliases.setdefault(normalized, event_type)

    csv_profiles = _parse_csv_profiles(raw.get("csv_profiles"), fields_by_name)
    schema = EventSchema(
        schema_version=version,
        fields=tuple(parsed_fields),
        fields_by_name=fields_by_name,
        event_types=tuple(choices),
        event_aliases=aliases,
        csv_profiles=csv_profiles,
        normalization=normalization,
    )
    _validate_cross_references(schema)
    return schema


def load_event_schema(path: str | Path | None = None) -> EventSchema:
    schema_path = Path(path) if path is not None else DEFAULT_SCHEMA_PATH
    try:
        with schema_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError as exc:
        raise SchemaValidationError(f"Event schema file not found: {schema_path}") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SchemaValidationError(f"Cannot read event schema {schema_path}: {exc}") from exc
    return parse_event_schema(raw)
