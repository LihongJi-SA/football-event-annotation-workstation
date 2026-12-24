from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from app.annotation.schema import EventSchema, SchemaField
from app.video.time_mapping import format_clock, parse_clock

if TYPE_CHECKING:
    from app.annotation.event_model import EventRecord
    from app.annotation.templates import EventTemplate


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    field: str
    message: str

    def __str__(self) -> str:
        return f"{self.field}: {self.message}" if self.field else self.message


class EventValidationError(ValueError):
    def __init__(self, issues: list[ValidationIssue]) -> None:
        self.issues = tuple(issues)
        detail = "; ".join(str(issue) for issue in self.issues)
        super().__init__(f"Event validation failed: {detail}")


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _enum_matches(choices: tuple[Any, ...], value: Any) -> bool:
    for choice in choices:
        if type(value) is type(choice) and value == choice:
            return True
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and isinstance(choice, (int, float))
            and not isinstance(choice, bool)
            and value == choice
            and not (isinstance(value, float) and not value.is_integer())
        ):
            return True
    return False


def _choice_text(choices: tuple[Any, ...]) -> str:
    if len(choices) == 2:
        return f"{choices[0]} or {choices[1]}"
    return ", ".join(str(choice) for choice in choices)


def _check_numeric_constraints(field: SchemaField, value: int | float) -> str | None:
    constraints = field.constraints
    minimum = constraints.get("min")
    maximum = constraints.get("max")
    if minimum is not None and value < minimum:
        return f"must be at least {minimum}"
    if maximum is not None and value > maximum:
        return f"must be at most {maximum}"
    return None


def validate_field_value(field: SchemaField, value: Any) -> str | None:
    field_type = field.field_type
    if field_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return "must be a whole number"
        return _check_numeric_constraints(field, value)
    if field_type == "float":
        if not _is_number(value):
            return "must be a finite number"
        return _check_numeric_constraints(field, value)
    if field_type == "text":
        if not isinstance(value, str):
            return "must be text"
        min_length = field.constraints.get("min_length")
        max_length = field.constraints.get("max_length")
        if min_length is not None and len(value) < min_length:
            return f"must be at least {min_length} characters"
        if max_length is not None and len(value) > max_length:
            return f"must be at most {max_length} characters"
        return None
    if field_type == "boolean":
        if not isinstance(value, bool):
            return "must be true or false"
        return None
    if field_type == "enum":
        if not _enum_matches(field.choices, value):
            return f"must be {_choice_text(field.choices)}"
        return None
    if field_type == "timestamp":
        if isinstance(value, bool) or not isinstance(value, int):
            return "must be a whole number of milliseconds"
        minimum = field.constraints.get("min_ms")
        maximum = field.constraints.get("max_ms")
        if minimum is not None and value < minimum:
            return f"must be at least {format_clock(minimum)}"
        if maximum is not None and value > maximum:
            return f"must be at most {format_clock(maximum)}"
        return None
    if field_type == "json":
        wants_object = field.constraints.get("object", False)
        if wants_object:
            if not isinstance(value, dict):
                return "must be a JSON object"
        elif not isinstance(value, (dict, list)):
            return "must be structured JSON (object or list)"
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError):
            return "must contain only valid JSON values"
        return None
    if field_type == "coordinate":
        return None
    if field_type == "coordinate_list":
        if not isinstance(value, list):
            return "must be a list of [x, y] coordinate pairs"
        bounds = field.bounds
        for index, item in enumerate(value, start=1):
            if (
                not isinstance(item, (list, tuple))
                or len(item) != 2
                or not _is_number(item[0])
                or not _is_number(item[1])
            ):
                return f"item {index} must be a finite [x, y] coordinate pair"
            if bounds is not None:
                bound_x, bound_y = bounds
                if not (0 <= item[0] <= bound_x and 0 <= item[1] <= bound_y):
                    return f"item {index} must be within 0..{bound_x:g} m by 0..{bound_y:g} m"
        return None
    return f"has unsupported field type {field_type!r}"


def _condition_requires_field(
    record: EventRecord, field: SchemaField, event_type: str | None
) -> bool:
    condition = field.constraints.get("required_when")
    if not condition:
        return False
    if event_type not in condition["event_types"]:
        return False
    other = record.get_value(condition["field"])
    expected = condition["equals"]
    if isinstance(other, bool) != isinstance(expected, bool):
        return False
    return other == expected


def validate_event_record(
    record: EventRecord,
    schema: EventSchema,
    template: EventTemplate | None = None,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    event_type = record.event_type
    if event_type is None or event_type == "":
        issues.append(ValidationIssue("event", "is required"))
    elif event_type not in schema.event_types:
        issues.append(
            ValidationIssue(
                "event",
                "must be one of: " + ", ".join(schema.event_types),
            )
        )

    template_fields = {item.name: item for item in template.fields} if template else {}
    for field in schema.fields:
        name = field.name
        if name == "event":
            continue
        template_field = template_fields.get(name)
        required = (
            field.required
            or bool(template_field and template_field.required)
            or _condition_requires_field(record, field, event_type)
        )
        if event_type in (field.constraints.get("required_event_types") or ()):
            required = True
        disallowed_types = field.constraints.get("disallowed_event_types") or ()
        disallowed_here = event_type in disallowed_types and event_type in schema.event_types

        if field.is_coordinate_pair:
            x_name, y_name = field.components
            x_value = record.get_value(x_name)
            y_value = record.get_value(y_name)
            if x_value is None and y_value is None:
                if required:
                    issues.append(ValidationIssue(name, "is required"))
                continue
            if disallowed_here:
                issues.append(
                    ValidationIssue(
                        name,
                        "does not apply to " + ", ".join(disallowed_types) + " events",
                    )
                )
                continue
            if (x_value is None) != (y_value is None):
                issues.append(
                    ValidationIssue(name, "requires both x and y coordinates (or leave both blank)")
                )
                continue
            if field.bounds is not None and _is_number(x_value) and _is_number(y_value):
                bound_x, bound_y = field.bounds
                x_component = schema.fields_by_name.get(x_name)
                y_component = schema.fields_by_name.get(y_name)
                x_has_own_bounds = bool(
                    x_component
                    and "min" in x_component.constraints
                    and "max" in x_component.constraints
                )
                y_has_own_bounds = bool(
                    y_component
                    and "min" in y_component.constraints
                    and "max" in y_component.constraints
                )
                if not x_has_own_bounds and not (0 <= x_value <= bound_x):
                    issues.append(ValidationIssue(name, f"x must be between 0 and {bound_x:g} m"))
                if not y_has_own_bounds and not (0 <= y_value <= bound_y):
                    issues.append(ValidationIssue(name, f"y must be between 0 and {bound_y:g} m"))
            continue

        value = record.get_value(name)

        if value is not None and disallowed_here:
            issues.append(
                ValidationIssue(
                    name,
                    "does not apply to " + ", ".join(disallowed_types) + " events",
                )
            )
            continue

        if value is None:
            if required:
                issues.append(ValidationIssue(name, "is required"))
            elif not field.nullable:
                issues.append(ValidationIssue(name, "cannot be blank"))
            continue

        message = validate_field_value(field, value)
        if message is not None:
            issues.append(ValidationIssue(name, message))
            continue

        allowed_event_types = field.constraints.get("allowed_event_types")
        if (
            allowed_event_types
            and event_type not in allowed_event_types
            and event_type in schema.event_types
        ):
            issues.append(
                ValidationIssue(
                    name,
                    "only applies to " + ", ".join(allowed_event_types) + " events",
                )
            )
    return issues


def ensure_valid_event(
    record: EventRecord,
    schema: EventSchema,
    template: EventTemplate | None = None,
) -> None:
    issues = validate_event_record(record, schema, template)
    if issues:
        raise EventValidationError(issues)


def parse_field_text(field: SchemaField, text: str) -> Any:
    stripped = text.strip()
    if stripped == "":
        return None
    field_type = field.field_type
    if field_type == "integer":
        try:
            return int(stripped)
        except ValueError as exc:
            raise ValueError("must be a whole number") from exc
    if field_type == "float":
        try:
            value = float(stripped)
        except ValueError as exc:
            raise ValueError("must be a number") from exc
        if not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value
    if field_type == "text":
        return stripped
    if field_type == "boolean":
        lowered = stripped.lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
        raise ValueError("must be true or false")
    if field_type == "enum":
        if all(
            isinstance(choice, int) and not isinstance(choice, bool) for choice in field.choices
        ):
            try:
                number = int(stripped)
            except ValueError as exc:
                raise ValueError(f"must be {_choice_text(field.choices)}") from exc
            if not _enum_matches(field.choices, number):
                raise ValueError(f"must be {_choice_text(field.choices)}")
            return number
        lowered = stripped.lower()
        for choice in field.choices:
            if isinstance(choice, str) and choice.lower() == lowered:
                return choice
        raise ValueError(f"must be {_choice_text(field.choices)}")
    if field_type == "timestamp":
        try:
            return parse_clock(stripped)
        except ValueError as exc:
            raise ValueError("must be a match time in MM:SS format") from exc
    if field_type == "json":
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError("must be valid JSON") from exc
        if field.constraints.get("object", False):
            if not isinstance(parsed, dict):
                raise ValueError("must be a JSON object")
        elif not isinstance(parsed, (dict, list)):
            raise ValueError("must be structured JSON (object or list)")
        return parsed
    if field_type == "coordinate":
        raise ValueError(
            "coordinate fields are edited through coordinate controls; "
            "enter separate x and y values"
        )
    if field_type == "coordinate_list":
        raise ValueError("coordinate_list fields are edited through coordinate list controls")
    raise ValueError(f"unsupported field type {field_type!r}")


def format_number(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    if value == 0:
        return "0"
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    if text in {"", "-0"}:
        return "0"
    return text


def format_field_value(field: SchemaField, value: Any) -> str:
    if value is None:
        return ""
    if field.field_type == "timestamp" and isinstance(value, int):
        return format_clock(value)
    if field.field_type == "float" and isinstance(value, (int, float)):
        return format_number(value)
    if field.field_type == "boolean":
        return "true" if value else "false"
    if field.field_type == "json":
        return json.dumps(value, ensure_ascii=False)
    if field.field_type == "coordinate" and isinstance(value, (tuple, list)):
        return ", ".join("" if item is None else format_number(item) for item in value)
    if field.field_type == "coordinate_list" and isinstance(value, (list, tuple)):
        return "; ".join(
            ", ".join(format_number(item) for item in pair)
            if isinstance(pair, (list, tuple)) and len(pair) == 2
            else str(pair)
            for pair in value
        )
    return str(value)
