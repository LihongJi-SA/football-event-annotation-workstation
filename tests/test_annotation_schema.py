from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from app.annotation.schema import (
    EventSchema,
    SchemaValidationError,
    load_event_schema,
    parse_event_schema,
)
from app.core.paths import CONFIG_DIR


def default_raw_schema() -> dict:
    return json.loads((CONFIG_DIR / "event_schema.json").read_text(encoding="utf-8"))


def raw_field(raw: dict, name: str) -> dict:
    for field in raw["fields"]:
        if field["name"] == name:
            return field
    raise AssertionError(f"missing field {name}")


def test_default_schema_loads_and_exposes_metadata() -> None:
    schema = load_event_schema()
    assert schema.schema_version == 1
    assert schema.event_types == (
        "pass",
        "dribble",
        "shot",
        "cross",
        "corner",
        "set-piece",
        "penalty",
        "substitution",
    )
    assert [field.name for field in schema.table_fields()] == [
        "half",
        "frame",
        "time",
        "team",
        "from",
        "from_x",
        "from_y",
        "to",
        "to_x",
        "to_y",
        "event",
        "score",
    ]
    assert [field.name for field in schema.coordinate_fields()] == [
        "from_coordinates",
        "to_coordinates",
        "goalkeeper_coordinates",
    ]
    assert schema.field("from").field_type == "integer"
    assert schema.field("from_x").constraints["max"] == 105.0
    assert schema.field("time").field_type == "timestamp"
    assert schema.field("extra").field_type == "json"
    zone = schema.field("penalty_shot_zone")
    assert zone.label == "Penalty shot zone"
    assert zone.field_type == "enum"
    assert zone.choices == (
        "Top-left",
        "Top",
        "Top-right",
        "Mid-left",
        "Mid",
        "Mid-right",
        "Down-left",
        "Down",
        "Down-right",
    )
    assert zone.constraints["allowed_event_types"] == ["penalty"]
    score = schema.field("score")
    assert score.constraints["allowed_event_types"] == [
        "pass",
        "dribble",
        "shot",
        "cross",
        "penalty",
    ]
    pass_condition = {"field": "score", "equals": 1, "event_types": ["pass"]}
    destination_condition = {"field": "score", "equals": 1, "event_types": ["pass", "dribble"]}
    assert schema.field("to").constraints["required_when"] == pass_condition
    assert schema.field("to_coordinates").constraints["required_when"] == destination_condition
    assert schema.normalize_event_type("  SHOT ") == "shot"
    assert schema.normalize_event_type("set piece") == "set-piece"
    assert schema.normalize_event_type("SetPiece") == "set-piece"
    with pytest.raises(ValueError, match="Unknown event type"):
        schema.normalize_event_type("freekick")


def test_default_legacy_csv_profile_reflects_observed_contract() -> None:
    profile = load_event_schema().profile("legacy")
    assert profile.columns == (
        "half",
        "frame",
        "time",
        "team",
        "from",
        "from_x",
        "from_y",
        "to",
        "to_x",
        "to_y",
        "event",
        "score",
    )
    assert profile.header_for("frame") == "frame"
    assert profile.header_for("to") == "to "
    assert profile.header_for("event") == "event"
    assert profile.time_format == "legacy_dot"
    assert profile.newline == "\r\n"
    assert profile.encoding == "utf-8"
    with pytest.raises(SchemaValidationError):
        load_event_schema().profile("missing")


def test_parse_accepts_round_tripped_schema_json() -> None:
    raw = default_raw_schema()
    schema = parse_event_schema(raw)
    assert isinstance(schema, EventSchema)
    assert schema.field("from_coordinates").components == ("from_x", "from_y")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda raw: raw.update(schema_version=2), "Unsupported event schema version"),
        (lambda raw: raw.update(schema_version=True), "integer schema_version"),
        (lambda raw: raw.update(fields=[]), "non-empty fields"),
        (
            lambda raw: raw["fields"].append(copy.deepcopy(raw["fields"][0])),
            "Duplicate schema field",
        ),
        (
            lambda raw: raw_field(raw, "team").update(type="colour"),
            "unsupported field type",
        ),
        (
            lambda raw: raw_field(raw, "team").update(nullable=True),
            "required fields cannot be nullable",
        ),
        (
            lambda raw: raw_field(raw, "team").update(choices=[]),
            "enum choices",
        ),
        (
            lambda raw: raw_field(raw, "from").update(choices=[1, 2]),
            "choices are only valid for enum",
        ),
        (
            lambda raw: raw_field(raw, "from_coordinates").update(components=["from_x"]),
            "require components",
        ),
        (
            lambda raw: raw_field(raw, "from_coordinates").update(components=["from_x", "nope"]),
            "does not exist",
        ),
        (
            lambda raw: raw_field(raw, "from_x").update(component_of="to_coordinates"),
            "component_of must reference",
        ),
        (
            lambda raw: raw_field(raw, "from").update(default="x"),
            "must be an integer",
        ),
        (
            lambda raw: raw_field(raw, "from").update(
                template_config={"required": True, "bogus": True}
            ),
            "unknown template_config key",
        ),
        (
            lambda raw: raw["event_types"]["aliases"].update(nope="missing"),
            "Invalid event alias",
        ),
        (
            lambda raw: raw["csv_profiles"]["legacy"]["headers"].pop("to"),
            "headers must map every column",
        ),
        (
            lambda raw: raw["csv_profiles"]["legacy"].update(
                columns=["half"], headers={"half": "half"}
            ),
            "does not contain column",
        ),
        (
            lambda raw: raw_field(raw, "score")["constraints"].update(
                allowed_event_types=["sprint"]
            ),
            "unknown event type",
        ),
        (
            lambda raw: raw_field(raw, "to")["constraints"].update(
                required_when={"field": "score", "equals": 1}
            ),
            "must contain field, equals, and event_types",
        ),
        (
            lambda raw: raw_field(raw, "to")["constraints"].update(
                required_when={"field": "missing", "equals": 1, "event_types": ["pass"]}
            ),
            "unknown field",
        ),
        (
            lambda raw: raw_field(raw, "to")["constraints"].update(
                required_when={"field": "to", "equals": 1, "event_types": ["pass"]}
            ),
            "cannot reference itself",
        ),
        (
            lambda raw: raw_field(raw, "to")["constraints"].update(
                required_when={"field": "score", "equals": 1, "event_types": ["sprint"]}
            ),
            "unknown event type",
        ),
    ],
)
def test_invalid_schema_definitions_are_rejected(mutate, message: str) -> None:
    raw = default_raw_schema()
    mutate(raw)
    with pytest.raises(SchemaValidationError, match=message):
        parse_event_schema(raw)


def test_duplicate_table_order_is_rejected() -> None:
    raw = default_raw_schema()
    raw_field(raw, "team")["table"]["order"] = 0
    with pytest.raises(SchemaValidationError, match="table field orders must be unique"):
        parse_event_schema(raw)


def test_missing_or_malformed_schema_file_errors(tmp_path: Path) -> None:
    with pytest.raises(SchemaValidationError, match="not found"):
        load_event_schema(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Cannot read event schema"):
        load_event_schema(broken)
