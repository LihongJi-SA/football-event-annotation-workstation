from __future__ import annotations

import pytest

from app.annotation.event_model import EventRecord
from app.annotation.schema import load_event_schema, parse_event_schema
from app.annotation.templates import TemplateManager
from app.annotation.validation import (
    EventValidationError,
    ValidationIssue,
    ensure_valid_event,
    format_field_value,
    parse_field_text,
    validate_event_record,
)
from app.core.paths import CONFIG_DIR


@pytest.fixture
def schema():
    return load_event_schema()


@pytest.fixture
def templates(schema):
    return TemplateManager(schema, CONFIG_DIR / "event_templates.json")


def valid_pass(**overrides) -> EventRecord:
    values = dict(
        half=1,
        match_time_ms=920_000,
        event_type="pass",
        team=2,
        from_player=7,
        from_x=52.5,
        from_y=31.0,
    )
    values.update(overrides)
    return EventRecord(**values)


def all_types_schema():
    raw = {
        "schema_version": 1,
        "event_types": {"choices": ["pass"], "normalization": "strip_lowercase", "aliases": {}},
        "fields": [
            {
                "name": "event",
                "label": "Event",
                "type": "enum",
                "required": True,
                "nullable": False,
                "source": "derived",
                "allowed_sources": ["derived"],
                "choices": ["pass"],
                "csv": {"legacy": {"columns": ["event"], "header": "event"}},
                "table": {"visible": True, "order": 0},
            },
            {"name": "flag", "label": "Flag", "type": "boolean"},
            {"name": "note", "label": "Note", "type": "text"},
            {
                "name": "distance",
                "label": "Distance",
                "type": "float",
                "constraints": {"min": 0, "max": 10},
            },
            {
                "name": "count",
                "label": "Count",
                "type": "integer",
                "constraints": {"min": 1, "max": 5},
            },
            {
                "name": "when",
                "label": "When",
                "type": "timestamp",
                "constraints": {"min_ms": 0},
            },
            {
                "name": "mode",
                "label": "Mode",
                "type": "enum",
                "choices": ["a", "b"],
            },
            {
                "name": "point_x",
                "label": "Point x",
                "type": "float",
                "component_of": "point",
            },
            {
                "name": "point_y",
                "label": "Point y",
                "type": "float",
                "component_of": "point",
            },
            {
                "name": "point",
                "label": "Point",
                "type": "coordinate",
                "components": ["point_x", "point_y"],
                "bounds": [10, 10],
            },
            {
                "name": "meta",
                "label": "Meta",
                "type": "json",
                "constraints": {"object": True},
            },
        ],
        "csv_profiles": {
            "legacy": {
                "columns": ["event"],
                "headers": {"event": "event"},
                "time_format": "legacy_dot",
                "encoding": "utf-8",
                "newline": "\r\n",
            }
        },
    }
    for field in raw["fields"]:
        field.setdefault("required", False)
        field.setdefault("nullable", True)
        field.setdefault("source", "manual")
        field.setdefault("allowed_sources", [field["source"]])
    raw["fields"][0]["required"] = True
    raw["fields"][0]["nullable"] = False
    raw["fields"][0]["source"] = "derived"
    raw["fields"][0]["allowed_sources"] = ["derived"]
    return parse_event_schema(raw)


def test_record_field_access_uses_canonical_mapping() -> None:
    record = EventRecord(half=None, match_time_ms=None, event_type="pass")
    record = record.set_values(
        {
            "half": 2,
            "time": 45 * 60 * 1000 + 5000,
            "team": 1,
            "from": 9,
            "from_coordinates": (10.5, 20.0),
            "to": 11,
            "to_coordinates": (30, 40),
            "score": 0,
            "event": "pass",
        }
    )
    assert record.half == 2
    assert record.match_time_ms == 2_705_000
    assert record.from_player == 9
    assert record.to_player == 11
    assert record.from_x == 10.5 and record.from_y == 20.0
    assert record.get_value("from_coordinates") == (10.5, 20.0)
    assert record.get_value("to_coordinates") == (30.0, 40.0)
    assert record.get_value("event") == "pass"
    assert record.get_value("time") == 2_705_000
    assert record.has_partial_coordinates() == []

    cleared = record.set_values({"from_coordinates": None})
    assert cleared.get_value("from_coordinates") is None
    partial = record.set_values({"from_y": None})
    assert partial.has_partial_coordinates() == ["from_coordinates"]

    roundtripped = EventRecord.from_dict(record.to_dict())
    assert roundtripped == record


def test_valid_pass_event_has_no_issues(schema, templates) -> None:
    record = valid_pass()
    assert validate_event_record(record, schema, templates.get("pass")) == []
    ensure_valid_event(record, schema, templates.get("pass"))


def test_required_fields_are_enforced_with_template(schema, templates) -> None:
    template = templates.get("pass")
    record = EventRecord(half=None, match_time_ms=None, event_type="pass")
    issues = validate_event_record(record, schema, template)
    fields = {issue.field for issue in issues}
    assert {"half", "time", "team", "from", "from_coordinates"} <= fields
    assert not any(issue.field in {"to", "to_coordinates"} for issue in issues)
    with pytest.raises(EventValidationError) as excinfo:
        ensure_valid_event(record, schema, template)
    assert len(excinfo.value.issues) == len(issues)
    assert "is required" in str(excinfo.value)


def test_optional_fields_may_be_omitted(schema, templates) -> None:
    template = templates.get("set-piece")
    record = EventRecord(half=1, match_time_ms=0, event_type="set-piece", team=2)
    assert validate_event_record(record, schema, template) == []


def test_partial_and_out_of_bounds_coordinates_are_reported(schema, templates) -> None:
    template = templates.get("pass")
    partial = valid_pass(from_y=None)
    issues = validate_event_record(partial, schema, template)
    assert any(
        issue.field == "from_coordinates" and "requires both x and y" in issue.message
        for issue in issues
    )
    out_of_bounds = valid_pass(from_x=106.0, from_y=-1.0)
    issues = validate_event_record(out_of_bounds, schema, template)
    fields = {issue.field for issue in issues}
    assert "from_x" in fields and "from_y" in fields
    assert any("at least 0" in issue.message or "at most 105" in issue.message for issue in issues)


def test_score_only_applies_to_supported_event_types(schema, templates) -> None:
    for event_type in ("pass", "dribble", "cross", "shot", "penalty"):
        record = valid_pass(event_type=event_type, score=1, to_player=11, to_x=40.5, to_y=22.1)
        issues = validate_event_record(record, schema, templates.get(event_type))
        assert not any(issue.field == "score" for issue in issues)

    corner_with_score = valid_pass(event_type="corner", score=1)
    issues = validate_event_record(corner_with_score, schema, templates.get("corner"))
    assert any(
        issue.field == "score"
        and issue.message == "only applies to pass, dribble, shot, cross, penalty events"
        for issue in issues
    )
    invalid_score = valid_pass(event_type="shot", score=2)
    issues = validate_event_record(invalid_score, schema, templates.get("shot"))
    assert any(issue.field == "score" and "must be 0 or 1" in issue.message for issue in issues)


def test_pass_and_dribble_score_one_required_destination_fields(schema, templates) -> None:
    pass_template = templates.get("pass")
    dribble_template = templates.get("dribble")

    for event_type in ("pass", "dribble"):
        template = templates.get(event_type)
        score_zero = valid_pass(event_type=event_type, score=0)
        assert validate_event_record(score_zero, schema, template) == []
        blank_score = valid_pass(event_type=event_type)
        assert validate_event_record(blank_score, schema, template) == []

    pass_missing = valid_pass(event_type="pass", score=1)
    issues = validate_event_record(pass_missing, schema, pass_template)
    assert any(issue.field == "to" and issue.message == "is required" for issue in issues)
    assert any(
        issue.field == "to_coordinates" and issue.message == "is required" for issue in issues
    )
    partial_to = valid_pass(event_type="pass", score=1, to_player=11, to_x=40.5)
    issues = validate_event_record(partial_to, schema, pass_template)
    assert any(
        issue.field == "to_coordinates" and "requires both x and y" in issue.message
        for issue in issues
    )
    pass_complete = valid_pass(event_type="pass", score=1, to_player=11, to_x=40.5, to_y=22.1)
    assert validate_event_record(pass_complete, schema, pass_template) == []

    dribble_missing = valid_pass(event_type="dribble", score=1)
    issues = validate_event_record(dribble_missing, schema, dribble_template)
    assert not any(issue.field == "to" for issue in issues)
    assert any(
        issue.field == "to_coordinates" and issue.message == "is required" for issue in issues
    )
    dribble_partial = valid_pass(event_type="dribble", score=1, to_x=40.5)
    issues = validate_event_record(dribble_partial, schema, dribble_template)
    assert any(
        issue.field == "to_coordinates" and "requires both x and y" in issue.message
        for issue in issues
    )
    dribble_complete = valid_pass(event_type="dribble", score=1, to_x=40.5, to_y=22.1)
    assert validate_event_record(dribble_complete, schema, dribble_template) == []


def test_invalid_values_and_event_types_are_reported(schema, templates) -> None:
    cases = [
        (valid_pass(half=3), "half", "must be 1 or 2"),
        (valid_pass(match_time_ms=-1), "time", "at least 00:00"),
        (valid_pass(team="1"), "team", "must be 1 or 2"),
        (valid_pass(from_player=0), "from", "at least 1"),
        (valid_pass(from_player=True), "from", "whole number"),
        (valid_pass(from_x="52"), "from_x", "finite number"),
        (valid_pass(from_x=float("nan")), "from_x", "finite number"),
        (valid_pass(event_type="freekick"), "event", "must be one of"),
        (valid_pass(extra={"ok": 1}), "extra", None),
    ]
    for record, field_name, expected in cases:
        issues = validate_event_record(record, schema, templates.get("pass"))
        matching = [issue for issue in issues if issue.field == field_name]
        if expected is None:
            assert not matching
        else:
            assert any(expected in issue.message for issue in matching), (record, issues)
    empty_event = valid_pass().with_metadata(event_type="")
    assert any(
        issue == ValidationIssue("event", "is required")
        for issue in validate_event_record(empty_event, schema)
    )


def test_extra_must_be_json_object(schema, templates) -> None:
    issues = validate_event_record(valid_pass(extra=[1, 2]), schema, templates.get("pass"))
    assert any(issue.field == "extra" and "JSON object" in issue.message for issue in issues)


def test_all_declared_field_types_are_supported() -> None:
    schema = all_types_schema()
    record = EventRecord(half=None, match_time_ms=None, event_type="pass").set_values(
        {
            "flag": True,
            "note": "hello",
            "distance": 2.5,
            "count": 3,
            "when": 1000,
            "mode": "a",
            "point_x": 1.5,
            "point_y": 2.5,
            "meta": {"k": 1},
        }
    )
    assert validate_event_record(record, schema) == []

    invalid = {
        "flag": ("yes", "must be true or false"),
        "note": (5, "must be text"),
        "distance": (11.0, "at most 10"),
        "count": (True, "whole number"),
        "when": (-1, "at least 00:00"),
        "mode": ("c", "must be a or b"),
        "meta": ([1], "must be a JSON object"),
    }
    for field_name, (value, expected) in invalid.items():
        broken = record.set_values({field_name: value})
        issues = validate_event_record(broken, schema)
        assert any(issue.field == field_name and expected in issue.message for issue in issues), (
            field_name,
            issues,
        )
    partial = record.set_values({"point_y": None})
    assert any(
        issue.field == "point" and "requires both x and y" in issue.message
        for issue in validate_event_record(partial, schema)
    )
    out_of_bounds = record.set_values({"point_x": 20.0})
    assert any(
        issue.field == "point" and "x must be between 0 and 10" in issue.message
        for issue in validate_event_record(out_of_bounds, schema)
    )


@pytest.mark.parametrize(
    ("field_name", "text", "expected"),
    [
        ("half", "2", 2),
        ("team", " 1 ", 1),
        ("from", "7", 7),
        ("from", "", None),
        ("from_x", "52.5", 52.5),
        ("time", "15.2", 920_000),
        ("time", "15:20", 920_000),
        ("score", "1", 1),
        ("extra", '{"a": 1}', {"a": 1}),
    ],
)
def test_parse_field_text(schema, field_name: str, text: str, expected) -> None:
    assert parse_field_text(schema.field(field_name), text) == expected


@pytest.mark.parametrize(
    ("field_name", "text", "message"),
    [
        ("team", "x", "must be 1 or 2"),
        ("from", "1.5", "whole number"),
        ("from_x", "nan", "finite number"),
        ("time", "bad", "match time"),
        ("extra", "[]", "JSON object"),
        ("from_coordinates", "1,2", "separate x and y"),
    ],
)
def test_parse_field_text_rejects_invalid(schema, field_name: str, text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_field_text(schema.field(field_name), text)


def test_format_field_value(schema) -> None:
    assert format_field_value(schema.field("time"), 920_000) == "15:20"
    assert format_field_value(schema.field("from_x"), 52.5) == "52.5"
    assert format_field_value(schema.field("from_x"), 31.0) == "31"
    assert format_field_value(schema.field("from"), 7) == "7"
    assert format_field_value(schema.field("from"), None) == ""
    assert format_field_value(schema.field("extra"), {"a": 1}) == '{"a": 1}'


def test_penalty_shot_zone_only_applies_to_penalty(schema, templates) -> None:
    for zone in (
        "Top-left",
        "Top",
        "Top-right",
        "Mid-left",
        "Mid",
        "Mid-right",
        "Down-left",
        "Down",
        "Down-right",
    ):
        record = valid_pass(event_type="penalty", extra={"penalty_shot_zone": zone})
        issues = validate_event_record(record, schema, templates.get("penalty"))
        assert not any(issue.field == "penalty_shot_zone" for issue in issues)

    invalid = valid_pass(event_type="penalty", extra={"penalty_shot_zone": "Center"})
    issues = validate_event_record(invalid, schema, templates.get("penalty"))
    assert any(
        issue.field == "penalty_shot_zone" and "must be" in issue.message for issue in issues
    )

    wrong_type = valid_pass(extra={"penalty_shot_zone": "Top"})
    issues = validate_event_record(wrong_type, schema, templates.get("pass"))
    assert any(
        issue.field == "penalty_shot_zone" and "only applies to penalty" in issue.message
        for issue in issues
    )
