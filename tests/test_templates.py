from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from app.annotation.event_model import EventRecord
from app.annotation.schema import load_event_schema
from app.annotation.templates import (
    EventTemplate,
    TemplateField,
    TemplateManager,
    TemplateValidationError,
    parse_templates,
)
from app.annotation.validation import validate_event_record
from app.core.paths import CONFIG_DIR


def raw_templates() -> dict:
    return json.loads((CONFIG_DIR / "event_templates.json").read_text(encoding="utf-8"))


def pass_template_raw(raw: dict) -> dict:
    for template in raw["templates"]:
        if template["event_type"] == "pass":
            return template
    raise AssertionError("pass template missing")


def pass_field_raw(raw: dict, name: str) -> dict:
    for field in pass_template_raw(raw)["fields"]:
        if field["name"] == name:
            return field
    raise AssertionError(f"pass template field {name} missing")


@pytest.fixture
def schema():
    return load_event_schema()


@pytest.fixture
def templates_path(tmp_path: Path) -> Path:
    target = tmp_path / "event_templates.json"
    shutil.copyfile(CONFIG_DIR / "event_templates.json", target)
    return target


def test_default_templates_load_with_expected_requiredness(schema, templates_path: Path) -> None:
    manager = TemplateManager(schema, templates_path)
    templates = manager.all_templates()
    assert [item.event_type for item in templates] == list(schema.event_types)
    pass_template = manager.get("pass")
    assert pass_template.version == 3
    assert pass_template.label == "Pass"
    assert [field.name for field in pass_template.visible_fields()] == [
        "half",
        "time",
        "team",
        "from",
        "from_coordinates",
        "score",
        "to",
        "to_coordinates",
    ]
    assert pass_template.field("from").required is True
    assert pass_template.field("to").required is False
    assert pass_template.field("from_coordinates").auto_fill_on_select is True
    assert pass_template.field("to_coordinates").auto_fill_on_select is True
    assert pass_template.field("to_coordinates").source == "manual"
    assert pass_template.field("score") is not None
    assert pass_template.field("score").visible is True
    assert pass_template.field("score").order == 6
    dribble = manager.get("dribble")
    assert dribble.version == 5
    assert [field.name for field in dribble.visible_fields()] == [
        "half",
        "time",
        "team",
        "from",
        "from_coordinates",
        "score",
        "to_coordinates",
    ]
    assert dribble.field("to").visible is False
    shot = manager.get("shot")
    assert shot.version == 2
    assert shot.field("score") is not None
    assert shot.field("to").visible is False
    assert shot.field("teammates").visible is True
    penalty = manager.get("penalty")
    assert penalty.version == 3
    assert [field.name for field in penalty.visible_fields()] == [
        "half",
        "time",
        "team",
        "from",
        "score",
        "penalty_shot_zone",
    ]
    assert penalty.field("penalty_shot_zone").order == 9
    assert penalty.field("penalty_shot_zone").visible is True
    assert penalty.field("penalty_shot_zone").source == "manual"


def test_template_snapshot_roundtrips(schema, templates_path: Path) -> None:
    manager = TemplateManager(schema, templates_path)
    template = manager.get("cross")
    snapshot = template.to_snapshot(schema)
    assert snapshot["schema_version"] == schema.schema_version
    restored = manager.template_from_snapshot(snapshot)
    assert restored == template


def test_parse_templates_accepts_valid_payload(schema) -> None:
    template_set = parse_templates(raw_templates(), schema)
    assert len(template_set.templates) == len(schema.event_types)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda raw: raw.update(templates_format_version=2), "Unsupported templates format"),
        (lambda raw: raw.update(templates=[]), "non-empty templates list"),
        (
            lambda raw: raw["templates"].append(copy.deepcopy(raw["templates"][0])),
            "Duplicate template",
        ),
        (
            lambda raw: pass_template_raw(raw).update(event_type="freekick"),
            "not one of the schema event types",
        ),
        (
            lambda raw: pass_field_raw(raw, "from").pop("name"),
            "name must be a non-empty string",
        ),
        (
            lambda raw: pass_field_raw(raw, "from").update(name="unknown_field"),
            "not declared in the event schema",
        ),
        (
            lambda raw: pass_template_raw(raw)["fields"].append(
                copy.deepcopy(pass_field_raw(raw, "from"))
            ),
            "duplicate field",
        ),
        (
            lambda raw: pass_field_raw(raw, "half").update(required=False),
            "cannot weaken requiredness",
        ),
        (
            lambda raw: pass_template_raw(raw)["fields"].append(
                {
                    "name": "from_x",
                    "required": True,
                    "visible": False,
                    "order": 0,
                    "source": "detection",
                    "default": None,
                    "auto_fill_on_select": False,
                }
            ),
            "does not permit templates to require",
        ),
        (
            lambda raw: pass_field_raw(raw, "to").update(type="text"),
            "unknown key",
        ),
        (
            lambda raw: pass_template_raw(raw)["fields"].append(
                {
                    "name": "from_x",
                    "required": False,
                    "visible": True,
                    "order": 20,
                    "source": "detection",
                    "default": None,
                    "auto_fill_on_select": False,
                }
            ),
            "does not permit templates to configure visibility",
        ),
        (
            lambda raw: pass_field_raw(raw, "from_coordinates").update(source="video"),
            "source must be one of",
        ),
        (
            lambda raw: pass_template_raw(raw)["fields"].append(
                {
                    "name": "to_x",
                    "required": False,
                    "visible": False,
                    "order": 0,
                    "source": "detection",
                    "default": None,
                    "auto_fill_on_select": False,
                }
            ),
            "does not permit templates to override",
        ),
        (
            lambda raw: pass_field_raw(raw, "half").update(default=1),
            "does not permit a template default",
        ),
        (
            lambda raw: pass_template_raw(raw)["fields"].append(
                {
                    "name": "from_x",
                    "required": False,
                    "visible": False,
                    "order": 0,
                    "source": "detection",
                    "default": None,
                    "auto_fill_on_select": True,
                }
            ),
            "does not permit auto_fill_on_select",
        ),
        (
            lambda raw: pass_field_raw(raw, "to").update(order=1),
            "field orders must be unique",
        ),
        (
            lambda raw: pass_case_remove_field(raw, "team"),
            "missing schema-required field",
        ),
    ],
)
def test_invalid_template_definitions_are_rejected(schema, mutate, message: str) -> None:
    raw = raw_templates()
    mutate(raw)
    with pytest.raises(TemplateValidationError, match=message):
        parse_templates(raw, schema)


def pass_case_remove_field(raw: dict, name: str) -> None:
    fields = pass_template_raw(raw)["fields"]
    pass_template_raw(raw)["fields"] = [item for item in fields if item["name"] != name]


def test_save_template_bumps_version_only_when_changed(schema, templates_path: Path) -> None:
    manager = TemplateManager(schema, templates_path)
    original = manager.get("pass")
    unchanged = manager.save_template("pass", original.label, original.fields)
    assert unchanged.version == 3
    assert manager.get("pass").version == 3

    changed_fields = [
        TemplateField(name="to", required=True, visible=True, order=7, source="manual")
        if field.name == "to"
        else field
        for field in original.fields
    ]
    saved = manager.save_template("pass", "Pass", changed_fields)
    assert saved.version == 4
    assert manager.get("pass").version == 4
    reloaded = TemplateManager(schema, templates_path)
    assert reloaded.get("pass").version == 4
    assert reloaded.get("pass").field("to").required is True
    assert reloaded.get("shot").version == 2
    assert not templates_path.with_name(templates_path.name + ".tmp").exists()


def test_invalid_template_save_does_not_modify_file(schema, templates_path: Path) -> None:
    manager = TemplateManager(schema, templates_path)
    before = templates_path.read_text(encoding="utf-8")
    original = manager.get("pass")
    invalid_fields = [
        TemplateField(name="team", required=False, visible=True, order=3, source="manual")
        if field.name == "team"
        else field
        for field in original.fields
    ]
    with pytest.raises(TemplateValidationError, match="cannot weaken requiredness"):
        manager.save_template("pass", "Pass", invalid_fields)
    assert templates_path.read_text(encoding="utf-8") == before
    assert manager.get("pass").version == 3


def test_reload_picks_up_external_json_edits(schema, templates_path: Path) -> None:
    manager = TemplateManager(schema, templates_path)
    assert manager.get("pass").label == "Pass"
    raw = json.loads(templates_path.read_text(encoding="utf-8"))
    pass_template_raw(raw)["label"] = "Forward pass"
    pass_template_raw(raw)["version"] = 4
    templates_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    manager.reload()
    assert manager.get("pass").label == "Forward pass"
    assert manager.get("pass").version == 4


def test_invalid_reload_keeps_previous_templates(schema, templates_path: Path) -> None:
    manager = TemplateManager(schema, templates_path)
    templates_path.write_text("{}", encoding="utf-8")
    with pytest.raises(TemplateValidationError):
        manager.reload()
    assert manager.get("pass").label == "Pass"


def test_template_change_does_not_corrupt_old_events(schema, templates_path: Path) -> None:
    manager = TemplateManager(schema, templates_path)
    old_template = manager.get("pass")
    old_record = EventRecord(
        half=1,
        match_time_ms=10_000,
        event_type="pass",
        team=1,
        from_player=9,
        from_x=20.0,
        from_y=10.0,
        template_version=old_template.version,
        template_snapshot=old_template.to_snapshot(schema),
    )
    assert validate_event_record(old_record, schema, old_template) == []

    new_fields = [
        TemplateField(name="to", required=True, visible=True, order=7, source="manual")
        if field.name == "to"
        else field
        for field in old_template.fields
    ]
    new_template = manager.save_template("pass", "Pass", new_fields)
    assert new_template.version == 4
    assert new_template.field("to").required is True

    new_record = old_record.with_metadata(id=None, template_version=None, template_snapshot=None)
    issues = validate_event_record(new_record, schema, new_template)
    assert any(issue.field == "to" and issue.message == "is required" for issue in issues)

    retained = manager.template_for_event(old_record.event_type, old_record.template_snapshot)
    assert retained == old_template
    assert retained.version == 3
    assert validate_event_record(old_record, schema, retained) == []


def test_template_for_event_falls_back_to_active_when_no_snapshot(
    schema, templates_path: Path
) -> None:
    manager = TemplateManager(schema, templates_path)
    assert manager.template_for_event("pass", None) == manager.get("pass")
    with pytest.raises(TemplateValidationError):
        manager.template_for_event("freekick", None)


def test_missing_templates_file_errors(schema, tmp_path: Path) -> None:
    with pytest.raises(TemplateValidationError, match="not found"):
        TemplateManager(schema, tmp_path / "missing.json")


def test_event_template_from_dict_rejects_bad_snapshot(schema) -> None:
    raw = pass_template_raw(raw_templates())
    raw["fields"] = []
    with pytest.raises(TemplateValidationError):
        EventTemplate.from_dict(raw, schema)
