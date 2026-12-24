from __future__ import annotations

import json
import shutil
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app.annotation.schema import load_event_schema
from app.annotation.templates import TemplateManager, TemplateValidationError
from app.core.paths import CONFIG_DIR
from app.ui.template_editor import TemplateEditorDialog


def make_dialog(qtbot, tmp_path: Path) -> tuple[TemplateEditorDialog, TemplateManager, Path]:
    path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", path)
    schema = load_event_schema()
    manager = TemplateManager(schema, path)
    dialog = TemplateEditorDialog(schema, manager)
    qtbot.addWidget(dialog)
    dialog.show()
    QApplication.processEvents()
    return dialog, manager, path


def wire_synchronous_save(dialog: TemplateEditorDialog, manager: TemplateManager) -> list:
    calls: list = []

    def handle(event_type, label, fields):
        calls.append((event_type, label, fields))
        try:
            template = manager.save_template(event_type, label, fields)
        except TemplateValidationError as exc:
            dialog.on_save_failed(str(exc))
        else:
            dialog.on_save_succeeded(template)

    dialog.saveRequested.connect(handle)
    return calls


def test_dialog_lists_templates_and_locks_schema_controlled_controls(qtbot, tmp_path: Path) -> None:
    dialog, manager, path = make_dialog(qtbot, tmp_path)
    assert dialog.template_list.count() == 8
    assert dialog.current_template_type() == "pass"
    assert "Pass (pass)" in dialog.template_list.item(0).text()
    assert "v3" in dialog.template_list.item(0).text()
    assert "Version 3" in dialog.version_text()
    assert dialog.fields_table.rowCount() == 8
    assert dialog.row_for_field("from_coordinates") >= 0
    assert dialog.row_for_field("score") >= 0

    assert dialog.required_checkbox("half").isChecked() is True
    assert dialog.required_checkbox("half").isEnabled() is False
    assert dialog.required_checkbox("team").isChecked() is True
    assert dialog.required_checkbox("team").isEnabled() is False
    assert dialog.required_checkbox("from").isChecked() is True
    assert dialog.required_checkbox("from").isEnabled() is True
    assert dialog.required_checkbox("to").isChecked() is False
    assert dialog.required_checkbox("to").isEnabled() is True

    assert dialog.visible_checkbox("to").isEnabled() is True
    assert dialog.order_spin("to").isEnabled() is True
    assert dialog.source_combo("team").isEnabled() is False
    assert dialog.source_combo("from_coordinates").isEnabled() is True
    assert [dialog.source_combo("from_coordinates").itemText(i) for i in range(2)] == [
        "detection",
        "manual",
    ]
    assert dialog.source_combo("to_coordinates").isEnabled() is True
    assert dialog.default_edit("team").isEnabled() is False
    assert dialog.default_edit("from").isEnabled() is True
    assert dialog.default_edit("to").isEnabled() is True
    assert dialog.auto_fill_checkbox("from_coordinates").isEnabled() is True
    assert dialog.auto_fill_checkbox("from_coordinates").isChecked() is True
    assert dialog.auto_fill_checkbox("to_coordinates").isEnabled() is True
    assert dialog.auto_fill_checkbox("to_coordinates").isChecked() is True
    assert dialog.auto_fill_checkbox("from").isEnabled() is False
    assert manager.get("pass").version == 3


def test_selecting_template_switches_rows(qtbot, tmp_path: Path) -> None:
    dialog, _manager, _path = make_dialog(qtbot, tmp_path)
    assert dialog.select_template("shot") is True
    assert dialog.current_template_type() == "shot"
    assert dialog.fields_table.rowCount() == 16
    assert dialog.row_for_field("score") >= 0
    assert dialog.visible_checkbox("to").isChecked() is False
    assert dialog.visible_checkbox("to").isEnabled() is True
    assert dialog.select_template("missing") is False
    assert dialog.current_template_type() == "shot"


def test_save_changed_template_bumps_version_and_persists(qtbot, tmp_path: Path) -> None:
    dialog, manager, path = make_dialog(qtbot, tmp_path)
    calls = wire_synchronous_save(dialog, manager)
    saved: list[object] = []
    dialog.templateSaved.connect(saved.append)

    dialog.set_label("Passing")
    dialog.set_visible("to", False)
    dialog.set_order("to", 9)
    dialog.set_required("from", False)
    dialog.set_default_text("from", "9")
    dialog.set_source("from_coordinates", "manual")
    dialog.set_auto_fill("from_coordinates", False)
    dialog.set_auto_fill("to_coordinates", True)
    assert dialog.save() is True
    assert len(calls) == 1
    event_type, label, fields = calls[0]
    assert event_type == "pass" and label == "Passing"
    assert len(fields) == 8
    assert dialog.is_saving() is False
    assert dialog.error_text() == ""
    assert "Saved Passing (pass) as version 4." in dialog.status_text()
    assert "Version 4" in dialog.version_text()
    assert "Passing (pass)" in dialog.template_list.item(0).text()
    assert "v4" in dialog.template_list.item(0).text()
    assert len(saved) == 1
    assert saved[0].version == 4

    active = manager.get("pass")
    assert active.version == 4 and active.label == "Passing"
    assert active.field("to").visible is False
    assert active.field("to").order == 9
    assert active.field("from").required is False
    assert active.field("from").default == 9
    assert active.field("from_coordinates").source == "manual"
    assert active.field("from_coordinates").auto_fill_on_select is False
    assert active.field("to_coordinates").auto_fill_on_select is True

    disk = json.loads(path.read_text(encoding="utf-8"))
    pass_raw = next(item for item in disk["templates"] if item["event_type"] == "pass")
    assert pass_raw["version"] == 4
    assert pass_raw["label"] == "Passing"
    assert not path.with_name(path.name + ".tmp").exists()
    shot_raw = next(item for item in disk["templates"] if item["event_type"] == "shot")
    assert shot_raw["version"] == 2


def test_unchanged_save_is_noop_and_keeps_version(qtbot, tmp_path: Path) -> None:
    dialog, manager, path = make_dialog(qtbot, tmp_path)
    calls = wire_synchronous_save(dialog, manager)
    before = path.read_bytes()
    saved: list[object] = []
    dialog.templateSaved.connect(saved.append)
    assert dialog.save() is True
    assert calls == []
    assert dialog.is_saving() is False
    assert "No changes" in dialog.status_text()
    assert "version 3 kept" in dialog.status_text()
    assert manager.get("pass").version == 3
    assert path.read_bytes() == before
    assert len(saved) == 1 and saved[0].version == 3


def test_invalid_default_text_is_reported_locally(qtbot, tmp_path: Path) -> None:
    dialog, manager, _path = make_dialog(qtbot, tmp_path)
    calls = wire_synchronous_save(dialog, manager)
    dialog.set_default_text("from", "abc")
    assert dialog.save() is False
    assert calls == []
    assert dialog.is_saving() is False
    assert "Default for From player number (from)" in dialog.error_text()
    assert "whole number" in dialog.error_text()

    dialog.set_default_text("from", "9")
    assert dialog.save() is True
    assert len(calls) == 1
    assert manager.get("pass").version == 4


def test_duplicate_order_and_schema_weakening_fail_validation_without_disk_change(
    qtbot, tmp_path: Path
) -> None:
    dialog, manager, path = make_dialog(qtbot, tmp_path)
    calls = wire_synchronous_save(dialog, manager)
    before = path.read_bytes()

    dialog.set_order("team", dialog.order_spin("time").value())
    assert dialog.save() is True
    assert len(calls) == 1
    assert dialog.is_saving() is False
    assert "field orders must be unique" in dialog.error_text()
    assert manager.get("pass").version == 3
    assert path.read_bytes() == before

    dialog.set_order("team", 3)
    dialog.required_checkbox("half").setChecked(False)
    assert dialog.save() is True
    assert len(calls) == 2
    assert dialog.is_saving() is False
    assert "cannot weaken requiredness" in dialog.error_text()
    assert manager.get("pass").version == 3
    assert path.read_bytes() == before


def test_score_default_is_rejected_by_template_validator(qtbot, tmp_path: Path) -> None:
    dialog, manager, path = make_dialog(qtbot, tmp_path)
    calls = wire_synchronous_save(dialog, manager)
    before = path.read_bytes()
    dialog.select_template("cross")
    assert dialog.default_edit("score").isEnabled() is True
    dialog.set_default_text("score", "1")
    assert dialog.save() is True
    assert len(calls) == 1
    assert dialog.is_saving() is False
    assert dialog.error_text() != ""
    assert manager.get("cross").version == 2
    assert path.read_bytes() == before


def test_switching_templates_keeps_unsaved_drafts(qtbot, tmp_path: Path) -> None:
    dialog, manager, _path = make_dialog(qtbot, tmp_path)
    calls = wire_synchronous_save(dialog, manager)
    dialog.set_label("Draft Pass")
    dialog.set_visible("to", False)
    assert dialog.select_template("shot") is True
    assert dialog.current_template_type() == "shot"
    assert dialog.label_edit.text() == "Shot"
    assert dialog.select_template("pass") is True
    assert dialog.current_template_type() == "pass"
    assert dialog.label_edit.text() == "Draft Pass"
    assert dialog.visible_checkbox("to").isChecked() is False
    assert "unsaved edits" in dialog.version_text()
    assert dialog.save() is True
    assert len(calls) == 1
    assert manager.get("pass").label == "Draft Pass"
    assert manager.get("pass").version == 4


def test_invalid_draft_blocks_template_switch_and_keeps_editor(qtbot, tmp_path: Path) -> None:
    dialog, _manager, _path = make_dialog(qtbot, tmp_path)
    dialog.set_default_text("from", "not-a-number")
    dialog.select_template("shot")
    assert dialog.current_template_type() == "pass"
    assert dialog.template_list.currentItem().data(Qt.ItemDataRole.UserRole) == "pass"
    assert "Default for From player number (from)" in dialog.error_text()
    assert dialog.row_for_field("time") >= 0

    dialog.set_default_text("from", "")
    dialog._clear_messages()
    dialog.select_template("shot")
    assert dialog.current_template_type() == "shot"


def test_reload_from_disk_refreshes_templates_and_clears_drafts(qtbot, tmp_path: Path) -> None:
    dialog, manager, path = make_dialog(qtbot, tmp_path)
    dialog.set_label("Unsaved Pass")
    raw = json.loads(path.read_text(encoding="utf-8"))
    for template in raw["templates"]:
        if template["event_type"] == "pass":
            template["label"] = "Pass External"
    path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    def reload_handler():
        try:
            manager.reload()
        except TemplateValidationError as exc:
            dialog.on_reload_failed(str(exc))
        else:
            dialog.on_reload_succeeded()

    dialog.reloadRequested.connect(reload_handler)
    dialog.reload_button.click()
    assert dialog.is_saving() is False
    assert dialog.error_text() == ""
    assert "Reloaded event templates from disk." in dialog.status_text()
    assert dialog.label_edit.text() == "Pass External"
    assert "Pass External (pass)" in dialog.template_list.item(0).text()
    assert "unsaved edits" not in dialog.version_text()
    assert manager.get("pass").label == "Pass External"


def test_reload_failure_displays_error_and_keeps_old_template(qtbot, tmp_path: Path) -> None:
    dialog, manager, path = make_dialog(qtbot, tmp_path)
    path.write_text("{broken json", encoding="utf-8")

    def reload_handler():
        try:
            manager.reload()
        except TemplateValidationError as exc:
            dialog.on_reload_failed(str(exc))
        else:
            dialog.on_reload_succeeded()

    dialog.reloadRequested.connect(reload_handler)
    dialog.reload_button.click()
    assert dialog.is_saving() is False
    assert dialog.error_text() != ""
    assert dialog.label_edit.text() == "Pass"
    assert manager.get("pass").version == 3
