from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from app.annotation.event_model import EventRecord
from app.annotation.event_service import EventService
from app.annotation.schema import load_event_schema
from app.annotation.templates import TemplateManager
from app.annotation.validation import validate_event_record
from app.core.paths import CONFIG_DIR
from app.export.csv_export import export_legacy_csv, parse_legacy_csv_file
from app.formation import (
    apply_substitution_swaps,
    display_with_substitutions,
    formation_lineups_with_substitutions,
    load_formation_display,
    render_formation_image,
    substitution_swaps,
)
from app.main_window import MainWindow
from tests.test_event_editor import frame_context, make_editor, set_combo, set_text
from tests.test_main_window_events import (
    fill_pass,
    open_project,
    wait_for_saved_event,
    wait_idle,
)

CONFIG = {
    "team_names": {"1": "Alpha", "2": "Beta"},
    "formation": {
        "1": {"30": "GK", "28": "LCB", "99": "RCB", "66": "ST"},
        "2": {"1": "GK", "79": "ST"},
    },
    "language": 2,
}


def sub_event(
    *,
    half: int = 1,
    time_ms: int = 1000,
    team: int = 1,
    player_out: int | str | None = 66,
    player_in: int | str | None = 88,
    event_id: int | None = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        event_type="substitution",
        half=half,
        match_time_ms=time_ms,
        team=team,
        from_player=player_out,
        to_player=player_in,
        id=event_id,
    )


def write_config(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def write_png(path: Path, color: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = QImage(120, 180, QImage.Format.Format_ARGB32)
    image.fill(QColor(color))
    assert image.save(str(path))
    return path


def image_bytes(image: QImage) -> bytes:
    converted = image.convertToFormat(QImage.Format.Format_ARGB32)
    return bytes(converted.constBits())


def test_substitution_schema_template_and_validation() -> None:
    schema = load_event_schema()
    templates = TemplateManager(schema, CONFIG_DIR / "event_templates.json")
    template = templates.get("substitution")
    assert [field.name for field in template.visible_fields()] == [
        "half",
        "time",
        "team",
        "from",
        "to",
    ]
    assert [field.name for field in template.fields if field.required] == [
        "half",
        "time",
        "team",
        "from",
        "to",
    ]
    record = EventRecord(
        half=1,
        match_time_ms=0,
        event_type="substitution",
        team=1,
        from_player=66,
        to_player=88,
    )
    assert validate_event_record(record, schema, template) == []

    missing = EventRecord(half=1, match_time_ms=0, event_type="substitution", team=1)
    issues = validate_event_record(missing, schema, template)
    assert {(issue.field, issue.message) for issue in issues} == {
        ("from", "is required"),
        ("to", "is required"),
    }

    invalid = record.set_values(
        {
            "from_x": 1.5,
            "from_y": 2.0,
            "to_x": 3.0,
            "to_y": 4.0,
            "score": 1,
        }
    )
    issues = validate_event_record(invalid, schema, template)
    assert any(
        issue.field == "from_coordinates"
        and issue.message == "does not apply to substitution events"
        for issue in issues
    )
    assert any(
        issue.field == "to_coordinates" and issue.message == "does not apply to substitution events"
        for issue in issues
    )
    assert any(
        issue.field == "score" and "only applies to pass" in issue.message for issue in issues
    )


def test_substitution_csv_export_import_roundtrip(tmp_path: Path) -> None:
    schema = load_event_schema()
    templates = TemplateManager(schema, CONFIG_DIR / "event_templates.json")
    record = EventRecord(
        half=1,
        match_time_ms=0,
        event_type="substitution",
        team=1,
        from_player=66,
        to_player=88,
    )
    output = tmp_path / "substitution.csv"
    assert export_legacy_csv(output, [record], schema) == 1
    lines = output.read_bytes().split(b"\r\n")
    assert lines[0] == b"half,frame,time,team,from,from_x,from_y,to ,to_x,to_y,event,score"
    assert lines[1] == b"1,,0,1,66,,,88,,,substitution,"
    imported = parse_legacy_csv_file(output, schema, templates.maybe_get)
    assert len(imported) == 1
    assert imported[0].event_type == "substitution"
    assert imported[0].team == 1
    assert imported[0].from_player == 66
    assert imported[0].to_player == 88
    assert imported[0].score is None
    assert imported[0].from_x is None and imported[0].to_y is None


def test_substitution_editor_labels_validation_and_post_save_reset(qtbot) -> None:
    editor = make_editor(qtbot)
    context = frame_context(half=1, match_time_ms=30_000, elapsed_ms=30_000, frame_index=900)
    editor.start_new_event(context=context)
    assert editor.current_record().score == 1
    combo = editor.event_type_combo
    combo.setCurrentIndex(combo.findData("substitution"))
    assert editor.current_event_type() == "substitution"
    assert editor.field_names_visible() == ["half", "frame", "time", "team", "from", "to"]
    assert editor.current_record().score is None
    assert editor.field_label_widget("from").text() == "Player out"
    assert editor.field_label_widget("to").text() == "Player in"
    assert editor.coordinate_widget("from_coordinates") is None

    set_combo(editor, "team", 1)
    set_text(editor, "from", "66")
    issues = editor.validate_draft()
    assert any(issue.field == "to" and issue.message == "is required" for issue in issues)
    errors = editor.validation_errors()
    assert "to: is required" in errors
    set_text(editor, "to", "88")
    assert editor.validate_draft() == []

    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)
    editor.save_button.click()
    assert len(saved) == 1
    assert saved[0].event_type == "substitution"
    assert saved[0].from_player == 66 and saved[0].to_player == 88
    previous = saved[0].with_metadata(id=3, record_version=1)
    editor.prepare_next_event_after_save(previous, context=context)
    assert editor.mode == "new"
    assert editor.current_event_type() == "pass"
    record = editor.current_record()
    assert record.team == 1
    assert record.from_player is None
    assert record.to_player is None
    assert record.score == 1
    assert editor.field_widget("from").text() == ""
    assert editor.field_widget("to").text() == ""
    assert editor.field_label_widget("from").text() == "From player number"
    assert editor.field_label_widget("to").text() == "To player number"
    assert record.half == 1 and record.match_time_ms is None
    assert record.frame_index is None
    assert editor.field_widget("time").text() == ""
    assert editor.field_widget("frame").text() == ""


def test_fill_player_number_fills_from_then_to_and_marks_manual(qtbot) -> None:
    editor = make_editor(qtbot)
    context = frame_context(half=1, match_time_ms=30_000, elapsed_ms=30_000, frame_index=900)
    editor.start_new_event(context=context)
    combo = editor.event_type_combo
    combo.setCurrentIndex(combo.findData("substitution"))
    statuses: list[str] = []
    editor.statusMessage.connect(statuses.append)

    assert editor.fill_player_number("66", team_id="1") is True
    record = editor.current_record()
    assert record.from_player == 66 and record.to_player is None
    assert editor.field_widget("from").text() == "66"
    assert editor.field_widget("to").text() == ""
    assert "manual" in editor.badge_text("from")
    assert "Player out set to 66 from Team 1 formation." in statuses[-1]
    assert "Next click fills Player in." in statuses[-1]
    assert editor.field_error_text("team") == ""

    assert editor.fill_player_number("88", team_id="1") is True
    record = editor.current_record()
    assert record.from_player == 66 and record.to_player == 88
    assert editor.field_widget("to").text() == "88"
    assert "manual" in editor.badge_text("to")
    assert "Player in set to 88 from Team 1 formation." in statuses[-1]
    assert "Next click fills Player out." in statuses[-1]
    assert editor.field_error_text("team") == ""

    assert editor.fill_player_number("91", team_id="1") is True
    record = editor.current_record()
    assert record.from_player == 91 and record.to_player == 88
    assert editor.field_widget("from").text() == "91"
    assert editor.field_error_text("team") == ""

    set_text(editor, "from", "10")
    assert editor.fill_player_number("77", team_id="2") is True
    record = editor.current_record()
    assert record.from_player == 10 and record.to_player == 77
    assert editor.field_widget("to").text() == "77"


def test_fill_player_number_from_formation_must_match_selected_team(qtbot) -> None:
    editor = make_editor(qtbot)
    context = frame_context(half=1, match_time_ms=30_000, elapsed_ms=30_000, frame_index=900)
    editor.start_new_event(context=context)
    combo = editor.event_type_combo
    combo.setCurrentIndex(combo.findData("substitution"))
    statuses: list[str] = []
    editor.statusMessage.connect(statuses.append)

    assert editor.fill_player_number("1", team_id="2") is True
    assert editor.current_record().from_player == 1
    assert "no Team is selected" in statuses[-1]
    issues = editor.validate_draft()
    assert any(
        issue.field == "from"
        and issue.message == "1 was chosen from Team 2 formation, but no Team is selected"
        for issue in issues
    )

    set_combo(editor, "team", 1)
    issues = editor.validate_draft()
    assert any(
        issue.field == "from"
        and issue.message == "1 was chosen from Team 2 formation, but Team 1 is selected"
        for issue in issues
    )

    assert editor.fill_player_number("2", team_id="2") is True
    assert editor.current_record().to_player == 2
    assert "does not match selected Team 1" in statuses[-1]

    set_combo(editor, "team", 2)
    issues = editor.validate_draft()
    assert not any("Team 2 formation" in issue.message for issue in issues)

    set_combo(editor, "team", 1)
    assert any("Team 2 formation" in issue.message for issue in editor.validate_draft())
    set_text(editor, "from", "5")
    issues = editor.validate_draft()
    assert not any(
        issue.field == "from" and "Team 2 formation" in issue.message for issue in issues
    )
    assert any(issue.field == "to" and "Team 2 formation" in issue.message for issue in issues)


def test_substitution_swaps_respect_half_time_team_and_order() -> None:
    events = [
        sub_event(time_ms=1000, team=1, player_out=66, player_in=88, event_id=1),
        sub_event(time_ms=1000, team=1, player_out=88, player_in=91, event_id=2),
        sub_event(time_ms=500, team=2, player_out=79, player_in=90, event_id=3),
        sub_event(
            half=2,
            time_ms=2_700_000,
            team=1,
            player_out=91,
            player_in=92,
            event_id=4,
        ),
        SimpleNamespace(event_type="pass", half=1, match_time_ms=100, team=1),
        sub_event(time_ms=100, team=1, player_out=None, player_in=93, event_id=5),
        sub_event(half=3, time_ms=100, team=1, player_out=1, player_in=2, event_id=6),
    ]
    assert substitution_swaps(events, 1, 499) == {}
    assert substitution_swaps(events, 1, 1000) == {
        "1": [("66", "88"), ("88", "91")],
        "2": [("79", "90")],
    }
    assert substitution_swaps(events, 2, 2_699_999) == {
        "1": [("66", "88"), ("88", "91")],
        "2": [("79", "90")],
    }
    assert substitution_swaps(events, 2, 2_700_000) == {
        "1": [("66", "88"), ("88", "91"), ("91", "92")],
        "2": [("79", "90")],
    }


def test_apply_substitution_swaps_replaces_numbers_preserving_roles_and_order() -> None:
    roles = {"30": "GK", "28": "LCB", "99": "RCB", "66": "ST"}
    updated, changed = apply_substitution_swaps(roles, [("66", "88")])
    assert changed is True
    assert list(updated.items()) == [
        ("30", "GK"),
        ("28", "LCB"),
        ("99", "RCB"),
        ("88", "ST"),
    ]
    chained, changed = apply_substitution_swaps(roles, [("66", "88"), ("88", "91")])
    assert changed is True
    assert list(chained.items()) == [
        ("30", "GK"),
        ("28", "LCB"),
        ("99", "RCB"),
        ("91", "ST"),
    ]
    unchanged, changed = apply_substitution_swaps(roles, [("66", "66"), ("10", "11")])
    assert changed is False
    assert unchanged == roles
    replaced, changed = apply_substitution_swaps(
        {"30": "GK", "88": "CM", "66": "ST"}, [("66", "88")]
    )
    assert changed is True
    assert replaced == {"30": "GK", "88": "ST"}
    empty, changed = apply_substitution_swaps({}, [("66", "88")])
    assert empty == {} and changed is False


def test_display_with_substitutions_rerenders_swapped_teams(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    project_root = tmp_path / "project"
    write_config(project_root / "data" / "config.json", CONFIG)
    png_path = write_png(
        project_root / "output" / "report" / "figs" / "formation_team1.png", "#123456"
    )
    base = load_formation_display(project_root)
    first_base, second_base = base.teams
    assert first_base.source == "png"
    assert first_base.image_path == str(png_path)
    assert first_base.language == 2
    assert second_base.source == "rendered"
    base_first_bytes = image_bytes(first_base.image)
    rendered_calls: list[tuple[str, dict[str, str], int]] = []
    original_render = render_formation_image

    def recording_render(team_id, title, roles, language=1):
        rendered_calls.append((team_id, dict(roles), language))
        return original_render(team_id, title, roles, language=language)

    monkeypatch.setattr("app.formation.render_formation_image", recording_render)

    events = [
        sub_event(time_ms=1000, team=1, player_out=66, player_in=88, event_id=1),
        sub_event(time_ms=1000, team=2, player_out=79, player_in=90, event_id=2),
    ]
    assert display_with_substitutions(base, [], 1, 1000) is base
    assert display_with_substitutions(base, events, 1, 999) is base
    assert display_with_substitutions(base, events, 1, 1000) is not base
    rendered_calls.clear()

    updated = display_with_substitutions(base, events, 1, 1000)
    first, second = updated.teams
    assert updated.project_root == base.project_root
    assert updated.config_path == base.config_path
    assert updated.message == base.message
    assert first.source == "rendered"
    assert first.image_path is None
    assert first.title == "Alpha"
    assert first.message == "Substitutions: 66 → 88"
    assert first.roles == first_base.roles
    assert first.effective_roles == (
        ("30", "GK"),
        ("28", "LCB"),
        ("99", "RCB"),
        ("88", "ST"),
    )
    assert first_base.effective_roles == ()
    assert first.language == 2
    assert image_bytes(first.image) != base_first_bytes
    assert second.source == "rendered"
    assert second.message == "Substitutions: 79 → 90"
    assert second.roles == second_base.roles
    assert second.effective_roles == (("1", "GK"), ("90", "ST"))
    assert second.language == 2
    assert rendered_calls == [
        ("1", {"30": "GK", "28": "LCB", "99": "RCB", "88": "ST"}, 2),
        ("2", {"1": "GK", "90": "ST"}, 2),
    ]

    rendered_calls.clear()
    chained = display_with_substitutions(
        base,
        [*events, sub_event(time_ms=2000, team=1, player_out=88, player_in=91, event_id=3)],
        1,
        2000,
    )
    assert chained.teams[0].message == "Substitutions: 66 → 88, 88 → 91"
    assert rendered_calls == [
        ("1", {"30": "GK", "28": "LCB", "99": "RCB", "91": "ST"}, 2),
        ("2", {"1": "GK", "90": "ST"}, 2),
    ]

    half_two = display_with_substitutions(
        base,
        [*events, sub_event(half=2, time_ms=2_700_000, team=1, player_out=88, player_in=91)],
        1,
        2_700_000,
    )
    assert half_two.teams[0].message == "Substitutions: 66 → 88"

    unknown = display_with_substitutions(
        base,
        [sub_event(time_ms=1000, team=1, player_out=10, player_in=11)],
        1,
        1000,
    )
    assert unknown.teams[0] is first_base
    assert unknown.teams[1] is second_base

    isolated = tmp_path / "isolated"
    isolated.mkdir()
    empty_display = load_formation_display(isolated)
    unchanged = display_with_substitutions(empty_display, events, 1, 1000)
    assert unchanged.teams[0].source == "empty"
    assert unchanged.teams[0].image is None


def test_main_window_formation_applies_substitution_number_swaps(qtbot, tmp_path: Path) -> None:
    templates_path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", templates_path)
    project_root = tmp_path / "match"
    write_config(project_root / "data" / "config.json", CONFIG)
    write_png(project_root / "output" / "report" / "figs" / "formation_team1.png", "#123456")
    write_png(project_root / "output" / "report" / "figs" / "formation_team2.png", "#654321")
    db_path = project_root / "match.sqlite"
    service = EventService.open(db_path, project_name="Match")
    service.create_event(
        EventRecord(
            half=1,
            match_time_ms=1000,
            event_type="substitution",
            team=1,
            from_player=66,
            to_player=88,
        )
    )
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        wait_idle(
            qtbot,
            window,
            lambda: (
                window.formation_panel.display is not None
                and window.formation_panel.team1_card.source == "png"
                and window.formation_panel.team2_card.source == "png"
            ),
        )
        panel = window.formation_panel
        first, second = panel.cards
        second_base_roles = panel.display.teams[1].roles
        assert first.source == "png"
        assert first.image_path is not None
        assert first.message == ""
        assert second.source == "png"
        assert second.image_path is not None
        assert second.message == ""
        assert "Substitutions:" not in panel.toolTip()

        window.set_anchor_ms(1000)
        QApplication.processEvents()
        assert panel.display is not None
        assert first.source == "rendered"
        assert first.image_path is None
        assert first.message == "Substitutions: 66 → 88"
        assert second.source == "rendered"
        assert second.image_path is None
        assert second.message == ""
        assert panel.display.teams[1].roles == second_base_roles
        assert panel.display.teams[1].effective_roles == second_base_roles
        assert "Alpha: Substitutions: 66 → 88" in panel.toolTip()
        assert panel.display.teams[0].language == 2
        assert panel.display.teams[0].effective_roles == (
            ("30", "GK"),
            ("28", "LCB"),
            ("99", "RCB"),
            ("88", "ST"),
        )
        incoming_point = first.player_label_point("88")
        assert incoming_point is not None
        assert first.player_at_label_pos(incoming_point) == "88"
        assert first.player_label_point("66") is None

        window.set_anchor_ms(0)
        QApplication.processEvents()
        assert first.source == "png"
        assert first.message == ""
        assert second.source == "png"
        assert second.message == ""
    finally:
        window.close()
        QApplication.processEvents()


def test_display_with_substitutions_renders_all_teams_when_one_team_swaps(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    project_root = tmp_path / "project"
    write_config(project_root / "data" / "config.json", CONFIG)
    write_png(project_root / "output" / "report" / "figs" / "formation_team1.png", "#123456")
    write_png(project_root / "output" / "report" / "figs" / "formation_team2.png", "#654321")
    base = load_formation_display(project_root)
    assert [team.source for team in base.teams] == ["png", "png"]
    base_second = base.teams[1]
    rendered_calls: list[tuple[str, dict[str, str], int]] = []
    original_render = render_formation_image

    def recording_render(team_id, title, roles, language=1):
        rendered_calls.append((team_id, dict(roles), language))
        return original_render(team_id, title, roles, language=language)

    monkeypatch.setattr("app.formation.render_formation_image", recording_render)
    events = [sub_event(time_ms=1000, team=1, player_out=66, player_in=88, event_id=1)]
    updated = display_with_substitutions(base, events, 1, 1000)
    first, second = updated.teams
    assert first.source == "rendered"
    assert first.message == "Substitutions: 66 → 88"
    assert second.source == "rendered"
    assert second.image_path is None
    assert second.message == ""
    assert second.roles == base_second.roles
    assert second.effective_roles == base_second.roles
    assert second.language == 2
    assert rendered_calls == [
        ("1", {"30": "GK", "28": "LCB", "99": "RCB", "88": "ST"}, 2),
        ("2", {"1": "GK", "79": "ST"}, 2),
    ]


def test_display_with_substitutions_uses_config_starters_without_writing_config(
    qapp, tmp_path: Path
) -> None:
    project_root = tmp_path / "project"
    config_path = write_config(project_root / "data" / "config.json", CONFIG)
    original_text = config_path.read_text(encoding="utf-8")
    display = load_formation_display(project_root)
    first = sub_event(time_ms=1000, team=1, player_out=66, player_in=88, event_id=1)
    second = sub_event(time_ms=2000, team=1, player_out=88, player_in=91, event_id=2)

    before = display_with_substitutions(display, [first, second], 1, 500)
    assert before is display
    after = display_with_substitutions(display, [first, second], 1, 1500)
    first_after = after.teams[0]
    assert first_after.source == "rendered"
    assert first_after.effective_roles == (
        ("30", "GK"),
        ("28", "LCB"),
        ("99", "RCB"),
        ("88", "ST"),
    )
    assert first_after.roles == display.teams[0].roles
    assert first_after.message == "Substitutions: 66 → 88"
    chained = display_with_substitutions(display, [first, second], 1, 2500)
    assert chained.teams[0].effective_roles[-1] == ("91", "ST")
    assert config_path.read_text(encoding="utf-8") == original_text

    lineups = formation_lineups_with_substitutions(display, [first, second])
    assert lineups["1"] == {"30", "28", "99", "66", "88", "91"}
    assert lineups["2"] == {"1", "79"}


def test_substitution_editor_checks_only_outgoing_number_on_new_draft(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.set_team_lineups({"1": {"30", "66"}, "2": {"1"}})
    editor.start_new_event(context=frame_context())
    combo = editor.event_type_combo
    combo.setCurrentIndex(combo.findData("substitution"))
    set_combo(editor, "team", 1)
    set_text(editor, "from", "66")
    set_text(editor, "to", "88")
    assert editor.validate_draft() == []

    set_text(editor, "from", "10")
    issues = editor.validate_draft()
    assert [(issue.field, issue.message) for issue in issues] == [
        ("from", "10 is not in the Team 1 config lineup")
    ]
    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)
    editor.save_button.click()
    assert saved == []


def test_main_window_substitution_displays_without_modifying_config_and_reverts_on_delete_undo(
    qtbot, tmp_path: Path
) -> None:
    templates_path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", templates_path)
    project_root = tmp_path / "match"
    config_path = write_config(project_root / "data" / "config.json", CONFIG)
    original_config_text = config_path.read_text(encoding="utf-8")
    write_png(project_root / "output" / "report" / "figs" / "formation_team1.png", "#123456")
    db_path = project_root / "match.sqlite"
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        open_project(qtbot, window, db_path, "Sync")
        wait_idle(
            qtbot,
            window,
            lambda: (
                window.formation_panel.display is not None
                and window.formation_panel.team1_card.source == "png"
            ),
        )
        editor = window.event_editor
        window.new_event_action.trigger()
        combo = editor.event_type_combo
        combo.setCurrentIndex(combo.findData("substitution"))
        set_combo(editor, "half", 1)
        set_combo(editor, "team", 1)
        set_text(editor, "time", "00:01")
        set_text(editor, "from", "66")
        set_text(editor, "to", "88")
        editor.save_button.click()
        wait_for_saved_event(qtbot, window, 1, expect_count=1)
        assert config_path.read_text(encoding="utf-8") == original_config_text
        panel = window.formation_panel
        assert panel.display is not None
        first_before = panel.display.teams[0]
        assert first_before.source == "png"
        assert dict(first_before.roles)["66"] == "ST"
        assert "88" not in dict(first_before.roles)
        assert first_before.message == ""
        window.set_anchor_ms(1000)
        QApplication.processEvents()
        first_after = panel.display.teams[0]
        assert first_after.source == "rendered"
        assert first_after.image_path is None
        assert first_after.message == "Substitutions: 66 → 88"
        assert first_after.effective_roles == (
            ("30", "GK"),
            ("28", "LCB"),
            ("99", "RCB"),
            ("88", "ST"),
        )
        assert dict(first_after.roles)["66"] == "ST"
        assert "88" not in dict(first_after.roles)

        editor = window.event_editor
        window.new_event_action.trigger()
        fill_pass(editor, team=1, from_player="66", score=0)
        editor.save_button.click()
        wait_for_saved_event(qtbot, window, 2, expect_count=2)
        window.new_event_action.trigger()
        fill_pass(editor, team=1, from_player="88", score=0)
        assert editor.validate_draft() == []

        window.new_event_action.trigger()
        editor = window.event_editor
        combo = editor.event_type_combo
        combo.setCurrentIndex(combo.findData("substitution"))
        set_combo(editor, "half", 1)
        set_combo(editor, "team", 1)
        set_text(editor, "time", "00:30")
        set_text(editor, "from", "88")
        set_text(editor, "to", "91")
        editor.save_button.click()
        wait_for_saved_event(qtbot, window, 3, expect_count=3)
        assert config_path.read_text(encoding="utf-8") == original_config_text

        window._on_event_selected(1)
        QApplication.processEvents()
        editor = window.event_editor
        assert editor.mode == "edit"
        set_text(editor, "time", "00:05")
        editor.save_button.click()
        wait_for_saved_event(qtbot, window, 1, expect_count=3)
        assert window.event_service.get_event(1).match_time_ms == 5000
        assert config_path.read_text(encoding="utf-8") == original_config_text

        window._on_event_selected(3)
        QApplication.processEvents()
        window.confirm_delete = False
        window.delete_event_action.trigger()
        wait_idle(qtbot, window, lambda: window.event_service.event_count() == 2)
        assert config_path.read_text(encoding="utf-8") == original_config_text

        window.new_event_action.trigger()
        fill_pass(editor, team=1, from_player="88", score=0)
        assert editor.validate_draft() == []

        window.undo_action.trigger()
        wait_idle(qtbot, window, lambda: window.event_service.event_count() == 3)
        assert config_path.read_text(encoding="utf-8") == original_config_text
    finally:
        window.close()
        QApplication.processEvents()
