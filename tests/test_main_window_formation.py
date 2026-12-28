from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.core.paths import CONFIG_DIR
from app.formation import (
    FORMATION_IMAGE_HEIGHT,
    FORMATION_IMAGE_WIDTH,
    MARKER_RADIUS,
    load_formation_display,
)
from app.main_window import MainWindow
from app.ui.formation_panel import (
    FORMATION_CARD_ASPECT_RATIO,
    FORMATION_CARD_MIN_HEIGHT,
    FORMATION_PANEL_MIN_HEIGHT,
    FORMATION_SOURCE_CROPS,
    FormationCard,
)
from tests.test_main_window_events import (
    fill_pass,
    open_project,
    set_combo,
    wait_for_saved_event,
    wait_idle,
)

CONFIG = {
    "team_names": {"1": "Alpha", "2": "Beta"},
    "formation": {
        "1": {"30": "GK", "66": "ST"},
        "2": {"1": "GK", "7": "CM", "11": "CM", "79": "ST"},
    },
    "language": 1,
}


@pytest.fixture
def templates_path(tmp_path: Path) -> Path:
    path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", path)
    return path


@pytest.fixture
def app_window(qtbot, templates_path: Path):
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    QApplication.processEvents()
    yield window
    window.close()
    QApplication.processEvents()


def write_config(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def write_png(
    path: Path,
    color: str,
    *,
    width: int = 120,
    height: int = 180,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(QColor(color))
    assert image.save(str(path))
    return path


def test_formation_panel_sits_at_top_of_right_column_and_toggles_with_editor(
    qtbot, app_window: MainWindow
) -> None:
    window = app_window
    panel = window.formation_panel
    navigation = window.navigation_panel
    editor = window.event_editor
    QApplication.processEvents()
    assert panel.isVisible() is True
    assert panel.height() >= FORMATION_PANEL_MIN_HEIGHT
    assert panel.team1_card.height() >= FORMATION_CARD_MIN_HEIGHT
    assert panel.team2_card.height() >= FORMATION_CARD_MIN_HEIGHT
    assert panel.height() > FORMATION_PANEL_MIN_HEIGHT
    assert panel.team1_card.height() > FORMATION_CARD_MIN_HEIGHT
    before_height = panel.height()
    editor_height = editor.height()
    window.resize(1400, 1050)
    QApplication.processEvents()
    assert panel.height() > before_height
    assert editor.height() <= 440
    assert panel.height() + editor.height() + navigation.height() <= window.right_panel.height()
    assert editor_height <= 440
    window.resize(1400, 900)
    QApplication.processEvents()
    assert panel.geometry().top() <= editor.geometry().top()
    assert panel.geometry().bottom() <= editor.geometry().top()
    assert panel.geometry().left() == editor.geometry().left()
    assert navigation.geometry().top() >= editor.geometry().bottom() - 1
    first, second = panel.cards
    assert first.geometry().left() < second.geometry().left()
    assert first.geometry().right() < second.geometry().left()
    assert first.geometry().top() == second.geometry().top()
    assert first.source == "empty"
    assert second.source == "empty"
    assert "No project open" in first.image_label.text()

    window.editor_toggle_action.setChecked(False)
    QApplication.processEvents()
    assert panel.isVisible() is False
    window.editor_toggle_action.setChecked(True)
    QApplication.processEvents()
    assert panel.isVisible() is True


def test_formation_panel_right_column_widens_for_source_aspect_ratio(
    qtbot, app_window: MainWindow
) -> None:
    window = app_window
    window.resize(1400, 900)
    QApplication.processEvents()
    window._fit_video_column_to_canvas()
    QApplication.processEvents()
    panel = window.formation_panel
    first, second = panel.cards
    assert first.height() > 0
    assert first.width() == pytest.approx(first.height() * FORMATION_CARD_ASPECT_RATIO, abs=2)
    assert first.width() == pytest.approx(second.width(), abs=1)
    assert window.main_splitter.sizes()[1] == pytest.approx(panel.preferred_aspect_width(), abs=1)


def test_formation_panel_loads_generated_pngs_and_switches_projects(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    first_root = tmp_path / "match" / "output"
    first_root.mkdir(parents=True)
    config_path = write_config(tmp_path / "match" / "data" / "config.json", CONFIG)
    first_png = write_png(
        first_root / "output" / "report" / "figs" / "formation_team1.png", "#aa1122"
    )
    second_png = write_png(
        first_root / "output" / "report" / "figs" / "formation_team2.png", "#1122aa"
    )
    open_project(qtbot, window, first_root / "match.sqlite", "First")
    wait_idle(qtbot, window)
    panel = window.formation_panel
    assert panel.display is not None
    assert panel.display.config_path == str(config_path)
    first, second = panel.cards
    assert first.source == "png"
    assert second.source == "png"
    assert first.image_path == str(first_png)
    assert second.image_path == str(second_png)
    assert first.has_image is True
    assert second.has_image is True
    assert first.team_title == "Alpha"
    assert second.team_title == "Beta"
    assert panel.height() >= FORMATION_PANEL_MIN_HEIGHT

    other_root = tmp_path / "other"
    other_root.mkdir()
    open_project(qtbot, window, other_root / "match.sqlite", "Other")
    wait_idle(qtbot, window)
    assert panel.display is not None
    assert panel.display.config_path is None
    first, second = panel.cards
    assert first.source == "empty"
    assert second.source == "empty"
    assert first.has_image is False
    assert second.has_image is False
    assert panel.height() >= FORMATION_PANEL_MIN_HEIGHT


def test_formation_panel_renders_config_when_pngs_are_missing(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    project_root = tmp_path / "project"
    write_config(project_root / "data" / "config.json", CONFIG)
    open_project(qtbot, window, project_root / "match.sqlite", "Rendered")
    wait_idle(qtbot, window)
    first, second = window.formation_panel.cards
    assert first.source == "rendered"
    assert second.source == "rendered"
    assert first.has_image is True
    assert second.has_image is True
    assert first.team_title == "Alpha"
    assert second.team_title == "Beta"
    assert "rendered from config" in window.formation_panel.toolTip()


def test_formation_cards_crop_white_border_and_fill_card_windows(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    project_root = tmp_path / "fill_cards"
    write_config(project_root / "data" / "config.json", CONFIG)
    generated_path = project_root / "output" / "report" / "figs" / "formation_team1.png"
    generated_path.parent.mkdir(parents=True, exist_ok=True)
    generated = QImage(FORMATION_IMAGE_WIDTH, FORMATION_IMAGE_HEIGHT, QImage.Format.Format_RGB32)
    generated.fill(QColor("#ffffff"))
    painter = QPainter(generated)
    painter.fillRect(34, 34, 531, 820, QColor("#1b8d4f"))
    painter.end()
    assert generated.save(str(generated_path))
    open_project(qtbot, window, project_root / "match.sqlite", "Fill Cards")
    wait_idle(qtbot, window)
    window.resize(1500, 1000)
    QApplication.processEvents()
    generated_card = window.formation_panel.team1_card
    rendered_card = window.formation_panel.team2_card
    assert generated_card.source == "png"
    assert rendered_card.source == "rendered"
    assert generated_card._source_crop == FORMATION_SOURCE_CROPS["png"]
    assert rendered_card._source_crop == FORMATION_SOURCE_CROPS["rendered"]
    for card in (generated_card, rendered_card):
        assert card.image_label.geometry() == card.contentsRect()
        assert card._scaled_pixmap is not None
        assert card._scaled_pixmap.width() == card.image_label.width()
        assert card._scaled_pixmap.height() == card.image_label.height()
    top_left = generated_card._scaled_pixmap.toImage().pixelColor(0, 0)
    assert top_left.name() != "#ffffff"
    assert top_left.green() > top_left.red()
    point = generated_card.player_label_point("66")
    assert point is not None
    assert generated_card.player_at_label_pos(point) == "66"


def test_formation_card_stretches_full_pitch_without_vertical_crop(qtbot, tmp_path: Path) -> None:
    project_root = tmp_path / "stretch_card"
    write_config(project_root / "data" / "config.json", CONFIG)
    team = load_formation_display(project_root).teams[0]
    card = FormationCard("1")
    qtbot.addWidget(card)
    card.resize(520, 232)
    card.show()
    QApplication.processEvents()
    card.set_display(team)
    QApplication.processEvents()
    card.resize(520, 232)
    QApplication.processEvents()
    assert card.source == "rendered"
    assert card._scaled_pixmap is not None
    assert card._scaled_pixmap.width() == card.image_label.width()
    assert card._scaled_pixmap.height() == card.image_label.height()
    crop_x, crop_y, crop_width, crop_height = FORMATION_SOURCE_CROPS["rendered"]
    top_left = card._source_point_for_position(QPoint(0, 0))
    assert top_left is not None
    assert top_left.x() == pytest.approx(crop_x, abs=1.0)
    assert top_left.y() == pytest.approx(crop_y, abs=1.0)
    bottom_right = card._source_point_for_position(
        QPoint(card.image_label.width() - 1, card.image_label.height() - 1)
    )
    assert bottom_right is not None
    assert bottom_right.x() == pytest.approx(crop_x + crop_width, abs=4.0)
    assert bottom_right.y() == pytest.approx(crop_y + crop_height, abs=4.0)
    keeper = card.player_label_point("30")
    assert keeper is not None
    vertical_radius = MARKER_RADIUS * card.image_label.height() / crop_height
    assert keeper.y() - vertical_radius >= -1.0
    assert keeper.y() + vertical_radius <= card.image_label.height() + 1.0


def test_formation_cards_swap_sides_by_half(qtbot, app_window: MainWindow) -> None:
    window = app_window
    panel = window.formation_panel
    QApplication.processEvents()
    assert panel.half == 1
    assert panel.visible_cards == (panel.team1_card, panel.team2_card)
    assert panel.team1_card.geometry().left() < panel.team2_card.geometry().left()

    window.half_combo.setCurrentIndex(1)
    QApplication.processEvents()
    assert panel.half == 2
    assert panel.visible_cards == (panel.team2_card, panel.team1_card)
    assert panel.team2_card.geometry().left() < panel.team1_card.geometry().left()

    window.half_combo.setCurrentIndex(0)
    QApplication.processEvents()
    assert panel.half == 1
    assert panel.visible_cards == (panel.team1_card, panel.team2_card)
    assert panel.team1_card.geometry().left() < panel.team2_card.geometry().left()


def test_anchor_label_and_entry_explain_anchor_definition(qtbot, app_window: MainWindow) -> None:
    window = app_window
    tooltip = window.anchor_edit.toolTip()
    assert window.anchor_label.toolTip() == tooltip
    assert "match clock" in tooltip.lower()
    assert "video time 00:00" in tooltip
    assert "MM:SS" in tooltip
    assert "00:00" in tooltip and "45:00" in tooltip
    assert "-00:11" in tooltip


def test_formation_load_failure_shows_non_blocking_placeholders(
    qtbot, app_window: MainWindow, tmp_path: Path, monkeypatch
) -> None:
    window = app_window

    def failing_loader(_root):
        raise RuntimeError("boom")

    monkeypatch.setattr("app.main_window.load_formation_display", failing_loader)
    open_project(qtbot, window, tmp_path / "failure.sqlite", "Failure")
    wait_idle(qtbot, window)
    first, second = window.formation_panel.cards
    assert first.source == "empty"
    assert second.source == "empty"
    assert "Formation load failed: boom" in first.image_label.text()
    assert "Formation load failed: boom" in second.image_label.text()
    assert "Formation load failed: boom" in window.statusBar().currentMessage()
    assert window.formation_panel.height() >= FORMATION_PANEL_MIN_HEIGHT


def test_editor_team_selection_highlights_matching_formation_card_border(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    project_root = tmp_path / "team_highlight"
    write_config(project_root / "data" / "config.json", CONFIG)
    open_project(qtbot, window, project_root / "match.sqlite", "Team Highlight")
    wait_idle(qtbot, window)
    panel = window.formation_panel
    editor = window.event_editor
    team1 = panel.team1_card
    team2 = panel.team2_card
    assert panel.selected_team is None
    assert team1.is_selected is False and team2.is_selected is False
    assert team1.image_label.highlight_color is None
    assert team2.image_label.highlight_color is None

    set_combo(editor, "team", 1)
    QApplication.processEvents()
    assert panel.selected_team == "1"
    assert team1.is_selected is True and team2.is_selected is False
    assert team1.image_label.highlight_color is not None
    assert team1.image_label.highlight_color.name() == "#fb9d5c"
    assert team2.image_label.highlight_color is None
    QApplication.processEvents()
    image = team1.image_label.grab().toImage()
    border = image.pixelColor(1, image.height() // 2)
    assert border.red() > border.green() + 50 and border.green() > border.blue() + 30
    assert border.blue() < 120

    set_combo(editor, "team", 2)
    QApplication.processEvents()
    assert panel.selected_team == "2"
    assert team1.is_selected is False and team2.is_selected is True
    assert team2.image_label.highlight_color is not None
    assert team2.image_label.highlight_color.name() == "#fb9d5c"
    assert team1.image_label.highlight_color is None

    team_index = editor.field_widget("team").findData(None)
    assert team_index >= 0
    editor.field_widget("team").setCurrentIndex(team_index)
    QApplication.processEvents()
    assert panel.selected_team is None
    assert team1.is_selected is False and team2.is_selected is False

    fill_pass(editor, team=1, from_player="66", score=0)
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    assert panel.selected_team == "2"
    assert team2.is_selected is True and team1.is_selected is False

    window._on_event_selected(1)
    QApplication.processEvents()
    assert editor.mode == "edit"
    assert panel.selected_team == "1"
    assert team1.is_selected is True and team2.is_selected is False


def test_clicking_rendered_formation_circles_fills_from_and_to_players(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    project_root = tmp_path / "clicks"
    write_config(project_root / "data" / "config.json", CONFIG)
    open_project(qtbot, window, project_root / "match.sqlite", "Clicks")
    wait_idle(qtbot, window)
    qtbot.waitUntil(
        lambda: window.formation_panel.team1_card.player_label_point("66") is not None,
        timeout=2000,
    )
    QApplication.processEvents()
    card = window.formation_panel.team1_card
    editor = window.event_editor
    assert card.source == "rendered"
    assert editor.current_record().from_player is None
    assert editor.current_record().to_player is None
    outside = QPoint(0, 0)
    assert card.player_at_label_pos(outside) is None
    QTest.mouseClick(card.image_label, Qt.MouseButton.LeftButton, pos=outside)
    QApplication.processEvents()
    assert editor.current_record().from_player is None

    first_point = card.player_label_point("66")
    assert first_point is not None
    assert card.player_at_label_pos(first_point) == "66"
    QTest.mouseClick(card.image_label, Qt.MouseButton.LeftButton, pos=first_point)
    QApplication.processEvents()
    assert editor.current_record().from_player == 66
    assert editor.field_widget("from").text() == "66"
    assert "manual" in editor.badge_text("from")
    assert editor.field_error_text("team") == ""
    assert (
        "From player number set to 66 from Team 1 formation." in window.statusBar().currentMessage()
    )

    second_point = card.player_label_point("30")
    assert second_point is not None
    QTest.mouseClick(card.image_label, Qt.MouseButton.LeftButton, pos=second_point)
    QApplication.processEvents()
    assert editor.current_record().from_player == 66
    assert editor.current_record().to_player == 30
    assert editor.field_widget("from").text() == "66"
    assert editor.field_widget("to").text() == "30"
    assert "manual" in editor.badge_text("to")
    assert editor.field_error_text("team") == ""
    assert (
        "To player number set to 30 from Team 1 formation." in window.statusBar().currentMessage()
    )


def test_after_save_formation_click_fills_empty_to_player(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    project_root = tmp_path / "after_save"
    write_config(project_root / "data" / "config.json", CONFIG)
    open_project(qtbot, window, project_root / "match.sqlite", "After Save")
    wait_idle(qtbot, window)
    editor = window.event_editor
    fill_pass(editor, to_player="11")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    assert editor.current_record().from_player == 11
    assert editor.current_record().to_player is None
    qtbot.waitUntil(
        lambda: window.formation_panel.team1_card.player_label_point("30") is not None,
        timeout=2000,
    )
    card = window.formation_panel.team1_card
    point = card.player_label_point("30")
    assert point is not None
    QTest.mouseClick(card.image_label, Qt.MouseButton.LeftButton, pos=point)
    QApplication.processEvents()
    assert editor.current_record().from_player == 11
    assert editor.current_record().to_player == 30
    assert editor.field_widget("from").text() == "11"
    assert editor.field_widget("to").text() == "30"


def test_clicking_generated_png_circle_uses_generated_layout(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    project_root = tmp_path / "generated_clicks"
    config = {
        "team_names": {"1": "Alpha", "2": "Beta"},
        "formation": {
            "1": {"30": "GK", "66": "ST"},
            "2": {"1": "GK", "63": "LB", "26": "RB", "79": "ST"},
        },
        "language": 1,
    }
    write_config(project_root / "data" / "config.json", config)
    write_png(
        project_root / "output" / "report" / "figs" / "formation_team2.png",
        "#1122aa",
        width=FORMATION_IMAGE_WIDTH,
        height=FORMATION_IMAGE_HEIGHT,
    )
    open_project(qtbot, window, project_root / "match.sqlite", "Generated Clicks")
    wait_idle(qtbot, window)
    card = window.formation_panel.team2_card
    assert card.source == "png"
    qtbot.waitUntil(lambda: card.player_label_point("63") is not None, timeout=2000)
    point = card.player_label_point("63")
    assert point is not None
    assert card.player_at_label_pos(point) == "63"
    right_back = card.player_label_point("26")
    assert right_back is not None
    assert card.player_at_label_pos(right_back) == "26"
    QTest.mouseClick(card.image_label, Qt.MouseButton.LeftButton, pos=point)
    QApplication.processEvents()
    assert window.event_editor.current_record().from_player == 63
    assert window.event_editor.field_widget("from").text() == "63"


def test_editor_validates_player_numbers_against_project_config_lineup(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    project_root = tmp_path / "lineup_validation"
    write_config(project_root / "data" / "config.json", CONFIG)
    open_project(qtbot, window, project_root / "match.sqlite", "Lineup Validation")
    wait_idle(qtbot, window)
    editor = window.event_editor
    fill_pass(editor, team=2, from_player="7", to_player="98")
    editor.save_button.click()
    QApplication.processEvents()
    assert window.event_service is not None
    assert window.event_service.event_count() == 0
    message = window.statusBar().currentMessage()
    assert "Cannot save:" in message
    assert "To player number: 98 is not in the Team 2 config lineup" in message
    assert "config lineup" in editor.field_error_text("to")

    editor.field_widget("to").setText("11")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    assert window.event_service.events[0].to_player == 11
