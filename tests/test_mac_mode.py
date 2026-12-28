from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app.annotation.event_service import EventService
from app.core.paths import CONFIG_DIR
from app.main_window import MainWindow
from main import parse_args
from tests.conftest import encode_synthetic_video
from tests.detection_fixtures import sample_reference_frames, write_detection_file


@pytest.fixture
def templates_path(tmp_path: Path) -> Path:
    path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", path)
    return path


def wait_idle(qtbot, window: MainWindow, condition=lambda: True) -> None:
    qtbot.waitUntil(lambda: window.event_runner.pending_count() == 0 and condition(), timeout=5000)


def test_parse_args_no_infer_option_defaults_and_values() -> None:
    assert parse_args([]).no_infer == 0
    assert parse_args(["--no-infer", "0"]).no_infer == 0
    assert parse_args(["--no-infer", "1"]).no_infer == 1
    assert parse_args(["--no-infer=1", "-platform", "offscreen"]).no_infer == 1
    with pytest.raises(SystemExit):
        parse_args(["--no-infer", "2"])


def test_no_infer_mode_disables_processing_and_shows_project_folder_action(
    qtbot, templates_path: Path
) -> None:
    window = MainWindow(templates_path=templates_path, mac_mode=True)
    qtbot.addWidget(window)
    window.show()
    QApplication.processEvents()
    try:
        assert window.mac_mode is True
        assert window.match_queue_manager is None
        assert window.process_match_action.isEnabled() is False
        assert window.process_match_action.isVisible() is False
        assert window.match_queue_action.isEnabled() is False
        assert window.match_queue_action.isVisible() is False
        assert not hasattr(window, "metrics_button")
        assert window.tools_button.isVisible() is True
        tools_actions = window.tools_menu.actions()
        assert window.shortcuts_action in tools_actions
        assert window.status_history_action in tools_actions
        assert window.metrics_menu.menuAction() not in tools_actions
        assert window.fps_limit_spin.isEnabled() is False
        toolbar_actions = window.main_toolbar.actions()
        assert window.mac_paths_action in toolbar_actions
        assert window.report_action in toolbar_actions
        assert window.report_action.isVisible() is True
        assert window.process_match_action not in toolbar_actions
        assert window.match_queue_action not in toolbar_actions
        assert window.start_live_processing() is False
        assert window.live_processing_controller.is_running is False
        assert window.device_metrics_monitor.is_running is False
        window.open_match_queue_dialog()
        assert window.match_queue_dialog is None
        assert "disabled" in window.statusBar().currentMessage()
        window._on_process_match_triggered()
        assert window.live_processing_controller.is_running is False
        assert window.mac_paths_dialog is None
        dialog = window.open_mac_paths_dialog()
        assert dialog is not None
        assert window.mac_paths_dialog is dialog
        assert hasattr(dialog, "project_root_edit")
        assert not hasattr(dialog, "video_edit")
        assert not hasattr(dialog, "detection_edit")
        assert not hasattr(dialog, "metadata_edit")
        dialog.close()
        QApplication.processEvents()
        assert window.mac_paths_dialog is None
    finally:
        window.close()
        QApplication.processEvents()


def test_no_infer_mode_discovers_structured_project_folder_files(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    project_root = tmp_path / "match"
    data_dir = project_root / "data"
    videos_dir = project_root / "input" / "videos"
    detection_dir = project_root / "output" / "annotation" / "first_half"
    data_dir.mkdir(parents=True)
    videos_dir.mkdir(parents=True)
    detection_dir.mkdir(parents=True)
    db_path = data_dir / "project.sqlite"
    service = EventService.open(db_path, project_name="Structured Match")
    service.save_project_state(
        {
            "version": 1,
            "video_half": 1,
            "video_path": r"C:\archive\match.mp4",
            "detection_path": r"C:\archive\raw_coordinates.json",
        }
    )
    video_path = encode_synthetic_video(videos_dir / "match_first_half.mp4")
    detection_path, metadata_path = write_detection_file(detection_dir, sample_reference_frames())

    window = MainWindow(templates_path=templates_path, mac_mode=True)
    qtbot.addWidget(window)
    window.show()
    try:
        dialog = window.open_mac_paths_dialog()
        assert dialog is not None
        dialog.set_project_root(str(project_root))
        dialog.project_root_load_button.click()
        wait_idle(
            qtbot,
            window,
            lambda: (
                window.event_service is not None
                and window._metadata is not None
                and window.detection_index is not None
            ),
        )
        assert window.workspace_warnings == ()
        assert window._metadata is not None
        assert Path(window._metadata.path).resolve() == video_path.resolve()
        dataset = window.detection_dataset
        assert dataset is not None
        assert Path(dataset.source_path).resolve() == detection_path.resolve()
        assert dataset.metadata_path is not None
        assert metadata_path is not None
        assert Path(dataset.metadata_path).resolve() == metadata_path.resolve()
        window.flush_workspace_state()
    finally:
        window.close()
        QApplication.processEvents()


def test_no_infer_project_folder_reports_missing_files_and_invalid_path(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    project_root = tmp_path / "missing_match"
    data_dir = project_root / "data"
    videos_dir = project_root / "input" / "videos"
    annotation_dir = project_root / "output" / "annotation"
    data_dir.mkdir(parents=True)
    videos_dir.mkdir(parents=True)
    annotation_dir.mkdir(parents=True)
    EventService.open(data_dir / "project.sqlite", project_name="Missing Files")

    window = MainWindow(templates_path=templates_path, mac_mode=True)
    qtbot.addWidget(window)
    window.show()
    try:
        dialog = window.open_mac_paths_dialog()
        assert dialog is not None
        dialog.set_project_root(str(tmp_path / "does_not_exist"))
        dialog.project_root_load_button.click()
        assert "not found" in dialog.error_label.text()
        assert "not found" in window.statusBar().currentMessage()
        assert window.event_service is None

        dialog.set_project_root(str(project_root))
        dialog.project_root_load_button.click()
        wait_idle(qtbot, window, lambda: window.event_service is not None)
        warnings = window.workspace_warnings
        assert any("Video file not found" in item for item in warnings)
        assert any("Detection file not found" in item for item in warnings)
        assert "not found" in window.statusBar().currentMessage()
        assert window.mac_paths_dialog is dialog
        window.flush_workspace_state()
    finally:
        window.close()
        QApplication.processEvents()
