from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QApplication, QPushButton, QSpinBox

from app.annotation.event_model import EventRecord
from app.annotation.event_service import EventService
from app.core.paths import CONFIG_DIR
from app.main_window import MainWindow
from app.processing.live_pipeline import LiveProcessingResult
from app.processing.match_queue import (
    MATCH_QUEUE_STATE_FILENAME,
    MatchQueueManager,
    annotation_progress_percent,
    format_match_progress,
    is_match_folder_completed,
    latest_annotated_event_frames,
    manifest_progress_counts,
    match_progress_percent,
    match_report_ready,
    parse_match_folder_name,
    scan_match_folders,
)
from app.ui.match_queue_dialog import (
    ACTION_COLUMN,
    ANNOTATION_PROGRESS_COLUMN,
    MATCH_PROGRESS_COLUMN,
    MATCH_QUEUE_COLUMNS,
    QUEUE_ACTIVE_ROLE,
    REPORT_COLUMN,
    WORKERS_COLUMN,
    MatchQueueDialog,
    ProgressCell,
    format_eta_seconds,
)


@pytest.fixture
def templates_path(tmp_path: Path) -> Path:
    path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", path)
    return path


def create_structured_match(
    root: Path,
    name: str,
    *,
    video_bytes: bytes = b"video",
) -> Path:
    folder = root / name
    videos = folder / "input" / "videos"
    videos.mkdir(parents=True)
    (folder / "output").mkdir(parents=True)
    (videos / "match_first_half.mp4").write_bytes(video_bytes)
    (videos / "match_second_half.mp4").write_bytes(video_bytes)
    return folder


def write_manifest(folder: Path, clip_statuses: dict[str, list[str]]) -> None:
    halves = {}
    for half_name, statuses in clip_statuses.items():
        halves[half_name] = {
            "clips": [
                {"name": f"{half_name}_{index:03d}", "status": status}
                for index, status in enumerate(statuses)
            ]
        }
    manifest = {"version": 1, "halves": halves}
    path = folder / "output" / "processing" / "live_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest), encoding="utf-8")


class FakeProcessingController(QObject):
    progress = Signal(str)
    annotationsUpdated = Signal(int, str)
    rateUpdated = Signal(float)
    etaUpdated = Signal(float)
    finished = Signal(bool, str)

    def __init__(self) -> None:
        super().__init__()
        self.is_running = False
        self.start_calls: list[tuple[str, int, object]] = []
        self.cancel_calls = 0

    def start(
        self,
        project_root: str,
        active_half: int = 1,
        config=None,
        playback_active=None,
    ) -> bool:
        if self.is_running:
            return False
        self.is_running = True
        self.start_calls.append((Path(project_root).name, active_half, config))
        return True

    def emit_eta(self, seconds: float) -> None:
        self.etaUpdated.emit(seconds)

    def cancel(self) -> None:
        self.cancel_calls += 1

    def finish(self, ok: bool = True, message: str = "Live processing finished.") -> None:
        self.is_running = False
        self.finished.emit(ok, message)

    def shutdown(self) -> None:
        self.is_running = False


def test_parse_and_scan_match_folders_filters_and_sorts(tmp_path: Path) -> None:
    library = tmp_path / "C组"
    library.mkdir()
    for name in (
        "第10轮-宜宾-德阳",
        "第1轮-德阳-凉山=1",
        "第2轮-遂宁-雅安=0",
        "第3轮-雅安-阿坝=2",
        "第4轮-广元",
        "第5轮-广元-遂宁-extra",
        "广元",
    ):
        (library / name).mkdir()
    (library / "第6轮-广元-遂宁").write_text("file", encoding="utf-8")
    matches = scan_match_folders(library)
    assert [(m.round_number, m.team1, m.team2, m.suffix) for m in matches] == [
        (1, "德阳", "凉山", "1"),
        (2, "遂宁", "雅安", "0"),
        (10, "宜宾", "德阳", None),
    ]
    assert matches[0].folder_name == "第1轮-德阳-凉山=1"
    assert matches[0].video_available is False
    assert matches[1].video_available is False
    assert matches[2].video_available is False
    assert parse_match_folder_name("广元") is None
    assert parse_match_folder_name("第1轮-德阳-凉山=0") == (1, "德阳", "凉山", "0")
    assert parse_match_folder_name("第1轮-德阳-凉山=1") == (1, "德阳", "凉山", "1")
    assert parse_match_folder_name("第1轮-德阳-凉山") == (1, "德阳", "凉山", None)
    both_halves = create_structured_match(library, "第11轮-甲-乙")
    one_half = library / "第12轮-丙-丁"
    (one_half / "input" / "videos").mkdir(parents=True)
    (one_half / "output").mkdir(parents=True)
    (one_half / "input" / "videos" / "丙-丁-上半场.mp4").write_bytes(b"video")
    matches = scan_match_folders(library)
    by_name = {match.folder_name: match for match in matches}
    assert by_name[both_halves.name].video_available is True
    assert by_name[both_halves.name].suffix is None
    assert by_name[one_half.name].video_available is False


def test_match_progress_uses_report_manifest_and_canonical_fallbacks(tmp_path: Path) -> None:
    library = tmp_path / "library"
    report_match = create_structured_match(library, "第1轮-甲-乙")
    report_dir = report_match / "output" / "report"
    report_dir.mkdir(parents=True)
    (report_dir / "report.pdf").write_bytes(b"%PDF")
    team_report_match = create_structured_match(library, "第6轮-甲-乙")
    team_report_dir = team_report_match / "output" / "report" / "甲"
    team_report_dir.mkdir(parents=True)
    (team_report_dir / "第6轮-甲-乙-甲报告.pdf").write_bytes(b"%PDF")
    legacy_suffix = create_structured_match(library, "第2轮-甲-乙=1")
    manifest_match = create_structured_match(library, "第3轮-甲-乙")
    write_manifest(
        manifest_match,
        {
            "first_half": ["completed", "ready", "pending"],
            "second_half": ["completed", "pending"],
        },
    )
    canonical = create_structured_match(library, "第4轮-甲-乙")
    for half_name in ("first_half", "second_half"):
        annotation = canonical / "output" / "annotation" / half_name
        annotation.mkdir(parents=True)
        (annotation / "raw_coordinates.json").write_text("{}", encoding="utf-8")
        (annotation / "metadata.json").write_text("{}", encoding="utf-8")
    no_video = library / "第5轮-甲-乙"
    no_video.mkdir()
    matches = scan_match_folders(library)
    by_name = {match.folder_name: match for match in matches}
    assert match_progress_percent(by_name[report_match.name]) == 100.0
    assert format_match_progress(100.0) == "100.00%"
    assert match_report_ready(by_name[report_match.name]) is True
    assert is_match_folder_completed(by_name[report_match.name]) is True
    assert match_report_ready(by_name[team_report_match.name]) is True
    assert match_progress_percent(by_name[team_report_match.name]) == 100.0
    assert match_progress_percent(by_name[legacy_suffix.name]) == 0.0
    assert is_match_folder_completed(by_name[legacy_suffix.name]) is False
    assert manifest_progress_counts(manifest_match) == (3, 5)
    assert format_match_progress(match_progress_percent(by_name[manifest_match.name])) == "60.00%"
    assert is_match_folder_completed(by_name[manifest_match.name]) is False
    assert format_match_progress(match_progress_percent(by_name[canonical.name])) == "100.00%"
    assert is_match_folder_completed(by_name[canonical.name]) is True
    assert format_match_progress(match_progress_percent(by_name[no_video.name])) == "0.00%"
    assert format_match_progress(100.0 / 3.0) == "33.33%"


def test_queue_manager_runs_one_match_at_a_time_and_cancel_shifts_queue(
    qtbot, tmp_path: Path
) -> None:
    library = tmp_path / "library"
    create_structured_match(library, "第1轮-甲-乙=0")
    create_structured_match(library, "第2轮-丙-丁=0")
    create_structured_match(library, "第3轮-戊-己=0")
    matches = scan_match_folders(library)
    controller = FakeProcessingController()
    manager = MatchQueueManager(
        controller,
        config_factory=lambda: SimpleNamespace(sampling_fps=30, clip_seconds=30.0),
    )
    started: list[str] = []
    manager.jobStarted.connect(lambda match: started.append(match.folder_name))
    try:
        assert manager.enqueue(matches[0]) is True
        assert [name for name, _half, _config in controller.start_calls] == [matches[0].folder_name]
        assert manager.active_match is matches[0]
        assert getattr(controller.start_calls[0][2], "workers", None) == 3
        controller.emit_eta(90.0)
        assert manager.active_eta_seconds is not None
        assert 88.0 <= manager.active_eta_seconds <= 90.0
        assert manager.enqueue(matches[0]) is False
        assert manager.enqueue(matches[1], workers=5) is True
        assert manager.enqueue(matches[2], workers=9) is True
        assert len(controller.start_calls) == 1
        assert [match.folder_name for match in manager.queued_matches] == [
            matches[1].folder_name,
            matches[2].folder_name,
        ]
        assert manager.is_active(matches[0]) is True
        assert manager.is_queued(matches[1]) is True
        assert manager.cancel(matches[1]) is True
        assert manager.active_eta_seconds is not None
        assert [match.folder_name for match in manager.queued_matches] == [matches[2].folder_name]
        controller.finish(True, "First finished.")
        qtbot.waitUntil(lambda: len(controller.start_calls) == 2, timeout=3000)
        assert controller.start_calls[-1][0] == matches[2].folder_name
        assert getattr(controller.start_calls[-1][2], "workers", None) == 8
        assert manager.active_eta_seconds is None
        assert manager.active_match is matches[2]
        assert manager.queued_matches == ()
        assert started == [matches[0].folder_name, matches[2].folder_name]
        assert manager.enqueue(matches[0], workers=1) is True
        assert [match.folder_name for match in manager.queued_matches] == [matches[0].folder_name]
        assert manager.cancel(matches[2]) is True
        assert controller.cancel_calls == 1
        assert manager.active_match is None
        assert [match.folder_name for match in manager.queued_matches] == [matches[0].folder_name]
        controller.finish(False, "Cancelled.")
        qtbot.waitUntil(lambda: len(controller.start_calls) == 3, timeout=3000)
        assert controller.start_calls[-1][0] == matches[0].folder_name
        assert getattr(controller.start_calls[-1][2], "workers", None) == 1
        controller.finish(True, "Second finished.")
        qtbot.waitUntil(lambda: not manager.is_running, timeout=3000)
        assert manager.active_match is None
        assert manager.queued_matches == ()
    finally:
        manager.shutdown()


def test_match_queue_dialog_and_main_window_queue_work_across_project_switch(
    qtbot, monkeypatch, templates_path: Path, tmp_path: Path, synthetic_video: Path
) -> None:
    library = tmp_path / "library"
    folder_a = create_structured_match(
        library, "第1轮-德阳-凉山", video_bytes=synthetic_video.read_bytes()
    )
    folder_b = create_structured_match(
        library, "第2轮-遂宁-雅安", video_bytes=synthetic_video.read_bytes()
    )
    no_video = library / "第3轮-雅安-阿坝"
    no_video.mkdir()
    db_a = folder_a / "data" / "project.sqlite"
    db_b = folder_b / "data" / "project.sqlite"
    db_a.parent.mkdir(parents=True)
    db_b.parent.mkdir(parents=True)
    EventService.open(db_a, project_name="A")
    EventService.open(db_b, project_name="B")

    started: list[str] = []
    captured_workers: list[int | None] = []
    gates: dict[str, threading.Event] = {}

    def fake_process(
        project_root,
        active_half,
        *,
        config=None,
        on_progress=None,
        on_annotations_updated=None,
        on_rate=None,
        on_eta=None,
        cancel_event=None,
        process_slot=None,
        playback_active=None,
    ) -> LiveProcessingResult:
        del active_half, on_annotations_updated, on_rate, process_slot, playback_active
        name = Path(project_root).name
        started.append(name)
        captured_workers.append(getattr(config, "workers", None))
        if on_progress is not None:
            on_progress(f"{name}: processing")
        if on_eta is not None:
            on_eta(75.0)
        gate = gates.setdefault(name, threading.Event())
        while not gate.is_set():
            if cancel_event is not None and cancel_event.is_set():
                return LiveProcessingResult(cancelled=True, message=f"Cancelled {name}.")
            time.sleep(0.01)
        return LiveProcessingResult(
            completed_clips=1, message=f"Live processing finished for {name}."
        )

    monkeypatch.setattr("app.processing.processing_controller.process_live_project", fake_process)
    monkeypatch.setenv("FOOTBALL_PIPELINE_WORKERS", "1")
    window = MainWindow(templates_path=templates_path, match_library_root=library)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_a)
        qtbot.waitUntil(lambda: window._active_project_path == db_a.resolve(), timeout=5000)
        assert window.match_queue_action in window.main_toolbar.actions()
        window.match_queue_action.trigger()
        QApplication.processEvents()
        dialog = window.match_queue_dialog
        assert isinstance(dialog, MatchQueueDialog)
        assert dialog.isVisible() is True
        assert [
            dialog.table.horizontalHeaderItem(index).text()
            for index in range(dialog.table.columnCount())
        ] == list(MATCH_QUEUE_COLUMNS)
        assert dialog.table.rowCount() == 3
        assert dialog.table.item(0, 0).text() == "第1轮"
        assert dialog.table.item(0, 1).text() == "德阳"
        assert dialog.table.item(0, 2).text() == "凉山"
        assert dialog.table.item(0, 3).text() == "√"
        assert dialog.table.item(0, MATCH_PROGRESS_COLUMN).text() == ""
        assert dialog.table.item(0, MATCH_PROGRESS_COLUMN).toolTip() == "0.00%"
        assert dialog.table.item(0, ANNOTATION_PROGRESS_COLUMN).text() == ""
        assert dialog.table.item(0, ANNOTATION_PROGRESS_COLUMN).toolTip() == "0.00%"
        assert dialog.table.item(0, REPORT_COLUMN).text() == "×"
        assert dialog.table.item(1, REPORT_COLUMN).text() == "×"
        assert dialog.table.item(2, 3).text() == "×"
        assert dialog.table.item(2, REPORT_COLUMN).text() == "×"
        video_font = dialog.table.item(0, 3).font()
        report_font = dialog.table.item(0, REPORT_COLUMN).font()
        assert video_font.bold() is False
        assert video_font.italic() is False
        assert report_font.bold() is False
        assert report_font.italic() is False
        assert video_font.pointSizeF() == report_font.pointSizeF()
        mark_size = report_font.pointSizeF()
        for _ in range(3):
            dialog.refresh_progress()
        assert dialog.table.item(0, 3).font().pointSizeF() == mark_size
        assert dialog.table.item(0, REPORT_COLUMN).font().pointSizeF() == mark_size
        assert dialog.table.item(1, REPORT_COLUMN).font().pointSizeF() == mark_size
        assert isinstance(dialog.table.cellWidget(0, MATCH_PROGRESS_COLUMN), ProgressCell)
        annotation_cell = dialog.table.cellWidget(0, ANNOTATION_PROGRESS_COLUMN)
        assert isinstance(annotation_cell, ProgressCell)
        assert annotation_cell.show_eta is False
        spin_b = dialog.table.cellWidget(1, WORKERS_COLUMN)
        spin_a = dialog.table.cellWidget(0, WORKERS_COLUMN)
        assert isinstance(spin_b, QSpinBox)
        assert isinstance(spin_a, QSpinBox)
        assert spin_b.value() == 3
        assert spin_a.value() == 3
        assert spin_b.minimum() == 1
        assert spin_b.maximum() == 8
        assert format_eta_seconds(None) == "--:--"
        assert format_eta_seconds(65.4) == "01:05"
        assert format_eta_seconds(3661) == "1:01:01"
        assert format_eta_seconds(-1) == "--:--"
        row_b = 1
        row_a = 0
        button_b = dialog.table.cellWidget(row_b, ACTION_COLUMN)
        button_a = dialog.table.cellWidget(row_a, ACTION_COLUMN)
        assert isinstance(button_b, QPushButton)
        assert isinstance(button_a, QPushButton)
        assert "#16a34a" in button_b.styleSheet()
        assert "#16a34a" in button_a.styleSheet()
        assert dialog.table.cellWidget(2, ACTION_COLUMN).text() == "No Video"
        assert dialog.table.cellWidget(2, ACTION_COLUMN).isEnabled() is False

        button_b.click()
        qtbot.waitUntil(lambda: started == [folder_b.name], timeout=3000)
        assert window.live_processing_controller.is_running is True
        assert captured_workers == [3]
        assert dialog.queue_list.count() == 1
        assert dialog.queue_list.item(0).text() == f"Active: {folder_b.name}"
        assert button_b.text() == "Pause"
        assert "#f59e0b" in button_b.styleSheet()
        qtbot.waitUntil(
            lambda: dialog._progress_cells[row_b].eta_seconds is not None,
            timeout=3000,
        )
        assert 70.0 <= dialog._progress_cells[row_b].eta_seconds <= 75.0
        assert spin_b.isEnabled() is False
        spin_a.setValue(5)
        button_a.click()
        QApplication.processEvents()
        assert started == [folder_b.name]
        assert button_a.text() == "Cancel"
        assert "#dc2626" in button_a.styleSheet()
        assert spin_a.isEnabled() is False
        assert dialog.queue_list.count() == 2
        assert folder_a.name in dialog.queue_list.item(1).text()

        window.open_project_path(db_b)
        qtbot.waitUntil(lambda: window._active_project_path == db_b.resolve(), timeout=5000)
        assert window.live_processing_controller.is_running is True
        assert started == [folder_b.name]

        gates.setdefault(folder_b.name, threading.Event()).set()
        qtbot.waitUntil(lambda: started == [folder_b.name, folder_a.name], timeout=5000)
        assert window.match_queue_manager.active_match is not None
        assert window.match_queue_manager.active_match.folder_name == folder_a.name
        assert captured_workers == [3, 5]
        assert dialog.queue_list.count() == 1
        assert dialog.queue_list.item(0).text() == f"Active: {folder_a.name}"
        assert dialog.table.cellWidget(row_a, ACTION_COLUMN).text() == "Pause"

        button_a.click()
        qtbot.waitUntil(lambda: not window.live_processing_controller.is_running, timeout=5000)
        QApplication.processEvents()
        assert window.match_queue_manager.active_root is None
        assert dialog.table.cellWidget(row_a, ACTION_COLUMN).text() == "Start"
        assert "#16a34a" in dialog.table.cellWidget(row_a, ACTION_COLUMN).styleSheet()
        assert dialog.queue_list.count() == 0

        dialog.close()
        QApplication.processEvents()
        assert window.match_queue_dialog is None
        new_folder = create_structured_match(library, "第4轮-戊-己")
        write_canonical_annotations(new_folder)
        window.match_queue_action.trigger()
        QApplication.processEvents()
        reopened = window.match_queue_dialog
        assert reopened is not None
        assert reopened.table.rowCount() == 4
        assert reopened.table.item(3, 3).text() == "√"
        assert reopened.table.item(3, MATCH_PROGRESS_COLUMN).text() == ""
        assert reopened.table.item(3, MATCH_PROGRESS_COLUMN).toolTip() == "100.00%"
        assert reopened.table.item(3, REPORT_COLUMN).text() == "×"
        assert reopened.table.cellWidget(3, WORKERS_COLUMN).value() == 3
        assert reopened.table.cellWidget(3, WORKERS_COLUMN).isEnabled() is False
        action_button = reopened.table.cellWidget(3, ACTION_COLUMN)
        assert action_button.text() == "No Report"
        assert action_button.isEnabled() is False
        assert "#fef9c3" in action_button.styleSheet()
        report_dir = new_folder / "output" / "report"
        report_dir.mkdir(parents=True)
        (report_dir / "report.pdf").write_bytes(b"%PDF")
        reopened.refresh_progress()
        assert action_button.text() == "Completed"
        assert action_button.isEnabled() is False
        assert "#dcfce7" in action_button.styleSheet()
        reopened.close()
        QApplication.processEvents()
    finally:
        window.close()
        QApplication.processEvents()


def test_progress_cell_fill_wave_animation_and_fixed_eta(qtbot) -> None:
    cell = ProgressCell()
    qtbot.addWidget(cell)
    cell.resize(320, 24)
    cell.set_progress(50.0, 90.0, animated=True)
    assert cell.percent == 50.0
    assert cell.eta_seconds == 90.0
    assert cell.animated is True
    assert cell.wave_color.name().lower() == "#0a6eb4"
    assert cell.fill_color.name().lower() == "#0a6eb4"
    assert cell.fill_color.alpha() < 255
    assert cell.sand_color.name().lower() == "#e9d6aa"
    assert cell._timer.isActive() is True
    pixmap = cell.grab()
    assert pixmap.width() == 320
    assert pixmap.height() == 24
    cell.set_progress(50.0, 90.0, animated=False)
    assert cell.animated is False
    assert cell._timer.isActive() is False
    cell.set_progress(100.0, 0.0, animated=True)
    assert cell.animated is False
    cell.set_progress(0.0, None, animated=True)
    assert cell.animated is False
    assert format_eta_seconds(cell.eta_seconds) == "--:--"
    annotation_cell = ProgressCell(show_eta=False)
    qtbot.addWidget(annotation_cell)
    annotation_cell.resize(200, 24)
    annotation_cell.set_progress(64.4444)
    assert annotation_cell.percent == pytest.approx(64.4444)
    assert annotation_cell.show_eta is False
    assert annotation_cell.eta_seconds is None
    assert annotation_cell.grab().width() == 200


def test_match_queue_dialog_sorts_headers_and_cancels_from_context_menu(
    qtbot, tmp_path: Path
) -> None:
    library = tmp_path / "library"
    create_structured_match(library, "第10轮-甲-丙=0")
    create_structured_match(library, "第2轮-丙-甲")
    (library / "第1轮-乙-乙=1").mkdir(parents=True)
    matches = scan_match_folders(library)
    by_name = {match.folder_name: match for match in matches}
    controller = FakeProcessingController()
    config = SimpleNamespace(sampling_fps=30, clip_seconds=30.0)
    manager = MatchQueueManager(controller, config_factory=lambda: config)
    dialog = MatchQueueDialog(manager, library)
    qtbot.addWidget(dialog)
    dialog.resize(1040, 680)
    dialog.show()
    try:
        assert dialog.table.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
        assert dialog.queue_list.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
        assert [dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount())] == [
            "第1轮",
            "第2轮",
            "第10轮",
        ]
        assert dialog.table.columnWidth(0) >= 90
        assert dialog.table.columnWidth(1) < 220
        assert dialog.table.columnWidth(2) < 220
        assert dialog.table.columnWidth(WORKERS_COLUMN) < 120
        assert dialog.table.columnWidth(MATCH_PROGRESS_COLUMN) > dialog.table.columnWidth(1)
        header = dialog.table.horizontalHeader()
        header.sectionClicked.emit(0)
        assert [dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount())] == [
            "第10轮",
            "第2轮",
            "第1轮",
        ]
        header.sectionClicked.emit(1)
        assert [dialog.table.item(row, 1).text() for row in range(dialog.table.rowCount())] == [
            "丙",
            "乙",
            "甲",
        ]
        assert [dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount())] == [
            "第2轮",
            "第1轮",
            "第10轮",
        ]
        header.sectionClicked.emit(1)
        assert [dialog.table.item(row, 1).text() for row in range(dialog.table.rowCount())] == [
            "甲",
            "乙",
            "丙",
        ]
        header.sectionClicked.emit(2)
        assert [dialog.table.item(row, 2).text() for row in range(dialog.table.rowCount())] == [
            "丙",
            "乙",
            "甲",
        ]
        assert [dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount())] == [
            "第10轮",
            "第1轮",
            "第2轮",
        ]
        header.sectionClicked.emit(2)
        assert [dialog.table.item(row, 2).text() for row in range(dialog.table.rowCount())] == [
            "甲",
            "乙",
            "丙",
        ]
        assert [dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount())] == [
            "第2轮",
            "第1轮",
            "第10轮",
        ]
        header.sectionClicked.emit(3)
        assert [dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount())] == [
            "第1轮",
            "第2轮",
            "第10轮",
        ]
        assert [dialog.table.item(row, 3).text() for row in range(dialog.table.rowCount())] == [
            "×",
            "√",
            "√",
        ]
        header.sectionClicked.emit(3)
        assert [dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount())] == [
            "第2轮",
            "第10轮",
            "第1轮",
        ]
        assert [dialog.table.item(row, 3).text() for row in range(dialog.table.rowCount())] == [
            "√",
            "√",
            "×",
        ]

        spin_row = next(
            row
            for row in range(dialog.table.rowCount())
            if dialog.table.item(row, 1).text() == "丙"
        )
        spin = dialog.table.cellWidget(spin_row, WORKERS_COLUMN)
        assert isinstance(spin, QSpinBox)
        spin.setValue(6)
        dialog.rescan()
        spin_row = next(
            row
            for row in range(dialog.table.rowCount())
            if dialog.table.item(row, 1).text() == "丙"
        )
        assert dialog.table.cellWidget(spin_row, WORKERS_COLUMN).value() == 6

        active = by_name["第2轮-丙-甲"]
        write_manifest(
            active.path,
            {"first_half": ["completed", "pending"], "second_half": ["completed", "pending"]},
        )
        queued = by_name["第10轮-甲-丙=0"]
        active_row = next(
            row
            for row in range(dialog.table.rowCount())
            if dialog.table.item(row, 1).text() == "丙"
        )
        assert manager.enqueue(active) is True
        assert manager.enqueue(queued, workers=4) is True
        dialog.refresh_progress()
        active_cell = dialog._progress_cells[active_row]
        assert active_cell.percent == 50.0
        assert active_cell.animated is True
        assert active_cell.wave_color.name().lower() == "#0a6eb4"
        controller.emit_eta(90.0)
        QApplication.processEvents()
        assert active_cell.eta_seconds is not None
        assert 85.0 <= active_cell.eta_seconds <= 90.0
        assert dialog.queue_list.count() == 2
        assert dialog.queue_list.item(0).text() == f"Active: {active.folder_name}"
        assert dialog.queue_list.item(1).text() == f"1. {queued.folder_name}"
        assert "1 active" in dialog.queue_summary_label.text()
        assert "1 match waiting" in dialog.queue_summary_label.text()
        active_queue_action = dialog._build_queue_context_menu(active).actions()[0]
        queued_queue_action = dialog._build_queue_context_menu(queued).actions()[0]
        assert active_queue_action.text() == "Cancel"
        assert active_queue_action.isEnabled() is True
        assert queued_queue_action.text() == "Cancel"
        assert queued_queue_action.isEnabled() is True
        idle_queue_action = dialog._build_queue_context_menu(by_name["第1轮-乙-乙=1"]).actions()[0]
        assert idle_queue_action.isEnabled() is False

        queued_action = dialog._build_row_context_menu(queued).actions()[0]
        assert queued_action.text() == "Cancel"
        assert queued_action.isEnabled() is True
        queued_action.trigger()
        assert manager.is_queued(queued) is False
        assert manager.queued_matches == ()
        assert dialog.queue_list.count() == 1
        idle_action = dialog._build_row_context_menu(by_name["第1轮-乙-乙=1"]).actions()[0]
        assert idle_action.text() == "Cancel"
        assert idle_action.isEnabled() is False
        active_action = dialog._build_row_context_menu(active).actions()[0]
        assert active_action.isEnabled() is True
        assert manager.enqueue(queued, workers=4) is True
        dialog._update_queue_display()
        queued_row_menu = dialog._build_queue_context_menu(queued)
        queued_row_action = queued_row_menu.actions()[0]
        assert queued_row_action.isEnabled() is True
        queued_row_action.trigger()
        assert manager.is_queued(queued) is False
        assert dialog.queue_list.count() == 1
        active_queue_action = dialog._build_queue_context_menu(active).actions()[0]
        assert active_queue_action.isEnabled() is True
        active_queue_action.trigger()
        assert controller.cancel_calls == 1
        assert manager.active_match is None
        assert manager.active_root is None
        assert dialog.queue_list.count() == 0
        assert active_cell.animated is False
        assert dialog.summary_label is not None
    finally:
        dialog.close()
        manager.shutdown()
        QApplication.processEvents()


def write_canonical_annotations(folder: Path) -> None:
    for half_name in ("first_half", "second_half"):
        annotation = folder / "output" / "annotation" / half_name
        annotation.mkdir(parents=True, exist_ok=True)
        (annotation / "raw_coordinates.json").write_text("{}", encoding="utf-8")
        (annotation / "metadata.json").write_text("{}", encoding="utf-8")


def write_annotated_match(
    folder: Path,
    synthetic_video: Path,
    events: list[tuple[int, int]],
) -> None:
    videos = folder / "input" / "videos"
    shutil.copy(synthetic_video, videos / "match_first_half.mp4")
    shutil.copy(synthetic_video, videos / "match_second_half.mp4")
    db_path = folder / "data" / "project.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    service = EventService.open(db_path, project_name="Match")
    for half, frame_index in events:
        service.create_event(
            EventRecord(
                half=half,
                match_time_ms=20_000 + frame_index * 1000,
                frame_index=frame_index,
                event_type="pass",
                team=1,
                from_player=7,
                from_x=20.0,
                from_y=30.0,
            )
        )


def test_annotation_progress_uses_latest_event_frame_over_total_match_frames(
    qtbot, tmp_path: Path, synthetic_video: Path
) -> None:
    library = tmp_path / "library"
    annotated = create_structured_match(library, "第1轮-甲-乙=1")
    write_annotated_match(annotated, synthetic_video, [(1, 9), (2, 13)])
    unannotated = create_structured_match(library, "第2轮-丙-丁=0")
    assert latest_annotated_event_frames(annotated) == {1: 9, 2: 13}
    assert latest_annotated_event_frames(unannotated) == {}
    assert annotation_progress_percent(annotated) == pytest.approx(58.0 * 100.0 / 90.0)
    assert annotation_progress_percent(unannotated) == 0.0
    assert MATCH_QUEUE_COLUMNS == (
        "Round",
        "Team 1",
        "Team 2",
        "Video",
        "Match Process Progress",
        "Workers",
        "Action",
        "Annotation Progress",
        "Report",
    )
    assert REPORT_COLUMN == len(MATCH_QUEUE_COLUMNS) - 1
    controller = FakeProcessingController()
    manager = MatchQueueManager(
        controller,
        config_factory=lambda: SimpleNamespace(sampling_fps=30, clip_seconds=30.0),
    )
    dialog = MatchQueueDialog(manager, library)
    qtbot.addWidget(dialog)
    dialog.show()
    try:
        assert dialog.windowTitle() == "Match Panel"
        assert [
            dialog.table.horizontalHeaderItem(index).text()
            for index in range(dialog.table.columnCount())
        ] == list(MATCH_QUEUE_COLUMNS)
        qtbot.waitUntil(
            lambda: dialog.table.cellWidget(0, ANNOTATION_PROGRESS_COLUMN).percent > 0.0,
            timeout=5000,
        )
        annotation_cell = dialog.table.cellWidget(0, ANNOTATION_PROGRESS_COLUMN)
        assert isinstance(annotation_cell, ProgressCell)
        assert annotation_cell.show_eta is False
        assert annotation_cell.percent == pytest.approx(58.0 * 100.0 / 90.0)
        assert dialog.table.item(0, ANNOTATION_PROGRESS_COLUMN).text() == ""
        assert dialog.table.item(0, ANNOTATION_PROGRESS_COLUMN).toolTip() == "64.44%"
        empty_cell = dialog.table.cellWidget(1, ANNOTATION_PROGRESS_COLUMN)
        assert isinstance(empty_cell, ProgressCell)
        assert empty_cell.percent == 0.0
        assert dialog.table.item(1, ANNOTATION_PROGRESS_COLUMN).toolTip() == "0.00%"
        dialog.refresh_progress()
        assert annotation_cell.percent == pytest.approx(58.0 * 100.0 / 90.0)
        report_dir = annotated / "output" / "report"
        report_dir.mkdir(parents=True)
        (report_dir / "report.pdf").write_bytes(b"%PDF")
        assert annotation_progress_percent(annotated) == 100.0
        dialog.refresh_progress()
        assert annotation_cell.percent == 100.0
        assert dialog.table.item(0, ANNOTATION_PROGRESS_COLUMN).toolTip() == "100.00%"
        assert annotation_progress_percent(unannotated) == 0.0
        unannotated_report = unannotated / "output" / "report"
        unannotated_report.mkdir(parents=True)
        (unannotated_report / "report.pdf").write_bytes(b"%PDF")
        assert annotation_progress_percent(unannotated) == 100.0
        dialog.refresh_progress()
        assert empty_cell.percent == 100.0
        assert dialog.table.item(1, ANNOTATION_PROGRESS_COLUMN).toolTip() == "100.00%"
    finally:
        dialog.close()
        manager.shutdown()
        QApplication.processEvents()


def test_annotation_progress_ignores_substitution_events(
    tmp_path: Path, synthetic_video: Path
) -> None:
    library = tmp_path / "library"
    folder = create_structured_match(library, "第1轮-甲-乙=1")
    write_annotated_match(folder, synthetic_video, [(1, 9), (2, 13)])
    service = EventService.open(folder / "data" / "project.sqlite", project_name="Match")
    service.create_event(
        EventRecord(
            half=2,
            match_time_ms=80_000,
            frame_index=40,
            event_type="substitution",
            team=1,
            from_player=66,
            to_player=88,
        )
    )
    assert latest_annotated_event_frames(folder) == {1: 9, 2: 13}
    assert annotation_progress_percent(folder) == pytest.approx(58.0 * 100.0 / 90.0)

    substitution_only = create_structured_match(library, "第2轮-丙-丁")
    only_service = EventService.open(
        substitution_only / "data" / "project.sqlite", project_name="Match"
    )
    only_service.create_event(
        EventRecord(
            half=1,
            match_time_ms=20_000,
            frame_index=7,
            event_type="substitution",
            team=1,
            from_player=66,
            to_player=88,
        )
    )
    assert latest_annotated_event_frames(substitution_only) == {}
    assert annotation_progress_percent(substitution_only) == 0.0


def test_content_status_and_legacy_suffixed_folders_are_not_renamed(tmp_path: Path) -> None:
    library = tmp_path / "library"
    canonical = create_structured_match(library, "第1轮-甲-乙")
    report_folder = create_structured_match(library, "第2轮-丙-丁")
    report_dir = report_folder / "output" / "report"
    report_dir.mkdir(parents=True)
    (report_dir / "report.pdf").write_bytes(b"%PDF")
    legacy = create_structured_match(library, "第3轮-戊-己=1")
    partial = create_structured_match(library, "第4轮-庚-辛")
    write_canonical_annotations(canonical)
    write_manifest(
        partial,
        {"first_half": ["completed", "pending"], "second_half": ["pending"]},
    )
    matches = {match.folder_name: match for match in scan_match_folders(library)}
    assert is_match_folder_completed(matches[canonical.name]) is True
    assert match_progress_percent(matches[canonical.name]) == 100.0
    assert is_match_folder_completed(matches[report_folder.name]) is True
    assert match_progress_percent(matches[report_folder.name]) == 100.0
    assert is_match_folder_completed(matches[legacy.name]) is False
    assert match_progress_percent(matches[legacy.name]) == 0.0
    assert is_match_folder_completed(matches[partial.name]) is False
    assert match_progress_percent(matches[partial.name]) == pytest.approx(100.0 / 3.0)
    for folder in (canonical, report_folder, legacy, partial):
        assert folder.is_dir()
    assert not any(path.name.endswith("=1") for path in library.iterdir() if path != legacy)


def test_partial_manifest_with_canonical_annotations_remains_resumable(
    qtbot, tmp_path: Path
) -> None:
    library = tmp_path / "library"
    partial = create_structured_match(library, "第1轮-甲-乙")
    write_manifest(
        partial,
        {
            "first_half": ["completed", "completed"],
            "second_half": ["completed", "pending"],
        },
    )
    write_canonical_annotations(partial)
    matches = {match.folder_name: match for match in scan_match_folders(library)}
    assert match_progress_percent(matches[partial.name]) == pytest.approx(75.0)
    assert is_match_folder_completed(matches[partial.name]) is False
    controller = FakeProcessingController()
    manager = MatchQueueManager(
        controller,
        config_factory=lambda: SimpleNamespace(sampling_fps=30, clip_seconds=30.0),
    )
    dialog = MatchQueueDialog(manager, library)
    qtbot.addWidget(dialog)
    dialog.show()
    try:
        button = dialog.table.cellWidget(0, ACTION_COLUMN)
        assert button.text() == "Start"
        assert button.isEnabled() is True
        assert "#16a34a" in button.styleSheet()
        button.click()
        qtbot.waitUntil(lambda: bool(controller.start_calls), timeout=3000)
        assert controller.start_calls[0][0] == partial.name
        assert dialog.table.cellWidget(0, ACTION_COLUMN).text() == "Pause"
    finally:
        dialog.close()
        manager.shutdown()
        QApplication.processEvents()


def test_match_queue_dialog_refreshes_content_status_without_renaming(
    qtbot, tmp_path: Path
) -> None:
    library = tmp_path / "library"
    initial = create_structured_match(library, "第1轮-甲-乙")
    write_canonical_annotations(initial)
    later = create_structured_match(library, "第2轮-丙-丁")
    controller = FakeProcessingController()
    manager = MatchQueueManager(
        controller,
        config_factory=lambda: SimpleNamespace(sampling_fps=30, clip_seconds=30.0),
    )
    dialog = MatchQueueDialog(manager, library)
    qtbot.addWidget(dialog)
    dialog.show()
    try:
        assert dialog.table.rowCount() == 2
        assert dialog.table.item(0, 3).text() == "√"
        assert dialog.table.item(0, MATCH_PROGRESS_COLUMN).toolTip() == "100.00%"
        assert dialog.table.cellWidget(0, ACTION_COLUMN).text() == "No Report"
        assert dialog.table.cellWidget(1, ACTION_COLUMN).text() == "Start"
        spin = dialog.table.cellWidget(1, WORKERS_COLUMN)
        assert isinstance(spin, QSpinBox)
        spin.setValue(6)
        write_canonical_annotations(later)
        dialog.refresh_progress()
        assert initial.is_dir()
        assert later.is_dir()
        assert not any(path.name.endswith("=1") for path in library.iterdir())
        assert dialog.table.item(1, 3).text() == "√"
        assert dialog.table.item(1, MATCH_PROGRESS_COLUMN).toolTip() == "100.00%"
        assert dialog.table.cellWidget(1, WORKERS_COLUMN).value() == 6
        assert dialog.table.cellWidget(1, ACTION_COLUMN).text() == "No Report"
    finally:
        dialog.close()
        manager.shutdown()
        QApplication.processEvents()


def test_queue_manager_pause_resume_reorder_and_restore(qtbot, tmp_path: Path) -> None:
    library = tmp_path / "library"
    for name in ("第1轮-甲-乙=0", "第2轮-丙-丁=0", "第3轮-戊-己=0"):
        create_structured_match(library, name)
    matches = scan_match_folders(library)

    def config_factory() -> SimpleNamespace:
        return SimpleNamespace(sampling_fps=30, clip_seconds=30.0)

    state_path = library / MATCH_QUEUE_STATE_FILENAME

    controller = FakeProcessingController()
    manager = MatchQueueManager(
        controller,
        config_factory=config_factory,
        match_root=library,
    )
    assert manager.enqueue(matches[0], workers=2) is True
    assert manager.enqueue(matches[1], workers=5) is True
    assert manager.enqueue(matches[2], workers=7) is True
    assert manager.active_match == matches[0]
    assert [match.folder_name for match in manager.queued_matches] == [
        matches[1].folder_name,
        matches[2].folder_name,
    ]
    data = json.loads(state_path.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["paused"] is False
    assert [entry["folder"] for entry in data["entries"]] == [
        matches[0].folder_name,
        matches[1].folder_name,
        matches[2].folder_name,
    ]
    assert [entry["workers"] for entry in data["entries"]] == [2, 5, 7]

    assert manager.pause_queue() is True
    assert manager.is_queue_paused is True
    assert manager.is_queue_running is False
    assert manager.active_match is None
    assert [match.folder_name for match in manager.queued_matches] == [
        matches[0].folder_name,
        matches[1].folder_name,
        matches[2].folder_name,
    ]
    assert controller.cancel_calls == 1
    controller.finish(False, "Cancelled.")
    QApplication.processEvents()
    assert manager.active_match is None
    assert len(controller.start_calls) == 1
    data = json.loads(state_path.read_text(encoding="utf-8"))
    assert data["paused"] is True
    assert [entry["folder"] for entry in data["entries"]] == [
        matches[0].folder_name,
        matches[1].folder_name,
        matches[2].folder_name,
    ]

    assert manager.start_queue() is True
    assert manager.is_queue_paused is False
    assert manager.active_match == matches[0]
    assert controller.start_calls[-1][0] == matches[0].folder_name
    assert getattr(controller.start_calls[-1][2], "workers", None) == 2
    assert manager.reorder_queue([matches[2].path, matches[1].path]) is True
    assert [match.folder_name for match in manager.queued_matches] == [
        matches[2].folder_name,
        matches[1].folder_name,
    ]
    assert manager.reorder_queue([matches[2].path]) is False
    data = json.loads(state_path.read_text(encoding="utf-8"))
    assert data["paused"] is False
    assert [entry["folder"] for entry in data["entries"]] == [
        matches[0].folder_name,
        matches[2].folder_name,
        matches[1].folder_name,
    ]
    assert [entry["workers"] for entry in data["entries"]] == [2, 7, 5]
    manager.shutdown()

    controller_restored = FakeProcessingController()
    manager_restored = MatchQueueManager(
        controller_restored,
        config_factory=config_factory,
        match_root=library,
    )
    try:
        assert manager_restored.is_queue_paused is False
        assert [match.folder_name for match in manager_restored.queued_matches] == [
            matches[0].folder_name,
            matches[2].folder_name,
            matches[1].folder_name,
        ]
        assert manager_restored.worker_count_for(matches[2]) == 7
        assert manager_restored.worker_count_for(matches[1]) == 5
        qtbot.waitUntil(lambda: len(controller_restored.start_calls) == 1, timeout=3000)
        assert controller_restored.start_calls[-1][0] == matches[0].folder_name
        assert getattr(controller_restored.start_calls[-1][2], "workers", None) == 2
        assert manager_restored.active_match == matches[0]
        assert [match.folder_name for match in manager_restored.queued_matches] == [
            matches[2].folder_name,
            matches[1].folder_name,
        ]
        assert manager_restored.pause_queue() is True
        controller_restored.finish(False, "Cancelled.")
        QApplication.processEvents()
        manager_restored.shutdown()
        manager_restored = None
    finally:
        if manager_restored is not None:
            manager_restored.shutdown()

    controller_paused = FakeProcessingController()
    manager_paused = MatchQueueManager(
        controller_paused,
        config_factory=config_factory,
        match_root=library,
    )
    dialog = MatchQueueDialog(manager_paused, library)
    qtbot.addWidget(dialog)
    try:
        assert manager_paused.is_queue_paused is True
        QApplication.processEvents()
        assert controller_paused.start_calls == []
        assert [match.folder_name for match in manager_paused.queued_matches] == [
            matches[0].folder_name,
            matches[2].folder_name,
            matches[1].folder_name,
        ]
        assert [dialog.queue_list.item(row).text() for row in range(3)] == [
            f"1. {matches[0].folder_name}",
            f"2. {matches[2].folder_name}",
            f"3. {matches[1].folder_name}",
        ]
        spins = {
            dialog.table.item(row, 1).text(): dialog.table.cellWidget(row, WORKERS_COLUMN).value()
            for row in range(dialog.table.rowCount())
        }
        assert spins == {"甲": 2, "丙": 5, "戊": 7}
        assert dialog.queue_toggle_button.text() == "Start Queue"
        assert dialog.queue_toggle_button.isEnabled() is True
        dialog.queue_toggle_button.click()
        QApplication.processEvents()
        assert manager_paused.active_match == matches[0]
        assert controller_paused.start_calls[-1][0] == matches[0].folder_name
        assert getattr(controller_paused.start_calls[-1][2], "workers", None) == 2
        assert [match.folder_name for match in manager_paused.queued_matches] == [
            matches[2].folder_name,
            matches[1].folder_name,
        ]
    finally:
        controller_paused.is_running = False
        dialog.close()
        manager_paused.shutdown()
        QApplication.processEvents()


def test_match_queue_dialog_start_pause_button_and_drag_reorder(qtbot, tmp_path: Path) -> None:
    library = tmp_path / "library"
    for name in ("第1轮-甲-乙=0", "第2轮-丙-丁=0", "第3轮-戊-己=0"):
        create_structured_match(library, name)
    matches = scan_match_folders(library)
    controller = FakeProcessingController()
    manager = MatchQueueManager(
        controller,
        config_factory=lambda: SimpleNamespace(sampling_fps=30, clip_seconds=30.0),
        match_root=library,
    )
    dialog = MatchQueueDialog(manager, library)
    qtbot.addWidget(dialog)
    dialog.show()
    try:
        assert dialog.queue_toggle_button.text() == "Start Queue"
        assert dialog.queue_toggle_button.isEnabled() is False
        assert dialog.queue_list.dragDropMode() == QAbstractItemView.DragDropMode.InternalMove
        assert dialog.queue_list.dragEnabled() is True
        assert dialog.queue_list.acceptDrops() is True
        spin_a = dialog.table.cellWidget(0, WORKERS_COLUMN)
        assert isinstance(spin_a, QSpinBox)
        spin_a.setValue(4)
        dialog.table.cellWidget(0, ACTION_COLUMN).click()
        dialog.table.cellWidget(1, ACTION_COLUMN).click()
        dialog.table.cellWidget(2, ACTION_COLUMN).click()
        QApplication.processEvents()
        assert manager.active_match == matches[0]
        assert [match.folder_name for match in manager.queued_matches] == [
            matches[1].folder_name,
            matches[2].folder_name,
        ]
        assert dialog.queue_toggle_button.text() == "Pause Queue"
        assert dialog.queue_toggle_button.isEnabled() is True
        assert "#f59e0b" in dialog.queue_toggle_button.styleSheet()
        assert dialog.queue_list.count() == 3
        assert dialog.queue_list.item(0).text() == f"Active: {matches[0].folder_name}"
        assert bool(dialog.queue_list.item(0).data(QUEUE_ACTIVE_ROLE)) is True
        active_flags = dialog.queue_list.item(0).flags()
        assert not (active_flags & Qt.ItemFlag.ItemIsDragEnabled)
        waiting_flags = dialog.queue_list.item(1).flags()
        assert waiting_flags & Qt.ItemFlag.ItemIsDragEnabled
        assert waiting_flags & Qt.ItemFlag.ItemIsDropEnabled

        dialog.queue_toggle_button.click()
        QApplication.processEvents()
        assert manager.is_queue_paused is True
        assert manager.active_match is None
        assert controller.cancel_calls == 1
        assert [match.folder_name for match in manager.queued_matches] == [
            matches[0].folder_name,
            matches[1].folder_name,
            matches[2].folder_name,
        ]
        assert dialog.queue_toggle_button.text() == "Start Queue"
        assert dialog.queue_toggle_button.isEnabled() is True
        assert "#16a34a" in dialog.queue_toggle_button.styleSheet()
        assert dialog.queue_list.count() == 3
        assert dialog.queue_list.item(0).text() == f"1. {matches[0].folder_name}"
        controller.finish(False, "Cancelled.")
        QApplication.processEvents()
        assert manager.active_match is None
        assert len(controller.start_calls) == 1

        dialog.queue_toggle_button.click()
        QApplication.processEvents()
        assert manager.is_queue_paused is False
        assert manager.active_match == matches[0]
        assert controller.start_calls[-1][0] == matches[0].folder_name
        assert getattr(controller.start_calls[-1][2], "workers", None) == 4
        assert [match.folder_name for match in manager.queued_matches] == [
            matches[1].folder_name,
            matches[2].folder_name,
        ]
        assert dialog.queue_toggle_button.text() == "Pause Queue"
        assert dialog.queue_list.item(0).text() == f"Active: {matches[0].folder_name}"
        assert dialog.queue_list.item(1).text() == f"1. {matches[1].folder_name}"
        assert dialog.queue_list.item(2).text() == f"2. {matches[2].folder_name}"

        moved = dialog.queue_list.takeItem(2)
        dialog.queue_list.insertItem(1, moved)
        dialog._apply_dragged_queue_order()
        QApplication.processEvents()
        assert [match.folder_name for match in manager.queued_matches] == [
            matches[2].folder_name,
            matches[1].folder_name,
        ]
        assert dialog.queue_list.item(0).text() == f"Active: {matches[0].folder_name}"
        assert dialog.queue_list.item(1).text() == f"1. {matches[2].folder_name}"
        assert dialog.queue_list.item(2).text() == f"2. {matches[1].folder_name}"
        data = json.loads((library / MATCH_QUEUE_STATE_FILENAME).read_text(encoding="utf-8"))
        assert [entry["folder"] for entry in data["entries"]] == [
            matches[0].folder_name,
            matches[2].folder_name,
            matches[1].folder_name,
        ]
    finally:
        manager.shutdown()
        dialog.close()
        QApplication.processEvents()


def test_match_queue_dialog_library_input_browse_and_path_change(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    library_a = tmp_path / "library_a"
    create_structured_match(library_a, "第1轮-甲-乙=0")
    library_b = tmp_path / "library_b"
    create_structured_match(library_b, "第5轮-丙-丁=0")
    library_c = tmp_path / "library_c"
    create_structured_match(library_c, "第2轮-戊-己=0")
    controller = FakeProcessingController()
    manager = MatchQueueManager(
        controller,
        config_factory=lambda: SimpleNamespace(sampling_fps=30, clip_seconds=30.0),
        match_root=library_a,
    )
    dialog = MatchQueueDialog(manager, library_a)
    qtbot.addWidget(dialog)
    dialog.show()
    try:
        assert dialog.library_root == library_a
        assert dialog.library_edit.text() == str(library_a)
        assert dialog.library_edit.isEnabled() is True
        assert dialog.library_browse_button.isEnabled() is True
        changes: list[str] = []
        dialog.libraryRootChanged.connect(changes.append)
        monkeypatch.setattr(
            "app.ui.match_queue_dialog.QFileDialog.getExistingDirectory",
            lambda *_args, **_kwargs: str(library_b),
        )
        dialog.library_browse_button.click()
        QApplication.processEvents()
        assert dialog.library_root == library_b
        assert dialog.library_edit.text() == str(library_b)
        assert dialog.table.rowCount() == 1
        assert dialog.table.item(0, 0).text() == "第5轮"
        assert changes == [str(library_b)]
        assert manager.match_root == library_b
        assert manager._state_path == library_b / MATCH_QUEUE_STATE_FILENAME

        dialog.library_edit.setText(str(library_c))
        dialog.rescan()
        QApplication.processEvents()
        assert dialog.library_root == library_c
        assert dialog.table.rowCount() == 1
        assert dialog.table.item(0, 0).text() == "第2轮"
        assert manager.match_root == library_c
        assert changes == [str(library_b), str(library_c)]

        missing = tmp_path / "missing_library"
        dialog.library_edit.setText(str(missing))
        dialog.rescan()
        QApplication.processEvents()
        assert dialog.table.rowCount() == 0
        assert "not found" in dialog.summary_label.text()
        assert changes == [str(library_b), str(library_c)]
        assert manager.match_root == library_c

        dialog.library_edit.setText("   ")
        dialog.rescan()
        assert dialog.library_edit.text() == str(missing)
        assert "cannot be empty" in dialog.status_label.text()

        dialog.library_edit.setText(str(library_c))
        dialog.rescan()
        QApplication.processEvents()
        dialog.table.cellWidget(0, ACTION_COLUMN).click()
        QApplication.processEvents()
        assert manager.active_match is not None
        assert dialog.library_edit.isEnabled() is False
        assert dialog.library_browse_button.isEnabled() is False
        dialog._browse_library()
        dialog.library_edit.setText(str(library_a))
        dialog.rescan()
        assert dialog.library_root == library_c
        assert dialog.library_edit.text() == str(library_c)
        assert changes == [str(library_b), str(library_c)]
    finally:
        manager.shutdown()
        dialog.close()
        QApplication.processEvents()


def test_main_window_match_library_selection_is_saved_and_restored(
    qtbot, monkeypatch, templates_path: Path, tmp_path: Path
) -> None:
    library_a = tmp_path / "library_a"
    create_structured_match(library_a, "第1轮-甲-乙=0")
    library_b = tmp_path / "library_b"
    create_structured_match(library_b, "第3轮-丙-丁=0")
    settings_path = tmp_path / "settings" / "match_queue_library.json"
    window = MainWindow(templates_path=templates_path, match_library_settings_path=settings_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.match_queue_action.trigger()
        QApplication.processEvents()
        dialog = window.match_queue_dialog
        assert dialog is not None
        assert dialog.library_edit.text() == str(window.match_library_root)
        monkeypatch.setattr(
            "app.ui.match_queue_dialog.QFileDialog.getExistingDirectory",
            lambda *_args, **_kwargs: str(library_a),
        )
        dialog.library_browse_button.click()
        qtbot.waitUntil(
            lambda: window.event_runner.pending_count() == 0 and settings_path.is_file(),
            timeout=5000,
        )
        saved = json.loads(settings_path.read_text(encoding="utf-8"))
        assert saved == {"version": 1, "match_library_root": str(library_a)}
        assert window.match_library_root == library_a
        assert window.match_queue_manager is not None
        assert window.match_queue_manager.match_root == library_a
        assert dialog.table.rowCount() == 1
        assert dialog.table.item(0, 0).text() == "第1轮"
        qtbot.waitUntil(
            lambda: "Match folder library saved" in window.statusBar().currentMessage(),
            timeout=5000,
        )

        dialog.library_edit.setText(str(tmp_path / "missing_library"))
        dialog.rescan()
        QApplication.processEvents()
        assert window.match_library_root == library_a
        assert window.event_runner.pending_count() == 0
        assert json.loads(settings_path.read_text(encoding="utf-8"))["match_library_root"] == str(
            library_a
        )

        dialog.library_edit.setText(str(library_b))
        dialog.rescan()
        qtbot.waitUntil(
            lambda: (
                window.event_runner.pending_count() == 0
                and json.loads(settings_path.read_text(encoding="utf-8"))["match_library_root"]
                == str(library_b)
            ),
            timeout=5000,
        )
        assert window.match_library_root == library_b
        assert dialog.table.item(0, 0).text() == "第3轮"
    finally:
        window.close()
        QApplication.processEvents()

    restored = MainWindow(
        templates_path=templates_path,
        match_library_settings_path=settings_path,
    )
    qtbot.addWidget(restored)
    restored.show()
    try:
        assert restored.match_library_root == library_b
        assert restored.match_queue_manager is not None
        assert restored.match_queue_manager.match_root == library_b
        restored.match_queue_action.trigger()
        QApplication.processEvents()
        restored_dialog = restored.match_queue_dialog
        assert restored_dialog is not None
        assert restored_dialog.library_edit.text() == str(library_b)
        assert restored_dialog.table.rowCount() == 1
        assert restored_dialog.table.item(0, 0).text() == "第3轮"
    finally:
        restored.close()
        QApplication.processEvents()
