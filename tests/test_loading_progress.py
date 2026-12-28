from __future__ import annotations

import shutil
import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app.annotation.event_service import EventService
from app.core.paths import CONFIG_DIR
from app.detection import detection_controller as detection_controller_module
from app.detection import detection_loader as detection_loader_module
from app.detection.pitch_stabilizer import PitchStabilizer as RealPitchStabilizer
from app.main_window import MainWindow
from app.ui.loading_overlay import (
    LOADING_STAGE_ACTIVE,
    LOADING_STAGE_DONE,
    LOADING_STAGE_FAILED,
    LOADING_STAGE_PENDING,
    LOADING_STAGE_SKIPPED,
    PROJECT_LOADING_STAGES,
    ProjectLoadingOverlay,
)
from tests.detection_fixtures import (
    detection_entry,
    reference_frame,
    write_detection_file,
)
from tests.test_pitch_homography import affine_keypoints


@pytest.fixture
def templates_path(tmp_path: Path) -> Path:
    path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", path)
    return path


def test_loading_overlay_stages_progress_and_paints(qtbot) -> None:
    overlay = ProjectLoadingOverlay()
    qtbot.addWidget(overlay)
    overlay.resize(480, 320)
    overlay.start("Opening project", "Match")
    assert overlay.active is True
    assert overlay.title == "Opening project"
    assert overlay.subtitle == "Match"
    assert tuple(stage.key for stage in overlay.stages) == tuple(
        key for key, _label in PROJECT_LOADING_STAGES
    )
    assert all(stage.status == LOADING_STAGE_PENDING for stage in overlay.stages)
    assert overlay.progress_fraction() == 0.0
    overlay.set_stage("database", LOADING_STAGE_ACTIVE, "Opening database...")
    assert overlay.active_stage_key() == "database"
    assert overlay.progress_fraction() == pytest.approx(0.35 / len(overlay.stages))
    overlay.set_stage("database", LOADING_STAGE_DONE, "Ready")
    overlay.set_stage("events", LOADING_STAGE_DONE, "12 event(s)")
    overlay.set_stage("history", LOADING_STAGE_ACTIVE, "Loading history...")
    assert overlay.stage_status("events") == LOADING_STAGE_DONE
    assert overlay.stage_detail("events") == "12 event(s)"
    assert overlay.active_stage_key() == "history"
    assert overlay.progress_fraction() == pytest.approx(2.35 / len(overlay.stages))
    for key, _label in PROJECT_LOADING_STAGES:
        overlay.set_stage(key, LOADING_STAGE_DONE, "Loaded")
    assert overlay.progress_fraction() == pytest.approx(1.0)
    overlay.show()
    QApplication.processEvents()
    image = overlay.grab().toImage()
    assert not image.isNull()
    assert image.width() == overlay.width()
    assert image.height() == overlay.height()
    overlay.set_stage("video", LOADING_STAGE_FAILED, "Cannot decode video")
    assert overlay.stage_status("video") == LOADING_STAGE_FAILED
    assert overlay.stage_detail("video") == "Cannot decode video"
    overlay.finish()
    assert overlay.active is False
    assert overlay.isHidden()
    with pytest.raises(KeyError):
        overlay.set_stage("unknown", LOADING_STAGE_DONE)
    with pytest.raises(ValueError):
        overlay.set_stage("video", "unknown")


def test_event_service_open_reports_progress_stages(tmp_path: Path) -> None:
    stages: list[str] = []
    service = EventService.open(tmp_path / "progress.sqlite", progress=stages.append)
    assert service.project.name == "Untitled project"
    assert stages == ["events", "history"]
    deferred_stages: list[str] = []
    deferred = EventService.open(
        tmp_path / "deferred.sqlite",
        progress=deferred_stages.append,
        load_events=False,
    )
    assert deferred.project.name == "Untitled project"
    assert deferred_stages == ["history"]
    assert deferred.event_count() == 0
    assert deferred.reload_events() == ()


def test_loading_stage_reported_from_worker_thread_updates_overlay(
    qtbot, templates_path: Path
) -> None:
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        generation = window._begin_project_loading("Worker")
        overlay = window.video_canvas.loading_overlay
        assert overlay.stage_status("database") == LOADING_STAGE_ACTIVE
        worker = threading.Thread(
            target=lambda: window.loadingStageReported.emit(generation, "events")
        )
        worker.start()
        worker.join(2)
        QApplication.processEvents()
        assert overlay.stage_status("database") == LOADING_STAGE_ACTIVE
        assert overlay.stage_status("events") == LOADING_STAGE_PENDING
        history_worker = threading.Thread(
            target=lambda: window.loadingStageReported.emit(generation, "history")
        )
        history_worker.start()
        history_worker.join(2)
        qtbot.waitUntil(
            lambda: overlay.stage_status("history") == LOADING_STAGE_ACTIVE,
            timeout=3000,
        )
        assert overlay.stage_status("database") == LOADING_STAGE_DONE
        assert overlay.stage_status("events") == LOADING_STAGE_PENDING
        stale_worker = threading.Thread(
            target=lambda: window.loadingStageReported.emit(generation - 1, "history")
        )
        stale_worker.start()
        stale_worker.join(2)
        QApplication.processEvents()
        assert overlay.stage_status("history") == LOADING_STAGE_ACTIVE
        assert overlay.stage_status("events") == LOADING_STAGE_PENDING
        window._finish_project_loading()
        assert overlay.active is False
    finally:
        window.close()
        QApplication.processEvents()


def test_project_open_overlay_shows_stages_until_video_annotation_and_formation_complete(
    qtbot,
    templates_path: Path,
    tmp_path: Path,
    synthetic_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "match"
    videos = root / "input" / "videos"
    videos.mkdir(parents=True)
    shutil.copy(synthetic_video, videos / "match_first_half.mp4")
    annotation_dir = root / "output" / "annotation" / "first_half"
    annotation_dir.mkdir(parents=True)
    json_path, _ = write_detection_file(
        annotation_dir,
        {0: reference_frame({}, time="00:00")},
    )
    db_path = root / "data" / "project.sqlite"
    db_path.parent.mkdir(parents=True)
    EventService.open(db_path, project_name="Match")

    release_detection = threading.Event()
    original_loader = detection_controller_module.load_reference_detections

    def gated_loader(*args, **kwargs):
        release_detection.wait(5)
        return original_loader(*args, **kwargs)

    monkeypatch.setattr(detection_controller_module, "load_reference_detections", gated_loader)
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        overlay = window.video_canvas.loading_overlay
        assert overlay.active is True
        assert overlay.title == "Opening project"
        assert overlay.subtitle == "match"
        assert overlay.geometry() == window.video_canvas.rect()
        assert overlay.stage_status("database") == LOADING_STAGE_ACTIVE
        assert overlay.stage_status("events") == LOADING_STAGE_PENDING
        assert overlay.stage_status("history") == LOADING_STAGE_PENDING
        assert overlay.stage_status("video") == LOADING_STAGE_PENDING
        assert overlay.stage_status("annotation") == LOADING_STAGE_PENDING
        assert overlay.stage_status("formation") == LOADING_STAGE_PENDING
        qtbot.waitUntil(
            lambda: (
                window.event_service is not None
                and overlay.stage_status("database") == LOADING_STAGE_DONE
                and overlay.stage_status("events") == LOADING_STAGE_PENDING
                and overlay.stage_status("history") == LOADING_STAGE_DONE
                and overlay.stage_status("video") == LOADING_STAGE_DONE
                and overlay.stage_status("annotation") == LOADING_STAGE_ACTIVE
                and overlay.stage_status("formation") == LOADING_STAGE_DONE
            ),
            timeout=5000,
        )
        assert overlay.active is True
        assert overlay.isVisible() is True
        assert "raw_coordinates.json" in (overlay.stage_detail("annotation") or "")
        assert 0.0 < overlay.progress_fraction() < 1.0
        assert window._workspace_detection_path == str(json_path)
        release_detection.set()
        qtbot.waitUntil(lambda: not overlay.active, timeout=5000)
        assert overlay.stage_status("annotation") == LOADING_STAGE_DONE
        assert overlay.stage_status("events") == LOADING_STAGE_DONE
        assert overlay.isHidden() is True
        assert window.detection_dataset is not None
    finally:
        release_detection.set()
        window.close()
        QApplication.processEvents()


def test_project_open_overlay_hides_when_raw_annotation_loads_before_stabilization(
    qtbot,
    templates_path: Path,
    tmp_path: Path,
    synthetic_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "slow-stabilization"
    videos = root / "input" / "videos"
    videos.mkdir(parents=True)
    shutil.copy(synthetic_video, videos / "match_first_half.mp4")
    annotation_dir = root / "output" / "annotation" / "first_half"
    annotation_dir.mkdir(parents=True)
    json_path, _ = write_detection_file(
        annotation_dir,
        {
            0: reference_frame(
                {"Ball": {7: detection_entry(280, 122, 320, 182, pitch=(10.0, 10.0))}},
                keypoints=affine_keypoints(),
            )
        },
    )
    db_path = root / "data" / "project.sqlite"
    db_path.parent.mkdir(parents=True)
    EventService.open(db_path, project_name="Slow stabilization")
    started = threading.Event()
    release = threading.Event()

    class SlowPitchStabilizer:
        def __init__(self, detection_fps: float | None = None) -> None:
            self._inner = RealPitchStabilizer(detection_fps=detection_fps)

        def update(self, *args, **kwargs):
            started.set()
            release.wait(5)
            return self._inner.update(*args, **kwargs)

        def backfilled(self):
            return self._inner.backfilled()

    monkeypatch.setattr(detection_loader_module, "PitchStabilizer", SlowPitchStabilizer)
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        overlay = window.video_canvas.loading_overlay
        qtbot.waitUntil(
            lambda: started.is_set() and not overlay.active,
            timeout=5000,
        )
        assert overlay.stage_status("database") == LOADING_STAGE_DONE
        assert overlay.stage_status("video") == LOADING_STAGE_DONE
        assert overlay.stage_status("annotation") == LOADING_STAGE_DONE
        assert "stabiliz" in (overlay.stage_detail("annotation") or "").lower()
        assert overlay.stage_status("formation") == LOADING_STAGE_DONE
        assert overlay.stage_status("events") == LOADING_STAGE_DONE
        assert overlay.isHidden() is True
        assert window._loading_expected_detection_path is None
        assert window.detection_dataset is not None
        assert window.detection_dataset.pitch_stabilized is False
        assert "stabilizing pitch coordinates" in window.statusBar().currentMessage()
        assert window._workspace_detection_path == str(json_path)
        release.set()
        qtbot.waitUntil(
            lambda: (
                window.detection_dataset is not None
                and window.detection_dataset.pitch_stabilized is True
            ),
            timeout=5000,
        )
        assert overlay.active is False
        assert overlay.isHidden() is True
        assert "Loaded detections" in window.statusBar().currentMessage()
    finally:
        release.set()
        window.close()
        QApplication.processEvents()


def test_project_open_marks_missing_video_and_annotation_skipped_and_hides_overlay(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    db_path = tmp_path / "empty.sqlite"
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        overlay = window.video_canvas.loading_overlay
        assert overlay.active is True
        qtbot.waitUntil(
            lambda: window.event_service is not None and not overlay.active, timeout=5000
        )
        assert overlay.stage_status("database") == LOADING_STAGE_DONE
        assert overlay.stage_status("events") == LOADING_STAGE_DONE
        assert overlay.stage_status("history") == LOADING_STAGE_DONE
        assert overlay.stage_status("video") == LOADING_STAGE_SKIPPED
        assert overlay.stage_detail("video") == "No video"
        assert overlay.stage_status("annotation") == LOADING_STAGE_SKIPPED
        assert overlay.stage_detail("annotation") == "No annotation file"
        assert overlay.stage_status("formation") == LOADING_STAGE_DONE
        assert overlay.active is False
        assert overlay.isHidden() is True
    finally:
        window.close()
        QApplication.processEvents()


def test_project_open_failure_marks_stage_failed_and_hides_overlay(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    directory_as_db = tmp_path / "not-a-database.sqlite"
    directory_as_db.mkdir()
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(directory_as_db)
        overlay = window.video_canvas.loading_overlay
        assert overlay.active is True
        qtbot.waitUntil(
            lambda: (
                not overlay.active and "Project open failed" in window.statusBar().currentMessage()
            ),
            timeout=5000,
        )
        assert overlay.stage_status("database") == LOADING_STAGE_FAILED
        assert overlay.stage_status("video") == LOADING_STAGE_SKIPPED
        assert overlay.stage_detail("video") == "Cancelled"
        assert overlay.isHidden() is True
    finally:
        window.close()
        QApplication.processEvents()


def test_project_open_video_failure_marks_video_failed_and_hides_overlay(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    root = tmp_path / "broken"
    videos = root / "input" / "videos"
    videos.mkdir(parents=True)
    (root / "output").mkdir(parents=True)
    (videos / "match_first_half.mp4").write_bytes(b"not a video")
    db_path = root / "data" / "project.sqlite"
    db_path.parent.mkdir(parents=True)
    EventService.open(db_path, project_name="Broken")
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        overlay = window.video_canvas.loading_overlay
        qtbot.waitUntil(
            lambda: window.event_service is not None and not overlay.active, timeout=5000
        )
        assert overlay.stage_status("video") == LOADING_STAGE_FAILED
        assert overlay.stage_detail("video")
        assert overlay.stage_status("annotation") == LOADING_STAGE_SKIPPED
        assert overlay.stage_status("events") == LOADING_STAGE_DONE
        assert overlay.isHidden() is True
    finally:
        window.close()
        QApplication.processEvents()
