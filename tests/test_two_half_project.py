from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app.annotation.event_service import EventService
from app.core.paths import CONFIG_DIR
from app.detection.project_assets import (
    discover_project_videos,
    find_project_detection,
)
from app.main_window import MainWindow
from tests.detection_fixtures import reference_frame, write_detection_file


@pytest.fixture
def templates_path(tmp_path: Path) -> Path:
    path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", path)
    return path


def make_structured_project(
    tmp_path: Path, synthetic_video: Path
) -> tuple[Path, Path, Path, Path, Path, Path]:
    root = tmp_path / "match"
    videos = root / "input" / "videos"
    videos.mkdir(parents=True)
    (root / "output").mkdir(parents=True)
    first_video = videos / "match_first_half.mp4"
    second_video = videos / "match_second_half.mp4"
    shutil.copy(synthetic_video, first_video)
    shutil.copy(synthetic_video, second_video)
    first_raw, _ = write_detection_file(
        root / "output" / "annotation" / "first_half",
        {0: reference_frame({}, time="00:00")},
    )
    second_raw, _ = write_detection_file(
        root / "output" / "annotation" / "second_half",
        {0: reference_frame({}, time="45:00")},
    )
    db_path = root / "input" / "events" / "project.sqlite"
    db_path.parent.mkdir(parents=True)
    EventService.open(db_path, project_name="Match")
    return root, db_path, first_video, second_video, first_raw, second_raw


def test_two_half_video_and_detection_discovery(tmp_path: Path) -> None:
    root = tmp_path / "chinese_match"
    videos = root / "input" / "videos"
    videos.mkdir(parents=True)
    (root / "output").mkdir()
    first = videos / "第二轮-上半场.mp4"
    second = videos / "第二轮-下半场.mp4"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    assert discover_project_videos(root) == {1: first, 2: second}

    first_raw, _ = write_detection_file(
        root / "output" / "annotation" / "first_half",
        {0: reference_frame({})},
    )
    second_raw, _ = write_detection_file(
        root / "output" / "annotation" / "second_half",
        {0: reference_frame({})},
    )
    assert find_project_detection(root, half=1) == first_raw
    assert find_project_detection(root, half=2) == second_raw

    only_second = tmp_path / "only_second"
    write_detection_file(
        only_second / "output" / "annotation" / "second_half",
        {0: reference_frame({})},
    )
    (only_second / "input").mkdir(parents=True)
    assert find_project_detection(only_second, half=1) is None
    assert find_project_detection(only_second, half=2) is not None

    fallback = tmp_path / "fallback"
    fallback_videos = fallback / "input" / "videos"
    fallback_videos.mkdir(parents=True)
    (fallback / "output").mkdir()
    first_fallback = fallback_videos / "part_a.mp4"
    second_fallback = fallback_videos / "part_b.mp4"
    first_fallback.write_bytes(b"a")
    second_fallback.write_bytes(b"b")
    assert discover_project_videos(fallback) == {
        1: first_fallback,
        2: second_fallback,
    }


def test_structured_project_switches_half_video_detections_and_workspace(
    qtbot,
    templates_path: Path,
    tmp_path: Path,
    synthetic_video: Path,
) -> None:
    (
        _root,
        db_path,
        first_video,
        second_video,
        first_raw,
        second_raw,
    ) = make_structured_project(tmp_path, synthetic_video)
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        qtbot.waitUntil(
            lambda: (
                window.event_service is not None
                and window._metadata is not None
                and Path(window._metadata.path).resolve() == first_video.resolve()
                and window._current_presentation is not None
                and window._current_presentation.frame.index == 0
                and window.detection_dataset is not None
                and Path(window.detection_dataset.source_path).resolve() == first_raw.resolve()
            ),
            timeout=5000,
        )
        assert window.workspace_warnings == ()
        assert window._timeline.half == 1
        assert window._timeline.anchor_ms == 0
        assert window.half_combo.currentText() == "1"
        duration_ms = window.timeline_widget.duration_ms
        assert duration_ms > 0
        assert window.timeline_widget.processed_ranges_ms == ((0, duration_ms),)

        window.controller.seek_to_frame(15)
        qtbot.waitUntil(
            lambda: (
                window._current_presentation is not None
                and window._current_presentation.frame.index == 15
                and window.frame_label.text() == "Frame 15"
            ),
            timeout=5000,
        )
        window.set_anchor_ms(1000)

        window.set_half(2)
        qtbot.waitUntil(
            lambda: (
                window._metadata is not None
                and Path(window._metadata.path).resolve() == second_video.resolve()
                and window._current_presentation is not None
                and window._current_presentation.frame.index == 0
                and window.detection_dataset is not None
                and Path(window.detection_dataset.source_path).resolve() == second_raw.resolve()
                and window._timeline.half == 2
                and window._timeline.anchor_ms == 2_700_000
            ),
            timeout=5000,
        )
        assert window.half_combo.currentText() == "2"
        assert window.half_label.text() == "Half 2"
        assert window.anchor_edit.text() == "45:00"
        assert window.frame_label.text() == "Frame 0"
        assert window._workspace_video_path == str(second_video)
        assert window._workspace_detection_path == str(second_raw)
        duration_ms = window.timeline_widget.duration_ms
        assert duration_ms > 0
        assert window.timeline_widget.processed_ranges_ms == ((0, duration_ms),)

        window.set_anchor_ms(2_745_000)
        window.controller.seek_to_frame(20)
        qtbot.waitUntil(
            lambda: (
                window._current_presentation is not None
                and window._current_presentation.frame.index == 20
                and window.frame_label.text() == "Frame 20"
            ),
            timeout=5000,
        )

        window.set_half(1)
        qtbot.waitUntil(
            lambda: (
                window._metadata is not None
                and Path(window._metadata.path).resolve() == first_video.resolve()
                and window._current_presentation is not None
                and window._current_presentation.frame.index == 15
                and window.detection_dataset is not None
                and Path(window.detection_dataset.source_path).resolve() == first_raw.resolve()
                and window._timeline.half == 1
                and window._timeline.anchor_ms == 1000
            ),
            timeout=5000,
        )
        assert window.half_label.text() == "Half 1"
        assert window.anchor_edit.text() == "00:01"
        assert window.frame_label.text() == "Frame 15"
        assert window._workspace_video_path == str(first_video)
        assert window._workspace_detection_path == str(first_raw)

        window.set_half(2)
        qtbot.waitUntil(
            lambda: (
                window._metadata is not None
                and Path(window._metadata.path).resolve() == second_video.resolve()
                and window._current_presentation is not None
                and window._current_presentation.frame.index == 20
                and window.detection_dataset is not None
                and Path(window.detection_dataset.source_path).resolve() == second_raw.resolve()
                and window._timeline.half == 2
                and window._timeline.anchor_ms == 2_745_000
            ),
            timeout=5000,
        )
        assert window.anchor_edit.text() == "45:45"
        assert window.frame_label.text() == "Frame 20"

        window.flush_workspace_state()
        assert window.event_service is not None
        stored = window.event_service.workspace_state()
        assert stored is not None
        assert stored["video_half"] == 2
        assert stored["anchor_ms"] == 2_745_000
        assert stored["frame_index"] == 20
        assert stored["video_path"] == str(second_video)
        assert stored["detection_path"] == str(second_raw)
        assert stored["half_states"]["1"] == {
            "anchor_ms": 1000,
            "frame_index": 15,
            "elapsed_ms": 500,
            "video_path": str(first_video),
            "detection_path": str(first_raw),
        }
        assert stored["half_states"]["2"]["anchor_ms"] == 2_745_000
        assert stored["half_states"]["2"]["frame_index"] == 20
        assert stored["half_states"]["2"]["video_path"] == str(second_video)
        assert stored["half_states"]["2"]["detection_path"] == str(second_raw)
    finally:
        window.close()
        QApplication.processEvents()

    reopened = MainWindow(templates_path=templates_path)
    qtbot.addWidget(reopened)
    reopened.show()
    try:
        reopened.open_project_path(db_path)
        qtbot.waitUntil(
            lambda: (
                reopened.event_service is not None
                and reopened._metadata is not None
                and Path(reopened._metadata.path).resolve() == second_video.resolve()
                and reopened._current_presentation is not None
                and reopened._current_presentation.frame.index == 20
                and reopened.detection_dataset is not None
                and Path(reopened.detection_dataset.source_path).resolve() == second_raw.resolve()
                and reopened._timeline.half == 2
                and reopened._timeline.anchor_ms == 2_745_000
            ),
            timeout=5000,
        )
        assert reopened.workspace_warnings == ()
        assert reopened.half_combo.currentText() == "2"
        assert reopened.anchor_edit.text() == "45:45"
        assert reopened.frame_label.text() == "Frame 20"

        reopened.set_half(1)
        qtbot.waitUntil(
            lambda: (
                reopened._metadata is not None
                and Path(reopened._metadata.path).resolve() == first_video.resolve()
                and reopened._current_presentation is not None
                and reopened._current_presentation.frame.index == 15
                and reopened.detection_dataset is not None
                and Path(reopened.detection_dataset.source_path).resolve() == first_raw.resolve()
                and reopened._timeline.half == 1
                and reopened._timeline.anchor_ms == 1000
            ),
            timeout=5000,
        )
        assert reopened.workspace_warnings == ()
        assert reopened.half_label.text() == "Half 1"
        assert reopened.anchor_edit.text() == "00:01"
        assert reopened.frame_label.text() == "Frame 15"
        assert reopened._workspace_video_path == str(first_video)
        assert reopened._workspace_detection_path == str(first_raw)
    finally:
        reopened.close()
        QApplication.processEvents()
