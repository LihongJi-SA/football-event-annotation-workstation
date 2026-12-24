from __future__ import annotations

import threading
from pathlib import Path

from app.detection import detection_controller as detection_controller_module
from app.detection.detection_controller import DetectionLoadController
from app.detection.detection_loader import DetectionDataset
from tests.detection_fixtures import sample_reference_frames, write_detection_file


def test_loads_detection_file_on_worker_thread(qtbot, tmp_path: Path) -> None:
    json_path, _ = write_detection_file(tmp_path, sample_reference_frames())
    controller = DetectionLoadController()
    partials: list[DetectionDataset] = []
    loaded: list[DetectionDataset] = []
    failed: list[str] = []
    started: list[str] = []
    controller.partialLoaded.connect(partials.append)
    controller.loaded.connect(loaded.append)
    controller.failed.connect(failed.append)
    controller.loadStarted.connect(started.append)
    try:
        assert controller.is_loading is False
        controller.load_file(str(json_path))
        assert controller.is_loading is True
        qtbot.waitUntil(lambda: len(loaded) >= 1, timeout=5000)
        qtbot.waitUntil(lambda: not controller.is_loading, timeout=5000)
        assert failed == []
        assert started == [str(json_path)]
        assert len(partials) == 1
        assert partials[0].pitch_stabilized is False
        assert loaded[0].pitch_stabilized is True
        assert loaded[0].stats.detection_count == 5
    finally:
        controller.shutdown()


def test_cancel_pending_clears_loading_after_worker_stops(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    json_path, _ = write_detection_file(tmp_path, sample_reference_frames())
    real_loader = detection_controller_module.load_reference_detections
    started = threading.Event()
    release = threading.Event()

    def blocking_loader(path, **kwargs):
        started.set()
        release.wait(5)
        return real_loader(path, **kwargs)

    monkeypatch.setattr(detection_controller_module, "load_reference_detections", blocking_loader)
    controller = DetectionLoadController()
    loaded: list[DetectionDataset] = []
    failed: list[str] = []
    controller.loaded.connect(loaded.append)
    controller.failed.connect(failed.append)
    try:
        controller.load_file(str(json_path))
        qtbot.waitUntil(started.is_set, timeout=5000)
        assert controller.is_loading is True
        controller.cancel_pending()
        release.set()
        qtbot.waitUntil(lambda: not controller.is_loading, timeout=5000)
        qtbot.wait(80)
        assert loaded == []
        assert failed == []
    finally:
        release.set()
        controller.shutdown()


def test_reports_missing_and_malformed_files(qtbot, tmp_path: Path) -> None:
    controller = DetectionLoadController()
    failed: list[str] = []
    loaded: list[DetectionDataset] = []
    controller.failed.connect(failed.append)
    controller.loaded.connect(loaded.append)
    try:
        controller.load_file(str(tmp_path / "missing.json"))
        qtbot.waitUntil(lambda: len(failed) >= 1, timeout=5000)
        assert "not found" in failed[-1].lower()
        assert loaded == []

        broken = tmp_path / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        controller.load_file(str(broken))
        qtbot.waitUntil(lambda: len(failed) >= 2, timeout=5000)
        assert "Cannot read detection JSON" in failed[-1]
        assert loaded == []
    finally:
        controller.shutdown()


def test_stale_load_result_is_dropped(qtbot, tmp_path: Path) -> None:
    valid_path, _ = write_detection_file(tmp_path, sample_reference_frames())
    controller = DetectionLoadController()
    loaded: list[DetectionDataset] = []
    failed: list[str] = []
    controller.loaded.connect(loaded.append)
    controller.failed.connect(failed.append)
    try:
        controller.load_file(str(tmp_path / "missing_first.json"))
        controller.load_file(str(valid_path))
        qtbot.waitUntil(lambda: len(loaded) >= 1, timeout=5000)
        qtbot.wait(100)
        assert len(loaded) == 1
        assert failed == []
    finally:
        controller.shutdown()


def test_shutdown_is_idempotent_and_blocks_new_loads(qtbot, tmp_path: Path) -> None:
    json_path, _ = write_detection_file(tmp_path, sample_reference_frames())
    controller = DetectionLoadController()
    loaded: list[DetectionDataset] = []
    controller.loaded.connect(loaded.append)
    controller.shutdown()
    controller.shutdown()
    controller.load_file(str(json_path))
    qtbot.wait(80)
    assert loaded == []
