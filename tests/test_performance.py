from __future__ import annotations

import gc
import shutil
import threading
import time
import tracemalloc
from pathlib import Path

import pytest
from PySide6.QtCore import QTimer

from app.annotation.event_controller import EventTaskRunner
from app.annotation.event_model import EventRecord
from app.annotation.event_service import EventService
from app.annotation.schema import load_event_schema
from app.annotation.templates import TemplateManager
from app.core.paths import CONFIG_DIR
from app.video.playback_controller import PlaybackController
from tests.conftest import SYNTHETIC_FRAMES


@pytest.fixture
def schema():
    return load_event_schema()


@pytest.fixture
def service(tmp_path: Path, schema) -> EventService:
    templates_path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", templates_path)
    return EventService.open(
        tmp_path / "performance.sqlite",
        schema=schema,
        templates=TemplateManager(schema, templates_path),
        project_name="Performance",
    )


def valid_pass(**overrides) -> EventRecord:
    values = dict(
        half=1,
        match_time_ms=20_000,
        event_type="pass",
        team=1,
        from_player=7,
        from_x=20.0,
        from_y=30.0,
    )
    values.update(overrides)
    return EventRecord(**values)


def test_event_save_undo_redo_meet_local_targets(service: EventService) -> None:
    warmup = service.create_event(valid_pass())
    service.update_event(
        warmup.with_metadata(from_player=8), expected_record_version=warmup.record_version
    )
    service.undo()
    service.redo()

    create_times: list[float] = []
    for index in range(10):
        started = time.perf_counter()
        service.create_event(valid_pass(match_time_ms=30_000 + index * 1000))
        create_times.append((time.perf_counter() - started) * 1000.0)

    current = service.events[-1]
    update_times: list[float] = []
    for index in range(10):
        started = time.perf_counter()
        current = service.update_event(
            current.with_metadata(from_player=8 + (index % 10)),
            expected_record_version=current.record_version,
        )
        update_times.append((time.perf_counter() - started) * 1000.0)

    undo_times: list[float] = []
    for _ in range(5):
        started = time.perf_counter()
        service.undo()
        undo_times.append((time.perf_counter() - started) * 1000.0)

    redo_times: list[float] = []
    for _ in range(5):
        started = time.perf_counter()
        service.redo()
        redo_times.append((time.perf_counter() - started) * 1000.0)

    assert sum(create_times) / len(create_times) < 50.0
    assert sum(update_times) / len(update_times) < 50.0
    assert sum(undo_times) / len(undo_times) < 50.0
    assert sum(redo_times) / len(redo_times) < 50.0


def test_cached_frame_display_and_repeated_navigation_meet_targets(
    qtbot, synthetic_video: Path
) -> None:
    controller = PlaybackController()
    frames = []
    latencies: list[float] = []
    marker = [0.0]

    def on_frame(presentation) -> None:
        frames.append(presentation)
        latencies.append((time.perf_counter() - marker[0]) * 1000.0)

    controller.frameDisplayed.connect(on_frame)
    try:
        controller.open_video(str(synthetic_video))
        qtbot.waitUntil(lambda: controller.metadata is not None and len(frames) >= 1, timeout=5000)

        cached_latencies: list[float] = []
        for _ in range(3):
            frames.clear()
            latencies.clear()
            marker[0] = time.perf_counter()
            controller.seek_to_frame(0)
            qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)
            cached_latencies.append(latencies[-1])
        assert sum(cached_latencies) / len(cached_latencies) < 100.0

        cache = controller.frame_cache
        for index in range(12):
            target = (index * 7) % SYNTHETIC_FRAMES
            frames.clear()
            controller.seek_to_frame(target)
            qtbot.waitUntil(
                lambda target=target: bool(frames) and frames[-1].frame.index == target,
                timeout=5000,
            )
            delta = 1 if target < SYNTHETIC_FRAMES - 1 else -1
            expected = target + delta
            frames.clear()
            controller.step_frames(delta)
            qtbot.waitUntil(
                lambda expected=expected: bool(frames) and frames[-1].frame.index == expected,
                timeout=5000,
            )
            assert len(cache) <= cache.max_frames
            assert cache.bytes_used <= cache.max_bytes
        assert len(cache) <= 12
    finally:
        controller.shutdown()


def test_long_annotation_session_memory_stays_bounded(service: EventService) -> None:
    service.create_event(valid_pass())
    tracemalloc.start()
    try:
        gc.collect()
        baseline = tracemalloc.get_traced_memory()[0]
        for index in range(60):
            current = service.events[-1]
            service.update_event(
                current.with_metadata(from_player=8 + (index % 10)),
                expected_record_version=current.record_version,
            )
            service.undo()
            service.redo()
        gc.collect()
        current_bytes = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()

    assert current_bytes - baseline < 512 * 1024
    assert service.event_count() == 1
    assert len(service.history()) == 1 + 60


def test_background_work_does_not_block_gui_timer(qtbot) -> None:
    runner = EventTaskRunner()
    ticks: list[int] = []
    timer = QTimer()
    timer.setInterval(10)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start()
    started = threading.Event()
    release = threading.Event()
    results: list[str] = []

    def slow_task() -> str:
        started.set()
        release.wait(2.0)
        return "done"

    runner.taskSucceeded.connect(lambda _tid, _kind, result: results.append(result))
    task_id = runner.submit("slow", slow_task)
    try:
        assert task_id is not None
        qtbot.waitUntil(started.is_set, timeout=2000)
        qtbot.waitUntil(lambda: len(ticks) >= 3, timeout=2000)
        assert results == []
        release.set()
        qtbot.waitUntil(lambda: results == ["done"], timeout=2000)
    finally:
        release.set()
        timer.stop()
        runner.shutdown()
