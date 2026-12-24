from __future__ import annotations

import threading
from collections.abc import Callable

from PySide6.QtCore import QObject, QThread, Signal

from app.processing.live_pipeline import (
    PipelineConfig,
    ProcessSlot,
    process_live_project,
)


class _ProcessingThread(QThread):
    progress = Signal(str)
    annotationsUpdated = Signal(int, str)
    rateUpdated = Signal(float)
    etaUpdated = Signal(float)
    workFinished = Signal(bool, str)

    def __init__(
        self,
        project_root: str,
        active_half: int,
        config: PipelineConfig | None,
        playback_active: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__()
        self._project_root = project_root
        self._active_half = active_half
        self._config = config
        self._playback_active = playback_active
        self._cancel_event = threading.Event()
        self._process_slot = ProcessSlot()

    def run(self) -> None:
        try:
            result = process_live_project(
                self._project_root,
                self._active_half,
                config=self._config,
                on_progress=self.progress.emit,
                on_annotations_updated=self.annotationsUpdated.emit,
                on_rate=self.rateUpdated.emit,
                on_eta=self.etaUpdated.emit,
                cancel_event=self._cancel_event,
                process_slot=self._process_slot,
                playback_active=self._playback_active,
            )
            self.workFinished.emit(result.ok, result.message)
        except Exception as exc:
            self.workFinished.emit(False, str(exc))

    def request_cancel(self) -> None:
        self._cancel_event.set()
        self._process_slot.terminate()


class LiveProcessingController(QObject):
    started = Signal()
    progress = Signal(str)
    annotationsUpdated = Signal(int, str)
    rateUpdated = Signal(float)
    etaUpdated = Signal(float)
    finished = Signal(bool, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._thread: _ProcessingThread | None = None
        self._running = False
        self._pending_result: tuple[bool, str] | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    def start(
        self,
        project_root: str,
        active_half: int = 1,
        config: PipelineConfig | None = None,
        playback_active: Callable[[], bool] | None = None,
    ) -> bool:
        if self._running:
            return False
        if self._thread is not None and self._thread.isRunning():
            self._thread.wait(1000)
        self._pending_result = None
        self._thread = _ProcessingThread(project_root, active_half, config, playback_active)
        self._thread.progress.connect(self.progress.emit)
        self._thread.annotationsUpdated.connect(self.annotationsUpdated.emit)
        self._thread.rateUpdated.connect(self.rateUpdated.emit)
        self._thread.etaUpdated.connect(self.etaUpdated.emit)
        self._thread.workFinished.connect(self._on_work_finished)
        self._thread.finished.connect(self._on_thread_finished)
        self._running = True
        self.started.emit()
        self._thread.start()
        return True

    def cancel(self) -> None:
        thread = self._thread
        if thread is not None and thread.isRunning():
            thread.request_cancel()

    def shutdown(self, timeout_ms: int = 8000) -> None:
        thread = self._thread
        if thread is None:
            return
        if thread.isRunning():
            thread.request_cancel()
            thread.wait(timeout_ms)
        thread.deleteLater()
        self._running = False
        self._thread = None
        self._pending_result = None

    def _on_work_finished(self, ok: bool, message: str) -> None:
        if self.sender() is not self._thread:
            return
        self._pending_result = (ok, message)

    def _on_thread_finished(self) -> None:
        if self.sender() is not self._thread:
            return
        self._running = False
        thread = self._thread
        if thread is not None:
            thread.deleteLater()
        self._thread = None
        result = self._pending_result
        self._pending_result = None
        if result is not None:
            self.finished.emit(result[0], result[1])
