from __future__ import annotations

import threading
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot

from app.detection.detection_loader import (
    DetectionDataset,
    DetectionLoadCancelled,
    load_reference_detections,
)


class _LoadGate:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest = 0
        self._closed = False

    def begin(self) -> int | None:
        with self._lock:
            if self._closed:
                return None
            self._latest += 1
            return self._latest

    def is_current(self, request_id: int) -> bool:
        with self._lock:
            return not self._closed and request_id == self._latest

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._latest += 1


class _DetectionLoadWorker(QObject):
    partialLoaded = Signal(int, object)
    loaded = Signal(int, object)
    failed = Signal(int, str)
    finished = Signal(int)

    def __init__(self, gate: _LoadGate) -> None:
        super().__init__()
        self._gate = gate

    @Slot(int, str, str)
    def load(self, request_id: int, path: str, metadata_path: str) -> None:
        try:
            if not self._gate.is_current(request_id):
                return

            def emit_partial(dataset: DetectionDataset) -> None:
                if self._gate.is_current(request_id):
                    self.partialLoaded.emit(request_id, dataset)

            try:
                dataset = load_reference_detections(
                    path,
                    metadata_path=metadata_path or None,
                    on_partial=emit_partial,
                    should_cancel=lambda: not self._gate.is_current(request_id),
                )
            except DetectionLoadCancelled:
                return
            except Exception as exc:
                if self._gate.is_current(request_id):
                    self.failed.emit(request_id, str(exc))
                return
            if not self._gate.is_current(request_id):
                return
            self.loaded.emit(request_id, dataset)
        finally:
            self.finished.emit(request_id)

    @Slot()
    def shutdown(self) -> None:
        pass


class DetectionLoadController(QObject):
    loadStarted = Signal(str)
    partialLoaded = Signal(object)
    loaded = Signal(object)
    failed = Signal(str)

    _loadRequested = Signal(int, str, str)
    _shutdownRequested = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._gate = _LoadGate()
        self._closed = False
        self._active_request: int | None = None
        self._thread = QThread(self)
        self._thread.setObjectName("DetectionLoadThread")
        self._worker = _DetectionLoadWorker(self._gate)
        self._worker.moveToThread(self._thread)
        self._worker.partialLoaded.connect(self._on_worker_partial_loaded)
        self._worker.loaded.connect(self._on_worker_loaded)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.finished.connect(self._on_worker_finished)
        self._loadRequested.connect(self._worker.load)
        self._shutdownRequested.connect(
            self._worker.shutdown, Qt.ConnectionType.BlockingQueuedConnection
        )
        self._thread.start()

    @property
    def is_loading(self) -> bool:
        return self._active_request is not None

    def load_file(self, path: str, metadata_path: str | None = None) -> None:
        if self._closed:
            return
        request_id = self._gate.begin()
        if request_id is None:
            return
        self._active_request = request_id
        self.loadStarted.emit(str(path))
        self._loadRequested.emit(
            request_id,
            str(path),
            str(metadata_path) if metadata_path else "",
        )

    def cancel_pending(self) -> None:
        if self._closed:
            return
        self._gate.begin()

    @Slot(int, object)
    def _on_worker_partial_loaded(self, request_id: int, dataset: Any) -> None:
        if (
            self._gate.is_current(request_id)
            and isinstance(dataset, DetectionDataset)
            and not dataset.pitch_stabilized
        ):
            self.partialLoaded.emit(dataset)

    @Slot(int, object)
    def _on_worker_loaded(self, request_id: int, dataset: Any) -> None:
        if self._gate.is_current(request_id) and isinstance(dataset, DetectionDataset):
            if self._active_request == request_id:
                self._active_request = None
            self.loaded.emit(dataset)

    @Slot(int, str)
    def _on_worker_failed(self, request_id: int, message: str) -> None:
        if self._gate.is_current(request_id):
            if self._active_request == request_id:
                self._active_request = None
            self.failed.emit(message)

    @Slot(int)
    def _on_worker_finished(self, request_id: int) -> None:
        if self._active_request == request_id:
            self._active_request = None

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._gate.close()
        if self._thread.isRunning():
            self._shutdownRequested.emit()
            self._thread.quit()
            self._thread.wait(5000)
