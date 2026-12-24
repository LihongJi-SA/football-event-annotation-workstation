from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot


@dataclass(frozen=True, slots=True)
class EventTask:
    task_id: int
    kind: str
    func: Callable[[], Any]


class _EventTaskWorker(QObject):
    succeeded = Signal(int, object)
    failed = Signal(int, str)

    @Slot(object)
    def run(self, task: EventTask) -> None:
        try:
            result = task.func()
        except Exception as exc:
            self.failed.emit(task.task_id, str(exc) or exc.__class__.__name__)
            return
        self.succeeded.emit(task.task_id, result)

    @Slot()
    def shutdown(self) -> None:
        pass


class EventTaskRunner(QObject):
    taskStarted = Signal(int, str)
    taskSucceeded = Signal(int, str, object)
    taskFailed = Signal(int, str, str)

    _taskRequested = Signal(object)
    _shutdownRequested = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._next_id = 0
        self._kinds: dict[int, str] = {}
        self._closed = False
        self._thread = QThread(self)
        self._thread.setObjectName("EventTaskThread")
        self._worker = _EventTaskWorker()
        self._worker.moveToThread(self._thread)
        self._worker.succeeded.connect(self._on_succeeded)
        self._worker.failed.connect(self._on_failed)
        self._taskRequested.connect(self._worker.run)
        self._shutdownRequested.connect(
            self._worker.shutdown, Qt.ConnectionType.BlockingQueuedConnection
        )
        self._thread.start()

    def submit(self, kind: str, func: Callable[[], Any]) -> int | None:
        with self._lock:
            if self._closed:
                return None
            self._next_id += 1
            task_id = self._next_id
            self._kinds[task_id] = kind
        self.taskStarted.emit(task_id, kind)
        self._taskRequested.emit(EventTask(task_id=task_id, kind=kind, func=func))
        return task_id

    def pending_count(self) -> int:
        with self._lock:
            return len(self._kinds)

    @Slot(int, object)
    def _on_succeeded(self, task_id: int, result: Any) -> None:
        with self._lock:
            kind = self._kinds.pop(task_id, None)
        if kind is not None:
            self.taskSucceeded.emit(task_id, kind, result)

    @Slot(int, str)
    def _on_failed(self, task_id: int, message: str) -> None:
        with self._lock:
            kind = self._kinds.pop(task_id, None)
        if kind is not None:
            self.taskFailed.emit(task_id, kind, message)

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if self._thread.isRunning():
            self._shutdownRequested.emit()
            self._thread.quit()
            self._thread.wait(5000)
        with self._lock:
            self._kinds.clear()
