from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.history.history_repository import HistoryRecord
from app.ui.responsive import fit_dialog_size


def _format_timestamp(value: str) -> str:
    text = value.replace("T", " ")
    if "+" in text:
        text = text.split("+", 1)[0]
    return text[:19]


def _entry_event_time_key(entry: HistoryRecord) -> tuple[int, int, int, str, int]:
    record = entry.after or entry.before
    if record is None or record.match_time_ms is None:
        return (1, 0, 0, entry.created_at, entry.id)
    half = record.half if record.half is not None else 99
    return (0, half, record.match_time_ms, entry.created_at, entry.id)


class HistoryDialog(QDialog):
    undoRequested = Signal()
    redoRequested = Signal()
    recoverRequested = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Operation History")
        fit_dialog_size(self, 860, 460, minimum_width=680, minimum_height=360)

        layout = QVBoxLayout(self)
        self.info_label = QLabel(
            "Every create, update, delete, undo, and redo is stored persistently. "
            "Select an entry to restore that event state as a new undoable operation.",
            self,
        )
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        self.table = QTableWidget(0, 7, self)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Time (UTC)", "Operation", "Event", "Status", "Undo/Redo", "Summary"]
        )
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._update_restore_button)
        layout.addWidget(self.table, 1)

        buttons = QHBoxLayout()
        self.undo_button = QPushButton("Undo", self)
        self.undo_button.setToolTip("Undo the latest active operation")
        self.redo_button = QPushButton("Redo", self)
        self.redo_button.setToolTip("Redo the next undone operation")
        self.restore_button = QPushButton("Restore Selected...", self)
        self.restore_button.setToolTip(
            "Restore a deleted event or return an edited event to the selected "
            "history state as a new undoable operation"
        )
        self.sort_button = QPushButton("Sort by Time", self)
        self.sort_button.setCheckable(True)
        self.sort_button.setToolTip(
            "Sort history entries by event match time (half, time); uncheck for operation order"
        )
        self.close_button = QPushButton("Close", self)
        buttons.addWidget(self.undo_button)
        buttons.addWidget(self.redo_button)
        buttons.addWidget(self.restore_button)
        buttons.addWidget(self.sort_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

        self.undo_button.clicked.connect(self.undoRequested.emit)
        self.redo_button.clicked.connect(self.redoRequested.emit)
        self.restore_button.clicked.connect(self._emit_recover_requested)
        self.sort_button.toggled.connect(self._on_sort_toggled)
        self.close_button.clicked.connect(self.close)
        self._entries: tuple[HistoryRecord, ...] = ()
        self._can_undo = False
        self._can_redo = False
        self.undo_button.setEnabled(False)
        self.redo_button.setEnabled(False)
        self.restore_button.setEnabled(False)

    @property
    def entries(self) -> tuple[HistoryRecord, ...]:
        return self._entries

    @property
    def sort_by_time(self) -> bool:
        return self.sort_button.isChecked()

    def set_entries(
        self,
        entries: Sequence[HistoryRecord],
        *,
        can_undo: bool,
        can_redo: bool,
    ) -> None:
        self._entries = tuple(entries)
        self._can_undo = bool(can_undo)
        self._can_redo = bool(can_redo)
        self._render_entries()
        self.undo_button.setEnabled(self._can_undo)
        self.redo_button.setEnabled(self._can_redo)

    def _display_entries(self) -> tuple[HistoryRecord, ...]:
        if not self.sort_button.isChecked():
            return self._entries
        return tuple(sorted(self._entries, key=_entry_event_time_key))

    def _render_entries(self) -> None:
        selected_id = self.selected_history_id()
        entries = self._display_entries()
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(entries))
            for row, entry in enumerate(entries):
                values = [
                    str(entry.id),
                    _format_timestamp(entry.created_at),
                    entry.operation,
                    f"#{entry.event_id}" if entry.event_id is not None else "-",
                    entry.status,
                    f"{entry.undo_count}/{entry.redo_count}",
                    entry.describe(),
                ]
                for column, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    if column == 0:
                        item.setData(Qt.ItemDataRole.UserRole, entry.id)
                    self.table.setItem(row, column, item)
            self.table.resizeColumnsToContents()
            self._select_history_id(selected_id)
        finally:
            self.table.blockSignals(False)
        self._update_restore_button()

    def _on_sort_toggled(self, _checked: bool) -> None:
        self._render_entries()

    def show_error(self, message: str) -> None:
        self.info_label.setText(f"History could not be loaded: {message}")

    def selected_history_id(self) -> int | None:
        items = self.table.selectedItems()
        if not items:
            return None
        item = self.table.item(items[0].row(), 0)
        if item is None:
            return None
        data = item.data(Qt.ItemDataRole.UserRole)
        if data is None:
            return None
        try:
            return int(data)
        except (TypeError, ValueError):
            return None

    def _select_history_id(self, history_id: int | None) -> None:
        if history_id is None:
            self.table.clearSelection()
            return
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == history_id:
                self.table.selectRow(row)
                return
        self.table.clearSelection()

    def _update_restore_button(self) -> None:
        self.restore_button.setEnabled(self.selected_history_id() is not None)

    def _emit_recover_requested(self) -> None:
        history_id = self.selected_history_id()
        if history_id is not None:
            self.recoverRequested.emit(history_id)
