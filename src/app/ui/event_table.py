from __future__ import annotations

import re
from collections.abc import Iterable

from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QMenu,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from app.annotation.event_model import EventRecord
from app.annotation.schema import EventSchema, SchemaField
from app.annotation.validation import format_field_value
from app.ui.responsive import scaled_px

EVENT_ID_ROLE = Qt.ItemDataRole.UserRole
COUNT_COLUMN = 0
COUNT_HEADER = "Count"
ORDER_COLLECTION = "collection"
ORDER_FRAME = "frame"
TABLE_HEADER_LABELS = {
    "from": "From",
    "to": "To",
}
MINIMUM_SECTION_SIZE = 28
HEADER_TEXT_MARGIN = 4
CELL_TEXT_MARGIN = 8
COLUMN_TEXT_MARGIN = 2
TABLE_COMPACT_STYLE = (
    "QTableView::item { padding-left: 0px; padding-right: 0px; }"
    "QHeaderView::section { padding-left: 0px; padding-right: 0px; }"
)


def table_header_label(field_name: str, fallback: str) -> str:
    return TABLE_HEADER_LABELS.get(field_name, fallback)


def _table_cell_text(field: SchemaField, value: object) -> str:
    if field.field_type == "float" and isinstance(value, (int, float)):
        return f"{value:.2f}"
    return format_field_value(field, value)


def _collection_sort_key(record: EventRecord) -> tuple[str, int]:
    return (record.created_at or "", record.id or 0)


def _frame_sort_key(record: EventRecord) -> tuple[int, int, int, int, int]:
    return (
        -(record.half if record.half is not None else 0),
        0 if record.frame_index is not None else 1,
        -(record.frame_index if record.frame_index is not None else 0),
        -(record.match_time_ms if record.match_time_ms is not None else 0),
        -(record.id if record.id is not None else 0),
    )


class StayOpenCheckableMenu(QMenu):
    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        action = self.actionAt(event.position().toPoint())
        if action is not None and action.isEnabled() and action.isCheckable():
            action.trigger()
            self.setActiveAction(action)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_Space,
        ):
            action = self.activeAction()
            if action is not None and action.isEnabled() and action.isCheckable():
                action.trigger()
                event.accept()
                return
        super().keyPressEvent(event)


class EventTableWidget(QTableWidget):
    eventSelected = Signal(int)
    eventFieldEdited = Signal(int, str, str)
    deleteRequested = Signal(int)

    def __init__(self, schema: EventSchema, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._schema = schema
        self._table_fields = schema.table_fields()
        self._events: list[EventRecord] = []
        self._all_events: list[EventRecord] = []
        self._hidden_event_types: set[str] = set()
        self._event_counts: dict[int, int] = {}
        self._order_mode = ORDER_COLLECTION
        self._syncing = False
        self._last_event_id: int | None = None
        self._team_labels: dict[str, str] = {}
        self._required_widths: list[int] = []
        self._applying_layout = False
        self._manual_widths = False

        field_headers = [
            table_header_label(field.name, field.label) for field in self._table_fields
        ] or ["Events"]
        headers = [COUNT_HEADER, *field_headers]
        self.setColumnCount(len(headers))
        self.setHorizontalHeaderLabels(headers)
        self.setStyleSheet(TABLE_COMPACT_STYLE)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.setAlternatingRowColors(True)
        self.verticalHeader().setVisible(False)
        self.setSortingEnabled(False)
        self.setMinimumHeight(max(84, scaled_px(84, self)))
        self.setMaximumHeight(max(160, scaled_px(160, self)))
        header = self.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setMinimumSectionSize(MINIMUM_SECTION_SIZE)
        header.setTextElideMode(Qt.TextElideMode.ElideNone)
        header.sectionResized.connect(self._on_section_resized)
        self.viewport().installEventFilter(self)
        self.setToolTip(
            "Saved events for this project. Select a row to edit it in the editor, "
            "double-click a cell to correct an attribute, or right-click a row to delete it."
        )
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)
        self.currentCellChanged.connect(self._on_current_cell_changed)
        self.cellClicked.connect(self._on_cell_clicked)
        self.itemChanged.connect(self._on_item_changed)
        self._populate()

    @property
    def events(self) -> tuple[EventRecord, ...]:
        return tuple(self._events)

    def hidden_event_types(self) -> frozenset[str]:
        return frozenset(self._hidden_event_types)

    def set_hidden_event_types(self, event_types: Iterable[str]) -> None:
        normalized = {str(item) for item in event_types if item}
        if normalized == self._hidden_event_types:
            return
        self._hidden_event_types = normalized
        self.set_events(self._all_events)

    def event_count(self) -> int:
        return len(self._events)

    def row_for_event(self, event_id: int) -> int:
        for row, record in enumerate(self._events):
            if record.id == event_id:
                return row
        return -1

    def event_id_for_row(self, row: int) -> int | None:
        if row < 0 or row >= len(self._events):
            return None
        return self._events[row].id

    def selected_event_id(self) -> int | None:
        return self.event_id_for_row(self.currentRow())

    def current_row(self) -> int:
        return self.currentRow()

    def row_texts(self, row: int) -> list[str]:
        texts: list[str] = []
        for column in range(self.columnCount()):
            item = self.item(row, column)
            texts.append(item.text() if item is not None else "")
        return texts

    def set_team_labels(self, labels: dict[str, str] | None) -> None:
        self._team_labels = (
            {str(key): str(value) for key, value in labels.items() if str(value).strip()}
            if labels
            else {}
        )
        self.set_events(self._all_events)

    def _team_display_text(self, value: object) -> str:
        if value is None:
            return ""
        text = str(value)
        label = self._team_labels.get(text)
        if label and label != text:
            return f"{text} — {label}"
        return text

    def _normalize_team_text(self, text: str) -> str:
        stripped = text.strip()
        match = re.match(r"^(\d+)", stripped)
        if match:
            return match.group(1)
        for team_id, label in self._team_labels.items():
            if stripped.casefold() == label.casefold():
                return team_id
        return text

    def set_display_order(self, mode: str) -> None:
        normalized = ORDER_FRAME if mode == ORDER_FRAME else ORDER_COLLECTION
        if normalized == self._order_mode:
            return
        self._order_mode = normalized
        self.set_events(self._all_events)

    def sort_by_frame(self) -> None:
        self._order_mode = ORDER_FRAME
        self.set_events(self._all_events)

    def set_events(self, events: Iterable[EventRecord]) -> None:
        selected_id = self.selected_event_id()
        records = list(events)
        self._all_events = records
        collection_order = sorted(records, key=_collection_sort_key, reverse=True)
        total = len(collection_order)
        self._event_counts = {
            record.id: total - index
            for index, record in enumerate(collection_order)
            if record.id is not None
        }
        if self._hidden_event_types:
            visible = [
                record
                for record in records
                if (record.event_type or "") not in self._hidden_event_types
            ]
        else:
            visible = records
        if self._order_mode == ORDER_FRAME:
            self._events = sorted(visible, key=_frame_sort_key)
        elif not self._hidden_event_types:
            self._events = collection_order
        else:
            self._events = sorted(visible, key=_collection_sort_key, reverse=True)
        self._populate()
        if selected_id is not None and self.select_event_id(selected_id):
            return
        self.clear_selection()

    def scroll_to_top(self) -> None:
        self.scrollToTop()
        self.verticalScrollBar().setValue(0)

    def minimum_panel_height(self) -> int:
        return max(84, scaled_px(84, self))

    def default_panel_height(self, available_height: int, ratio: float = 0.16) -> int:
        minimum = self.minimum_panel_height()
        maximum = max(160, scaled_px(160, self))
        return max(minimum, min(maximum, int(round(available_height * ratio))))

    def set_panel_height(self, height: int) -> int:
        target = max(self.minimum_panel_height(), int(height))
        if self.minimumHeight() != target or self.maximumHeight() != target:
            self.setFixedHeight(target)
        return target

    def set_relative_height(self, available_height: int, ratio: float = 0.16) -> int:
        if available_height <= 0:
            return self.height()
        target = self.default_panel_height(available_height, ratio)
        if self.minimumHeight() != target or self.maximumHeight() != target:
            self.setFixedHeight(target)
        return target

    def _populate(self) -> None:
        previous = self._syncing
        self._syncing = True
        updates = self.updatesEnabled()
        self.setUpdatesEnabled(False)
        try:
            self.clearSpans()
            self.setRowCount(len(self._events))
            total = len(self._events)
            for row, record in enumerate(self._events):
                count = self._event_counts.get(record.id, total - row)
                count_item = QTableWidgetItem(str(count))
                count_item.setData(EVENT_ID_ROLE, record.id)
                count_item.setFlags(count_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                count_item.setToolTip(
                    f"Recorded event count — Event #{record.id} "
                    f"(record version {record.record_version})"
                )
                self.setItem(row, COUNT_COLUMN, count_item)
                for field_index, field in enumerate(self._table_fields):
                    column = field_index + 1
                    value = record.get_value(field.name)
                    if field.name == "team":
                        text = self._team_display_text(value)
                    else:
                        text = _table_cell_text(field, value)
                    item = QTableWidgetItem(text)
                    item.setData(EVENT_ID_ROLE, record.id)
                    if field_index == 0:
                        item.setToolTip(
                            f"Event #{record.id} (record version {record.record_version})"
                        )
                    self.setItem(row, column, item)
            if self._last_event_id is not None and self.row_for_event(self._last_event_id) < 0:
                self._last_event_id = None
            self._required_widths = [
                self._required_column_width(column) for column in range(self.columnCount())
            ]
            self._apply_column_layout()
        finally:
            self.setUpdatesEnabled(updates)
            self._syncing = previous

    def _required_column_width(self, column: int) -> int:
        header = self.horizontalHeader()
        header_item = self.horizontalHeaderItem(column)
        label = header_item.text() if header_item is not None else ""
        header_width = max(
            header.sectionSizeHint(column),
            header.fontMetrics().horizontalAdvance(label) + HEADER_TEXT_MARGIN,
        )
        body_metrics = self.fontMetrics()
        body_width = 0
        for row in range(self.rowCount()):
            item = self.item(row, column)
            if item is not None:
                body_width = max(
                    body_width,
                    body_metrics.horizontalAdvance(item.text()) + CELL_TEXT_MARGIN,
                )
        content_width = max(self.sizeHintForColumn(column), body_width)
        return max(header_width, content_width, MINIMUM_SECTION_SIZE) + COLUMN_TEXT_MARGIN

    def _apply_column_layout(self) -> None:
        if self._applying_layout or self._manual_widths or self.columnCount() == 0:
            return
        if len(self._required_widths) != self.columnCount():
            return
        available = self.viewport().width()
        if available <= 0:
            return
        widths: list[int | None] = [None] * self.columnCount()
        remaining = set(range(self.columnCount()))
        remaining_width = available
        while remaining:
            share = remaining_width / len(remaining)
            fixed = [column for column in remaining if self._required_widths[column] > share]
            if not fixed:
                ordered = sorted(remaining)
                base, extra = divmod(max(remaining_width, 0), len(ordered))
                for index, column in enumerate(ordered):
                    widths[column] = base + (1 if index < extra else 0)
                break
            for column in fixed:
                widths[column] = self._required_widths[column]
                remaining_width -= self._required_widths[column]
                remaining.remove(column)
        self._applying_layout = True
        try:
            for column, width in enumerate(widths):
                if width is not None and self.columnWidth(column) != width:
                    self.setColumnWidth(column, width)
        finally:
            self._applying_layout = False

    def _on_section_resized(self, *_args: object) -> None:
        if self._applying_layout:
            return
        self._manual_widths = True

    def eventFilter(self, watched: object, event: QEvent) -> bool:
        if watched is self.viewport() and event.type() == QEvent.Type.Resize:
            self._apply_column_layout()
        return super().eventFilter(watched, event)

    def clear_selection(self) -> None:
        previous = self._syncing
        self._syncing = True
        try:
            self.clearSelection()
            self.setCurrentCell(-1, -1)
        finally:
            self._syncing = previous
        self._last_event_id = None

    def select_new_row(self) -> None:
        self.clear_selection()

    def select_event_id(self, event_id: int) -> bool:
        row = self.row_for_event(event_id)
        if row < 0:
            return False
        self._select_row_programmatically(row)
        self._last_event_id = event_id
        return True

    def _select_row_programmatically(self, row: int) -> None:
        previous = self._syncing
        self._syncing = True
        try:
            self.setCurrentCell(row, 0)
            self.selectRow(row)
        finally:
            self._syncing = previous

    def _on_current_cell_changed(
        self, row: int, _column: int, _previous_row: int, _previous_column: int
    ) -> None:
        if self._syncing:
            return
        self._activate_row(row, from_click=False)

    def _on_cell_clicked(self, row: int, _column: int) -> None:
        if self._syncing:
            return
        self._activate_row(row, from_click=True)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._syncing:
            return
        event_id = self.event_id_for_row(item.row())
        if event_id is None:
            return
        column = item.column()
        if column == COUNT_COLUMN:
            return
        field_index = column - 1
        if field_index < 0 or field_index >= len(self._table_fields):
            return
        field = self._table_fields[field_index]
        text = item.text()
        if field.name == "team":
            text = self._normalize_team_text(text)
        self.eventFieldEdited.emit(event_id, field.name, text)

    def _activate_row(self, row: int, *, from_click: bool) -> None:
        event_id = self.event_id_for_row(row)
        if event_id is None:
            return
        if event_id == self._last_event_id:
            return
        self._last_event_id = event_id
        self.eventSelected.emit(event_id)

    def context_menu_for_row(self, row: int) -> QMenu | None:
        event_id = self.event_id_for_row(row)
        if event_id is None:
            return None
        menu = QMenu(self)
        delete_action = menu.addAction(f"Delete event #{event_id}")
        delete_action.triggered.connect(
            lambda _checked=False, eid=event_id: self.deleteRequested.emit(eid)
        )
        return menu

    def _show_context_menu(self, position: QPoint) -> None:
        index = self.indexAt(position)
        if not index.isValid():
            return
        row = index.row()
        if self.event_id_for_row(row) is None:
            return
        self._select_row_programmatically(row)
        self._activate_row(row, from_click=True)
        menu = self.context_menu_for_row(row)
        if menu is not None:
            menu.exec(self.viewport().mapToGlobal(position))
