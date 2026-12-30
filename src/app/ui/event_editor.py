from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any

from PySide6.QtCore import QEvent, QMimeData, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QFontMetrics,
    QPainter,
    QPalette,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.annotation.event_model import EventRecord
from app.annotation.schema import EventSchema, SchemaField
from app.annotation.templates import EventTemplate, TemplateField, TemplateManager
from app.annotation.validation import (
    ValidationIssue,
    format_field_value,
    format_number,
    parse_field_text,
    validate_event_record,
)
from app.detection.coordinate_service import (
    DETECTION_MIME_TYPE,
    DetectionDragPayload,
    DetectionPayloadError,
    parse_detection_payload,
)
from app.ui.responsive import scaled_font, scaled_margins, scaled_px
from app.video.time_mapping import format_clock

_INVALID_STYLE = "border: 1px solid #ef4444; border-radius: 6px;"
_ALIGN_HIGHLIGHT_BACKGROUND = QColor("#fffdd0")
_ALIGN_HIGHLIGHT_TEXT = QColor("#111827")
ALIGN_HIGHLIGHT_MS = 1500
ALIGN_HIGHLIGHT_FADE_MS = 400
ALIGN_HIGHLIGHT_FADE_INTERVAL_MS = 16
_PAIR_DEFAULT_STYLE = (
    "QFrame#CoordinatePairWidget { border: 2px solid transparent; border-radius: 6px; }"
)
_PAIR_INVALID_STYLE = (
    "QFrame#CoordinatePairWidget { border: 2px solid #ef4444; border-radius: 6px; }"
)
_PAIR_DRAG_STYLE = "QFrame#CoordinatePairWidget { border: 2px solid #38bdf8; border-radius: 6px; }"
_LIST_DEFAULT_STYLE = (
    "QFrame#CoordinateListWidget { border: 2px solid transparent; border-radius: 6px; }"
)
_LIST_INVALID_STYLE = (
    "QFrame#CoordinateListWidget { border: 2px solid #ef4444; border-radius: 6px; }"
)
_LIST_DRAG_STYLE = "QFrame#CoordinateListWidget { border: 2px solid #38bdf8; border-radius: 6px; }"
_SOURCE_TEXT = {
    "video": "auto · video",
    "detection": "auto · detection",
    "manual": "manual",
    "derived": "derived",
}
_COORDINATE_WIDTH_SAMPLE = "105.123456"
EDITOR_CYCLE_KEYS = {
    Qt.Key.Key_Z: "event_type",
    Qt.Key.Key_X: "team",
    Qt.Key.Key_C: "score",
}


class _ClickOnlyComboBox(QComboBox):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.view().setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._popup_filter_installed = False

    def showPopup(self) -> None:
        super().showPopup()
        app = QApplication.instance()
        if app is not None and not self._popup_filter_installed:
            app.installEventFilter(self)
            self._popup_filter_installed = True

    def hidePopup(self) -> None:
        self._remove_popup_filter()
        super().hidePopup()

    def _remove_popup_filter(self) -> None:
        if not self._popup_filter_installed:
            return
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self._popup_filter_installed = False

    def wheelEvent(self, event) -> None:
        event.ignore()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            event.ignore()
            return
        event.accept()

    def keyReleaseEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            event.ignore()
            return
        event.accept()

    def eventFilter(self, watched, event) -> bool:
        if self._popup_filter_installed and isinstance(watched, QWidget):
            popup = self.view().window()
            if watched is popup or popup.isAncestorOf(watched):
                event_type = event.type()
                if event_type in (
                    QEvent.Type.ShortcutOverride,
                    QEvent.Type.KeyPress,
                    QEvent.Type.KeyRelease,
                ):
                    if event_type == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                        self.hidePopup()
                    event.accept()
                    return True
                if event_type == QEvent.Type.Wheel:
                    event.accept()
                    return True
        return super().eventFilter(watched, event)


class _EventComboBox(_ClickOnlyComboBox):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._invalid = False

    def set_invalid(self, invalid: bool) -> None:
        invalid = bool(invalid)
        if invalid == self._invalid:
            return
        self._invalid = invalid
        self.update()

    def is_invalid(self) -> bool:
        return self._invalid

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self._invalid:
            return
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QColor("#ef4444"))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            radius = max(4, scaled_px(6, self))
            painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), radius, radius)
        finally:
            painter.end()


class _SourceBadgeLabel(QLabel):
    def __init__(self, width: int, height: int, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self._source_text = ""
        self._fixed_size = QSize(max(1, int(width)), max(1, int(height)))
        self.setFixedSize(self._fixed_size)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def set_source_text(self, text: str) -> None:
        value = str(text)
        if value == self._source_text and self.toolTip():
            return
        self._source_text = value
        self.setToolTip(
            f"Field source: {self._source_text}; "
            "automatic values can be filled from video or detections"
        )
        self.update()

    def source_text(self) -> str:
        return self._source_text

    def sizeHint(self) -> QSize:
        return QSize(self._fixed_size)

    def minimumSizeHint(self) -> QSize:
        return QSize(self._fixed_size)

    def paintEvent(self, event) -> None:
        color = _source_badge_color(self._source_text)
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            diameter = max(3, min(self.width(), self.height()) - 2)
            left = (self.width() - diameter) // 2
            top = (self.height() - diameter) // 2
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(left, top, diameter, diameter)
        finally:
            painter.end()


def _source_badge_color(source_text: str) -> QColor:
    if "manual" in source_text:
        return QColor("#f59e0b")
    if "detection" in source_text:
        return QColor("#38bdf8")
    if "derived" in source_text:
        return QColor("#a78bfa")
    if "video" in source_text:
        return QColor("#94a3b8")
    return QColor("#64748b")


def _configure_coordinate_edit(edit: QLineEdit) -> None:
    edit.ensurePolished()
    padding = max(18, scaled_px(20, edit, minimum=14))
    width = max(
        scaled_px(88, edit, minimum=76),
        edit.fontMetrics().horizontalAdvance(_COORDINATE_WIDTH_SAMPLE) + padding,
    )
    edit.setFixedWidth(width)


def _scalar_base_width(widget: QWidget) -> int:
    widget.ensurePolished()
    padding = max(18, scaled_px(20, widget, minimum=14))
    return max(
        scaled_px(110, widget, minimum=96),
        widget.fontMetrics().horizontalAdvance(_COORDINATE_WIDTH_SAMPLE) + padding,
    )


def _configure_scalar_width(widget: QWidget) -> None:
    widget.setFixedWidth(_scalar_base_width(widget))


def _configure_scalar_combo(combo: QComboBox) -> None:
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(1)
    _configure_scalar_width(combo)


@dataclass(frozen=True, slots=True)
class VideoFrameContext:
    half: int
    match_time_ms: int
    elapsed_ms: int
    frame_index: int
    pts: int
    time_base: str


class CoordinatePairWidget(QFrame):
    edited = Signal()
    detectionDropped = Signal(str, object)
    statusMessage = Signal(str)

    def __init__(
        self,
        field_name: str,
        x_label: str = "x",
        y_label: str = "y",
        unit: str | None = "m",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.field_name = field_name
        self.setObjectName("CoordinatePairWidget")
        self.setAcceptDrops(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(scaled_px(4, self, minimum=2))
        self.x_edit = QLineEdit(self)
        self.x_edit.setPlaceholderText(x_label or "x")
        self.x_edit.setAcceptDrops(False)
        _configure_coordinate_edit(self.x_edit)
        self.x_edit.setToolTip("Pitch x coordinate in metres (type or drop a detection box)")
        layout.addWidget(self.x_edit)
        self.y_edit = QLineEdit(self)
        self.y_edit.setPlaceholderText(y_label or "y")
        self.y_edit.setAcceptDrops(False)
        _configure_coordinate_edit(self.y_edit)
        self.y_edit.setToolTip("Pitch y coordinate in metres (type or drop a detection box)")
        layout.addWidget(self.y_edit)
        if unit:
            unit_label = QLabel(unit, self)
            unit_label.setStyleSheet("color: #64748b;")
            layout.addWidget(unit_label)
        layout.addStretch(1)
        self._drag_active = False
        self._invalid = False
        self._applied_style = ""
        self._apply_style()
        self.x_edit.textChanged.connect(self._on_text_changed)
        self.y_edit.textChanged.connect(self._on_text_changed)

    def _on_text_changed(self, _text: str) -> None:
        self.edited.emit()

    def texts(self) -> tuple[str, str]:
        return self.x_edit.text(), self.y_edit.text()

    def set_values(self, x_text: str, y_text: str) -> None:
        for edit, text in ((self.x_edit, x_text), (self.y_edit, y_text)):
            blocked = edit.blockSignals(True)
            try:
                edit.setText(text)
                edit.setCursorPosition(0)
                edit.deselect()
            finally:
                edit.blockSignals(blocked)

    def set_invalid(self, invalid: bool) -> None:
        invalid = bool(invalid)
        if self._invalid == invalid:
            return
        self._invalid = invalid
        if not self._drag_active:
            self._apply_style()

    def _set_drag_active(self, active: bool) -> None:
        active = bool(active)
        if self._drag_active == active:
            return
        self._drag_active = active
        self._apply_style()

    def _apply_style(self) -> None:
        if self._drag_active:
            style = _PAIR_DRAG_STYLE
        elif self._invalid:
            style = _PAIR_INVALID_STYLE
        else:
            style = _PAIR_DEFAULT_STYLE
        if style != self._applied_style:
            self._applied_style = style
            self.setStyleSheet(style)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasFormat(DETECTION_MIME_TYPE):
            self._set_drag_active(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if event.mimeData().hasFormat(DETECTION_MIME_TYPE):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_drag_active(False)
        if event.mimeData().hasFormat(DETECTION_MIME_TYPE) and self.handle_mime(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def handle_mime(self, mime: QMimeData) -> bool:
        if not mime.hasFormat(DETECTION_MIME_TYPE):
            self.statusMessage.emit("Dropped data is not a detection box.")
            return False
        try:
            payload = parse_detection_payload(bytes(mime.data(DETECTION_MIME_TYPE)))
        except DetectionPayloadError as exc:
            self.statusMessage.emit(f"Invalid detection drop: {exc}")
            return False
        if payload.pitch_coordinates is None:
            self.statusMessage.emit(
                f"{payload.kind.title()} {payload.source_id} has no pitch coordinates "
                "(calibration unavailable); coordinates were not filled."
            )
            return False
        self.detectionDropped.emit(self.field_name, payload)
        return True


class CoordinateListWidget(QFrame):
    edited = Signal()
    detectionDropped = Signal(str, object)
    statusMessage = Signal(str)

    def __init__(
        self,
        field_name: str,
        item_label: str = "item",
        unit: str | None = "m",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.field_name = field_name
        self._item_label = item_label or "item"
        self._unit = unit
        self._updating = False
        self._drag_active = False
        self._invalid = False
        self._applied_style = ""
        self._rows: list[tuple[QWidget, QLineEdit, QLineEdit, QPushButton]] = []
        self.setObjectName("CoordinateListWidget")
        self.setAcceptDrops(True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(scaled_px(4, self, minimum=2))
        self.rows_container = QWidget(self)
        self.rows_layout = QVBoxLayout(self.rows_container)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(scaled_px(3, self, minimum=2))
        outer.addWidget(self.rows_container)
        self.empty_label = QLabel("No entries yet.", self)
        self.empty_label.setStyleSheet("color: #64748b;")
        outer.addWidget(self.empty_label)
        self.add_button = QPushButton(f"Add {self._item_label}", self)
        self.add_button.setToolTip(
            "Add a coordinate row; you can also drag detection boxes onto this list"
        )
        self.add_button.clicked.connect(self._on_add_clicked)
        outer.addWidget(self.add_button)
        self._apply_style()
        self._update_empty_state()

    def _update_empty_state(self) -> None:
        self.empty_label.setVisible(not self._rows)
        self.rows_container.setVisible(bool(self._rows))

    def _add_row(
        self, x_text: str = "", y_text: str = ""
    ) -> tuple[QWidget, QLineEdit, QLineEdit, QPushButton]:
        row_widget = QWidget(self.rows_container)
        layout = QHBoxLayout(row_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(scaled_px(4, row_widget, minimum=2))
        x_edit = QLineEdit(row_widget)
        x_edit.setPlaceholderText("x")
        x_edit.setAcceptDrops(False)
        _configure_coordinate_edit(x_edit)
        x_edit.setToolTip("Pitch x coordinate in metres")
        layout.addWidget(x_edit)
        y_edit = QLineEdit(row_widget)
        y_edit.setPlaceholderText("y")
        y_edit.setAcceptDrops(False)
        _configure_coordinate_edit(y_edit)
        y_edit.setToolTip("Pitch y coordinate in metres")
        layout.addWidget(y_edit)
        if self._unit:
            unit_label = QLabel(self._unit, row_widget)
            unit_label.setStyleSheet("color: #64748b;")
            layout.addWidget(unit_label)
        remove_button = QPushButton("Remove", row_widget)
        remove_button.setToolTip(f"Remove this {self._item_label}")
        layout.addWidget(remove_button)
        layout.addStretch(1)
        row = (row_widget, x_edit, y_edit, remove_button)
        self._rows.append(row)
        self.rows_layout.addWidget(row_widget)
        for edit, text in ((x_edit, x_text), (y_edit, y_text)):
            blocked = edit.blockSignals(True)
            try:
                edit.setText(text)
                edit.setCursorPosition(0)
                edit.deselect()
            finally:
                edit.blockSignals(blocked)
            edit.textChanged.connect(self._on_text_changed)
        remove_button.clicked.connect(partial(self._on_remove_clicked, row_widget))
        self._update_empty_state()
        return row

    def _row_for_widget(self, row_widget: QWidget) -> int:
        for index, row in enumerate(self._rows):
            if row[0] is row_widget:
                return index
        return -1

    def _on_add_clicked(self) -> None:
        if self._updating:
            return
        self.add_row()
        if self._rows:
            self._rows[-1][1].setFocus(Qt.FocusReason.OtherFocusReason)

    def _on_remove_clicked(self, row_widget: QWidget) -> None:
        if self._updating:
            return
        index = self._row_for_widget(row_widget)
        if index < 0:
            return
        row_widget, _x, _y, _remove = self._rows.pop(index)
        self.rows_layout.removeWidget(row_widget)
        row_widget.deleteLater()
        self._update_empty_state()
        self.edited.emit()

    def _on_text_changed(self, _text: str) -> None:
        if not self._updating:
            self.edited.emit()

    @staticmethod
    def _format_component(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return format_number(value)
        return str(value)

    def set_pairs(self, pairs: Any) -> None:
        self._updating = True
        try:
            for row_widget, _x, _y, _remove in list(self._rows):
                self.rows_layout.removeWidget(row_widget)
                row_widget.deleteLater()
            self._rows.clear()
            if isinstance(pairs, (list, tuple)):
                for pair in pairs:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        self._add_row(
                            self._format_component(pair[0]),
                            self._format_component(pair[1]),
                        )
        finally:
            self._updating = False
        self._update_empty_state()

    def pairs_text(self) -> list[tuple[str, str]]:
        return [(x_edit.text(), y_edit.text()) for _w, x_edit, y_edit, _r in self._rows]

    def add_row(self, x_text: str = "", y_text: str = "") -> None:
        if self._updating:
            self._add_row(x_text, y_text)
            return
        self._add_row(x_text, y_text)
        self.edited.emit()

    def remove_row(self, index: int) -> None:
        if 0 <= index < len(self._rows):
            self._on_remove_clicked(self._rows[index][0])

    def row_count(self) -> int:
        return len(self._rows)

    def set_invalid(self, invalid: bool) -> None:
        invalid = bool(invalid)
        if self._invalid == invalid:
            return
        self._invalid = invalid
        if not self._drag_active:
            self._apply_style()

    def _set_drag_active(self, active: bool) -> None:
        active = bool(active)
        if self._drag_active == active:
            return
        self._drag_active = active
        self._apply_style()

    def _apply_style(self) -> None:
        if self._drag_active:
            style = _LIST_DRAG_STYLE
        elif self._invalid:
            style = _LIST_INVALID_STYLE
        else:
            style = _LIST_DEFAULT_STYLE
        if style != self._applied_style:
            self._applied_style = style
            self.setStyleSheet(style)

    def focus_first(self) -> None:
        if self._rows:
            self._rows[0][1].setFocus(Qt.FocusReason.OtherFocusReason)
        else:
            self.add_button.setFocus(Qt.FocusReason.OtherFocusReason)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasFormat(DETECTION_MIME_TYPE):
            self._set_drag_active(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if event.mimeData().hasFormat(DETECTION_MIME_TYPE):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_drag_active(False)
        if event.mimeData().hasFormat(DETECTION_MIME_TYPE) and self.handle_mime(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def handle_mime(self, mime: QMimeData) -> bool:
        if not mime.hasFormat(DETECTION_MIME_TYPE):
            self.statusMessage.emit("Dropped data is not a detection box.")
            return False
        try:
            payload = parse_detection_payload(bytes(mime.data(DETECTION_MIME_TYPE)))
        except DetectionPayloadError as exc:
            self.statusMessage.emit(f"Invalid detection drop: {exc}")
            return False
        if payload.pitch_coordinates is None:
            self.statusMessage.emit(
                f"{payload.kind.title()} {payload.source_id} has no pitch coordinates "
                "(calibration unavailable); coordinates were not added."
            )
            return False
        self.detectionDropped.emit(self.field_name, payload)
        return True


class EventEditorWidget(QWidget):
    saveRequested = Signal(object)
    deleteRequested = Signal(int, int)
    draftCleared = Signal()
    statusMessage = Signal(str)
    jumpRequested = Signal(float)
    teamSelected = Signal(object)

    def __init__(
        self,
        schema: EventSchema,
        templates: TemplateManager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._schema = schema
        self._templates = templates
        self._video_context: VideoFrameContext | None = None
        self._mode = "new"
        self._draft = EventRecord(half=None, match_time_ms=None, event_type="")
        self._active_template: EventTemplate | None = None
        self._field_widgets: dict[str, QWidget] = {}
        self._coordinate_widgets: dict[str, CoordinatePairWidget] = {}
        self._coordinate_list_widgets: dict[str, CoordinateListWidget] = {}
        self._name_labels: dict[str, QLabel] = {}
        self._badge_labels: dict[str, QLabel] = {}
        self._label_widgets: dict[str, QWidget] = {}
        self._error_labels: dict[str, QLabel] = {}
        self._field_containers: dict[str, QWidget] = {}
        self._label_column_width = 0
        self._field_column_min_width = 0
        self._syncing_label_column = False
        self._syncing_scalar_widths = False
        self._manual_fields: set[str] = set()
        self._auto_filled_fields: set[str] = set()
        self._player_fill_target: str | None = None
        self._player_fill_teams: dict[str, str] = {}
        self._parse_errors: dict[str, str] = {}
        self._errors_visible = False
        self._updating = False
        self._busy = False
        self._project_enabled = True
        self._last_team: Any = None
        self._team_labels: dict[str, str] = {}
        self._team_lineups: dict[str, frozenset[str]] = {}
        self._highlighted_fields: set[str] = set()
        self._highlight_base_palettes: dict[str, QPalette] = {}
        self._highlight_fade_elapsed_ms = 0
        self._last_validation_key: object = None
        self._highlight_timer = QTimer(self)
        self._highlight_timer.setSingleShot(True)
        self._highlight_timer.timeout.connect(self._start_alignment_highlight_fade)
        self._highlight_fade_timer = QTimer(self)
        self._highlight_fade_timer.setInterval(ALIGN_HIGHLIGHT_FADE_INTERVAL_MS)
        self._highlight_fade_timer.timeout.connect(self._advance_alignment_highlight_fade)
        self._build_ui()
        self._populate_event_types()
        first_type = schema.event_types[0] if schema.event_types else ""
        self.start_new_event(event_type=first_type)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        margins = scaled_margins(4, 4, 4, 4, self)
        layout.setContentsMargins(margins.left(), margins.top(), margins.right(), margins.bottom())
        layout.setSpacing(scaled_px(6, self, minimum=4))

        title = QLabel("Event editor", self)
        title_font = title.font()
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        type_row = QHBoxLayout()
        type_row.setSpacing(scaled_px(6, self, minimum=4))
        type_row.addWidget(QLabel("Event type:", self))
        self.event_type_combo = _ClickOnlyComboBox(self)
        self.event_type_combo.setToolTip("Event type selects the active template for new drafts")
        type_row.addWidget(self.event_type_combo, 1)
        layout.addLayout(type_row)

        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.form_container = QWidget(self.scroll_area)
        self.form_container_layout = QVBoxLayout(self.form_container)
        self.form_container_layout.setContentsMargins(0, 0, 0, 0)
        self.form_container_layout.setSpacing(scaled_px(4, self, minimum=3))
        self.form_container_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self._label_column_width = self._preferred_label_column_width()
        self.core_form_layout = self._create_form_layout()
        self.form_layout = self._create_form_layout()
        self.form_container_layout.addLayout(self.core_form_layout)
        self.form_container_layout.addLayout(self.form_layout)

        self.scroll_area.setWidget(self.form_container)
        self.scroll_area.viewport().installEventFilter(self)
        self.scroll_area.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.scroll_area, 1)

        self.action_buttons_widget = QWidget(self)
        buttons = QHBoxLayout(self.action_buttons_widget)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(scaled_px(3, self, minimum=2))
        self.save_button = QPushButton("Save event", self.action_buttons_widget)
        self.save_button.setToolTip("Validate and save this event (Ctrl+S)")
        self.save_button.setMinimumWidth(1)
        self.save_button.clicked.connect(self._on_save_clicked)
        self.clear_button = QPushButton("Clear", self.action_buttons_widget)
        self.clear_button.setToolTip("Discard the draft and start a new empty event form")
        self.clear_button.setMinimumWidth(1)
        self.clear_button.clicked.connect(self._on_clear_clicked)
        self.jump_backward_button = QPushButton("-5s", self.action_buttons_widget)
        self.jump_backward_button.setToolTip("Jump backward 5 seconds")
        self.jump_backward_button.clicked.connect(self._on_jump_backward_clicked)
        self.jump_forward_button = QPushButton("+5s", self.action_buttons_widget)
        self.jump_forward_button.setToolTip("Jump forward 5 seconds")
        self.jump_forward_button.clicked.connect(self._on_jump_forward_clicked)
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.clear_button)
        buttons.addWidget(self.jump_backward_button)
        buttons.addWidget(self.jump_forward_button)
        buttons.addStretch(1)
        layout.addWidget(self.action_buttons_widget)

    def _create_form_layout(self) -> QFormLayout:
        form_layout = QFormLayout()
        vertical_margin = scaled_px(1, self, minimum=0)
        form_layout.setContentsMargins(0, vertical_margin, 0, vertical_margin)
        form_layout.setHorizontalSpacing(scaled_px(4, self, minimum=3))
        form_layout.setVerticalSpacing(scaled_px(4, self, minimum=3))
        form_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form_layout.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        form_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        return form_layout

    def _label_font(self):
        return scaled_font(self.font(), 0.9)

    def _preferred_label_column_width(self) -> int:
        metrics = QFontMetrics(self._label_font())
        widest = max(
            (
                metrics.horizontalAdvance(field.label)
                for field in self._schema.fields
                if field.label
            ),
            default=0,
        )
        gap = scaled_px(2, self, minimum=1)
        badge = scaled_px(8, self, minimum=6)
        needed = widest + gap + badge + scaled_px(2, self, minimum=1)
        return min(needed, scaled_px(152, self, minimum=80))

    def _sync_label_column_width(self) -> None:
        if (
            self._syncing_label_column
            or not self._label_widgets
            or self._field_column_min_width <= 0
        ):
            return
        scroll_width = self.scroll_area.width()
        if scroll_width <= 0:
            return
        scrollbar_width = self.scroll_area.verticalScrollBar().sizeHint().width()
        spacing = self.core_form_layout.horizontalSpacing()
        available = scroll_width - scrollbar_width - spacing - self._field_column_min_width
        gap = scaled_px(2, self, minimum=1)
        badge = scaled_px(8, self, minimum=6)
        minimum_width = badge + gap + scaled_px(8, self, minimum=4)
        preferred = self._preferred_label_column_width()
        target = max(minimum_width, min(preferred, available))
        if target == self._label_column_width:
            return
        self._syncing_label_column = True
        try:
            self._label_column_width = target
            for label_widget in self._label_widgets.values():
                label_widget.setFixedWidth(target)
            self.form_container_layout.invalidate()
            self.form_container.updateGeometry()
        finally:
            self._syncing_label_column = False

    def _update_field_column_min_width(self, field_names: list[str]) -> None:
        field_min_width = 0
        for name in field_names:
            widget = self.field_widget(name)
            if widget is None:
                continue
            field_min_width = max(
                field_min_width,
                min(
                    widget.maximumWidth(),
                    max(widget.minimumWidth(), widget.minimumSizeHint().width()),
                ),
            )
        self._field_column_min_width = field_min_width

    def eventFilter(self, watched, event) -> bool:
        if (
            watched is self.scroll_area.viewport()
            and event.type() == QEvent.Type.Resize
            and not self._syncing_label_column
        ):
            self._apply_scalar_widths()
            self._update_field_column_min_width(self.field_names_visible())
            self._sync_label_column_width()
        return super().eventFilter(watched, event)

    def minimum_content_width(self) -> int:
        form_width = self.form_container.minimumSizeHint().width()
        scrollbar_width = self.scroll_area.verticalScrollBar().sizeHint().width()
        margins = self.layout().contentsMargins()
        return form_width + scrollbar_width + margins.left() + margins.right()

    def _populate_event_types(self) -> None:
        self._updating = True
        try:
            self.event_type_combo.clear()
            for template in self._templates.all_templates():
                self.event_type_combo.addItem(template.label, template.event_type)
            for event_type in self._schema.event_types:
                if self.event_type_combo.findData(event_type) < 0:
                    self.event_type_combo.addItem(event_type, event_type)
        finally:
            self._updating = False
        self.event_type_combo.currentIndexChanged.connect(self._on_event_type_changed)

    def _clear_form(self) -> None:
        self._highlighted_fields.clear()
        self._highlight_base_palettes.clear()
        self._highlight_fade_elapsed_ms = 0
        self._highlight_timer.stop()
        self._highlight_fade_timer.stop()
        for form_layout in (self.core_form_layout, self.form_layout):
            while form_layout.rowCount():
                form_layout.removeRow(0)
        self._field_widgets.clear()
        self._coordinate_widgets.clear()
        self._coordinate_list_widgets.clear()
        self._name_labels.clear()
        self._badge_labels.clear()
        self._label_widgets.clear()
        self._error_labels.clear()
        self._field_containers.clear()
        self._field_column_min_width = 0

    def _component_format(self, component_name: str, value: Any) -> str:
        component = self._schema.fields_by_name.get(component_name)
        if component is None:
            return "" if value is None else str(value)
        return format_field_value(component, value)

    def _editor_visible_fields(self, template: EventTemplate) -> list[TemplateField]:
        fields = list(template.visible_fields())
        schema_field = self._schema.fields_by_name.get("frame")
        if schema_field is None or any(item.name == "frame" for item in fields):
            return fields
        frame_field = TemplateField(
            name="frame",
            required=False,
            visible=True,
            order=0,
            source=schema_field.source or "video",
        )
        for index, item in enumerate(fields):
            if item.name == "half":
                fields.insert(index + 1, frame_field)
                return fields
        for index, item in enumerate(fields):
            if item.name == "time":
                fields.insert(index, frame_field)
                return fields
        fields.insert(0, frame_field)
        return fields

    def _build_form(self, template: EventTemplate) -> None:
        self._clear_form()
        self._last_validation_key = None
        visible_fields = [
            template_field
            for template_field in self._editor_visible_fields(template)
            if template_field.name in self._schema.fields_by_name
        ]
        split_index = -1
        for index, template_field in enumerate(visible_fields):
            if template_field.name in {"from_coordinates", "to_coordinates"}:
                split_index = index
        if split_index < 0:
            core_fields = visible_fields
            rest_fields: list[TemplateField] = []
        else:
            core_fields = visible_fields[: split_index + 1]
            rest_fields = visible_fields[split_index + 1 :]
        previous_focus: QWidget | None = None
        for target_layout, fields in (
            (self.core_form_layout, core_fields),
            (self.form_layout, rest_fields),
        ):
            for template_field in fields:
                previous_focus = self._add_form_field(target_layout, template_field, previous_focus)
        self._apply_scalar_widths()
        self._update_field_column_min_width(
            [template_field.name for template_field in visible_fields]
        )
        self._sync_label_column_width()
        QTimer.singleShot(0, self._sync_label_column_width)
        self.scroll_area.verticalScrollBar().setValue(0)
        self._update_badges()
        self._apply_enabled_state()

    def _add_form_field(
        self,
        target_layout: QFormLayout,
        template_field: TemplateField,
        previous_focus: QWidget | None,
    ) -> QWidget:
        name = template_field.name
        schema_field = self._schema.field(name)
        label_widget = QWidget(self.form_container)
        label_widget.setFixedWidth(self._label_column_width)
        label_widget.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        self._label_widgets[name] = label_widget
        label_layout = QHBoxLayout(label_widget)
        label_layout.setContentsMargins(0, 0, 0, 0)
        label_layout.setSpacing(scaled_px(2, label_widget, minimum=1))
        name_label = QLabel(self._field_label(name, schema_field), label_widget)
        name_label.setFont(self._label_font())
        name_label.setWordWrap(True)
        name_label.setMinimumWidth(0)
        name_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        name_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        label_layout.addWidget(name_label, 1)
        self._name_labels[name] = name_label
        badge_size = scaled_px(8, label_widget, minimum=6)
        badge = _SourceBadgeLabel(badge_size, badge_size, label_widget)
        badge.setToolTip("Field source: automatic values can be filled from video or detections")
        label_layout.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
        self._badge_labels[name] = badge

        container = QWidget(self.form_container)
        container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        container_layout = QVBoxLayout(container)
        coordinate_frame = schema_field.is_coordinate_pair or schema_field.is_coordinate_list
        container_layout.setContentsMargins(
            0 if coordinate_frame else 2,
            0,
            0,
            0,
        )
        container_layout.setSpacing(scaled_px(2, container, minimum=1))
        if schema_field.is_coordinate_pair:
            x_name, y_name = schema_field.components
            x_field = self._schema.fields_by_name.get(x_name)
            y_field = self._schema.fields_by_name.get(y_name)
            widget = CoordinatePairWidget(
                name,
                "x",
                "y",
                schema_field.unit,
                container,
            )
            if x_field is not None:
                widget.x_edit.setToolTip(
                    f"{x_field.label} in {schema_field.unit or 'metres'} "
                    "(type or drop a detection box)"
                )
            if y_field is not None:
                widget.y_edit.setToolTip(
                    f"{y_field.label} in {schema_field.unit or 'metres'} "
                    "(type or drop a detection box)"
                )
            widget.edited.connect(partial(self._on_coordinate_edited, name))
            widget.detectionDropped.connect(self._on_coordinate_dropped)
            widget.statusMessage.connect(self._set_status)
            self._coordinate_widgets[name] = widget
            focus_widget: QWidget = widget.x_edit
        elif schema_field.is_coordinate_list:
            item_label = (
                schema_field.name[:-1] if schema_field.name.endswith("s") else schema_field.name
            ).replace("_", " ")
            widget = CoordinateListWidget(
                name,
                item_label=item_label,
                unit=schema_field.unit,
                parent=container,
            )
            widget.setToolTip(
                f"{schema_field.label}: type rows, or drag detection boxes onto this list"
            )
            widget.edited.connect(partial(self._on_coordinate_list_edited, name))
            widget.detectionDropped.connect(self._on_coordinate_dropped)
            widget.statusMessage.connect(self._set_status)
            self._coordinate_list_widgets[name] = widget
            focus_widget = widget.add_button
        else:
            widget, focus_widget = self._create_scalar_widget(name, schema_field, container)
            self._field_widgets[name] = widget
        container_layout.addWidget(widget)
        error_label = QLabel("", container)
        error_label.setWordWrap(True)
        error_label.setFont(scaled_font(error_label.font(), 0.9))
        error_label.setStyleSheet("color: #b91c1c;")
        error_label.setVisible(False)
        container_layout.addWidget(error_label)
        self._error_labels[name] = error_label
        self._field_containers[name] = container
        target_layout.addRow(label_widget, container)
        if previous_focus is not None:
            QWidget.setTabOrder(previous_focus, focus_widget)
        return focus_widget

    @staticmethod
    def _combo_content_width(combo: QComboBox) -> int:
        combo.ensurePolished()
        policy = combo.sizeAdjustPolicy()
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        try:
            return combo.sizeHint().width()
        finally:
            combo.setSizeAdjustPolicy(policy)

    def _minimum_label_width(self) -> int:
        gap = scaled_px(2, self, minimum=1)
        badge = scaled_px(8, self, minimum=6)
        return badge + gap + scaled_px(8, self, minimum=4)

    def _available_scalar_width(self) -> int:
        if self._syncing_scalar_widths:
            return 0
        viewport_width = self.scroll_area.viewport().width()
        if viewport_width <= 0:
            return 0
        spacing = self.core_form_layout.horizontalSpacing()
        margins = self.form_container_layout.contentsMargins()
        available = (
            viewport_width
            - spacing
            - self._minimum_label_width()
            - margins.left()
            - margins.right()
        )
        return max(0, available - scaled_px(2, self, minimum=1))

    def _apply_scalar_widths(self) -> None:
        if self._syncing_scalar_widths:
            return
        widgets = [widget for widget in self._field_widgets.values() if widget is not None]
        if not widgets:
            return
        width = max(_scalar_base_width(widget) for widget in widgets)
        for widget in widgets:
            if isinstance(widget, QComboBox):
                width = max(width, self._combo_content_width(widget))
        available = self._available_scalar_width()
        if available > 0:
            width = min(width, available)
        width = max(width, min(_scalar_base_width(widget) for widget in widgets))
        self._syncing_scalar_widths = True
        try:
            for widget in widgets:
                if (
                    widget.minimumWidth() != width
                    or widget.maximumWidth() != width
                    or widget.width() != width
                ):
                    widget.setFixedWidth(width)
        finally:
            self._syncing_scalar_widths = False

    def _create_scalar_widget(
        self, name: str, schema_field: SchemaField, parent: QWidget
    ) -> tuple[QWidget, QWidget]:
        field_type = schema_field.field_type
        if field_type == "enum" or field_type == "boolean":
            combo = _EventComboBox(parent)
            combo.addItem("", None)
            if field_type == "boolean":
                combo.addItem("true", True)
                combo.addItem("false", False)
            else:
                for choice in schema_field.choices:
                    combo.addItem(self._choice_label(name, choice), choice)
            _configure_scalar_combo(combo)
            combo.currentIndexChanged.connect(partial(self._on_scalar_changed, name))
            return combo, combo
        edit = QLineEdit(parent)
        _configure_scalar_width(edit)
        edit.textChanged.connect(partial(self._on_scalar_changed, name))
        if field_type == "timestamp":
            edit.setPlaceholderText("MM:SS")
            edit.setToolTip("Match time in MM:SS format (legacy MM.SS input is also accepted)")
        elif field_type == "integer":
            edit.setPlaceholderText("whole number")
        elif field_type == "float":
            edit.setPlaceholderText("number")
            if schema_field.unit:
                edit.setToolTip(f"Value in {schema_field.unit}")
        elif field_type == "json":
            edit.setPlaceholderText("JSON object")
        else:
            edit.setPlaceholderText(schema_field.label.lower())
        return edit, edit

    def _choice_label(self, name: str, choice: Any) -> str:
        if name == "team":
            label = self._team_labels.get(str(choice))
            if label and label != str(choice):
                return f"{choice} — {label}"
        return str(choice)

    def set_team_labels(self, labels: dict[str, str] | None) -> None:
        self._team_labels = (
            {str(key): str(value) for key, value in labels.items() if str(value).strip()}
            if labels
            else {}
        )
        widget = self._field_widgets.get("team")
        if not isinstance(widget, QComboBox):
            return
        blocked = widget.blockSignals(True)
        try:
            for index in range(widget.count()):
                choice = widget.itemData(index)
                if choice is None:
                    continue
                widget.setItemText(index, self._choice_label("team", choice))
        finally:
            widget.blockSignals(blocked)
        self._apply_scalar_widths()
        self._update_field_column_min_width(self.field_names_visible())
        self._sync_label_column_width()

    def set_team_lineups(self, lineups: dict[str, object] | None) -> None:
        normalized: dict[str, frozenset[str]] = {}
        if isinstance(lineups, dict):
            for team_id, players in lineups.items():
                if isinstance(players, (str, bytes)):
                    continue
                try:
                    cleaned = frozenset(
                        str(player).strip() for player in players if str(player).strip()
                    )
                except TypeError:
                    continue
                if cleaned:
                    normalized[str(team_id)] = cleaned
        self._team_lineups = normalized
        if hasattr(self, "save_button"):
            self._refresh_validation_display()

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def template(self) -> EventTemplate | None:
        return self._active_template

    @property
    def video_context(self) -> VideoFrameContext | None:
        return self._video_context

    def current_record(self) -> EventRecord:
        return self._draft

    def current_event_type(self) -> str:
        data = self.event_type_combo.currentData()
        if isinstance(data, str) and data:
            return data
        return self._draft.event_type

    def field_names_visible(self) -> list[str]:
        if self._active_template is None:
            return []
        return [item.name for item in self._editor_visible_fields(self._active_template)]

    def field_widget(self, name: str) -> QWidget | None:
        if name in self._coordinate_widgets:
            return self._coordinate_widgets[name]
        if name in self._coordinate_list_widgets:
            return self._coordinate_list_widgets[name]
        return self._field_widgets.get(name)

    def coordinate_widget(self, name: str) -> CoordinatePairWidget | None:
        return self._coordinate_widgets.get(name)

    def coordinate_list_widget(self, name: str) -> CoordinateListWidget | None:
        return self._coordinate_list_widgets.get(name)

    def field_label_widget(self, name: str) -> QLabel | None:
        return self._name_labels.get(name)

    def badge_text(self, name: str) -> str:
        label = self._badge_labels.get(name)
        if isinstance(label, _SourceBadgeLabel):
            return label.source_text()
        return label.text() if label is not None else ""

    def is_busy(self) -> bool:
        return self._busy

    def request_save(self) -> None:
        if self.save_button.isEnabled():
            self._on_save_clicked()

    def cycle_event_type(self) -> bool:
        combo = self.event_type_combo
        if self._busy or not self._project_enabled or not combo.isEnabled():
            return False
        if combo.count() < 2:
            return False
        combo.setCurrentIndex((combo.currentIndex() + 1) % combo.count())
        return True

    def cycle_field_value(self, name: str) -> bool:
        if self._busy or not self._project_enabled:
            return False
        widget = self._field_widgets.get(name)
        if not isinstance(widget, QComboBox) or not widget.isEnabled():
            return False
        indices = [index for index in range(widget.count()) if widget.itemData(index) is not None]
        if len(indices) < 2:
            return False
        current = widget.currentIndex()
        if current in indices:
            next_index = indices[(indices.index(current) + 1) % len(indices)]
        else:
            next_index = indices[0]
        widget.setCurrentIndex(next_index)
        return True

    def _can_delete_current(self) -> bool:
        return (
            self._project_enabled
            and not self._busy
            and self._mode == "edit"
            and self._draft.id is not None
        )

    def request_delete(self) -> None:
        if self._can_delete_current():
            self._on_delete_clicked()

    def is_project_enabled(self) -> bool:
        return self._project_enabled

    def set_project_enabled(self, enabled: bool) -> None:
        self._project_enabled = bool(enabled)
        self._apply_enabled_state()

    def _apply_enabled_state(self) -> None:
        can_edit = self._project_enabled and not self._busy
        self.event_type_combo.setEnabled(can_edit)
        self.save_button.setEnabled(can_edit)
        self.clear_button.setEnabled(can_edit)
        for widget in self._field_widgets.values():
            widget.setEnabled(can_edit)
        for widget in self._coordinate_widgets.values():
            widget.setEnabled(can_edit)
        for widget in self._coordinate_list_widgets.values():
            widget.setEnabled(can_edit)

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self._apply_enabled_state()

    def refresh_active_template(self) -> None:
        self._refresh_event_type_labels()
        if self._mode != "new":
            return
        event_type = self._draft.event_type
        template = self._template_for_type(event_type)
        if template is None:
            return
        self._player_fill_target = None
        self._active_template = template
        self._build_form(template)
        self._sync_widgets_from_draft()
        self._refresh_validation_display()

    def _refresh_event_type_labels(self) -> None:
        self._updating = True
        try:
            for template in self._templates.all_templates():
                index = self.event_type_combo.findData(template.event_type)
                if index >= 0:
                    self.event_type_combo.setItemText(index, template.label)
        finally:
            self._updating = False

    def _select_event_type_combo(self, event_type: str) -> None:
        index = self.event_type_combo.findData(event_type)
        blocked = self.event_type_combo.blockSignals(True)
        try:
            if index >= 0:
                self.event_type_combo.setCurrentIndex(index)
        finally:
            self.event_type_combo.blockSignals(blocked)

    def _template_for_type(self, event_type: str) -> EventTemplate | None:
        template = self._templates.maybe_get(event_type)
        return template

    def _apply_template_defaults(self, draft: EventRecord, template: EventTemplate) -> EventRecord:
        values: dict[str, Any] = {}
        for template_field in template.fields:
            if template_field.default is not None and draft.get_value(template_field.name) is None:
                values[template_field.name] = template_field.default
        return draft.set_values(values) if values else draft

    def _default_score_for_event_type(self, event_type: str, template: EventTemplate) -> int | None:
        defaults = {
            "pass": 1,
            "dribble": 1,
            "penalty": 1,
            "shot": 0,
            "cross": 0,
        }
        if event_type not in defaults:
            return None
        score_field = self._schema.fields_by_name.get("score")
        if score_field is None:
            return None
        allowed = score_field.constraints.get("allowed_event_types")
        if isinstance(allowed, list) and event_type not in allowed:
            return None
        if not any(
            template_field.name == "score" and template_field.visible
            for template_field in template.fields
        ):
            return None
        return defaults[event_type]

    def _apply_default_score(
        self, draft: EventRecord, event_type: str, template: EventTemplate
    ) -> EventRecord:
        if draft.get_value("score") is not None:
            return draft
        default_score = self._default_score_for_event_type(event_type, template)
        if default_score is None:
            return draft
        return draft.set_values({"score": default_score})

    def start_new_event(
        self,
        context: VideoFrameContext | None = None,
        event_type: str | None = None,
        *,
        focus_field: bool = True,
    ) -> None:
        self._errors_visible = False
        self._parse_errors.clear()
        self._manual_fields.clear()
        self._auto_filled_fields.clear()
        self._player_fill_target = None
        self._player_fill_teams.clear()
        if context is not None:
            self._video_context = context
        normalized = event_type or (self._schema.event_types[0] if self._schema.event_types else "")
        try:
            normalized = self._schema.normalize_event_type(normalized)
        except ValueError:
            normalized = self._schema.event_types[0] if self._schema.event_types else ""
        template = self._template_for_type(normalized)
        if template is None and self._schema.event_types:
            normalized = self._schema.event_types[0]
            template = self._template_for_type(normalized)
        if template is None:
            raise ValueError("No event templates are available for new events")
        self._mode = "new"
        self._active_template = template
        draft = EventRecord(half=None, match_time_ms=None, event_type=normalized)
        draft = self._apply_template_defaults(draft, template)
        draft = self._apply_default_score(draft, normalized, template)
        if self._last_team is not None and any(
            field.name == "team" and field.visible for field in template.fields
        ):
            draft = draft.set_values({"team": self._last_team})
        if context is not None:
            draft = draft.set_values(
                {"half": context.half, "time": context.match_time_ms}
            ).with_metadata(
                video_elapsed_ms=context.elapsed_ms,
                frame_index=context.frame_index,
                video_pts=context.pts,
                video_time_base=context.time_base,
            )
        else:
            draft = draft.with_metadata(
                video_elapsed_ms=None,
                frame_index=None,
                video_pts=None,
                video_time_base=None,
            )
        self._draft = draft
        self._select_event_type_combo(normalized)
        self._build_form(template)
        self._sync_widgets_from_draft()
        self._refresh_validation_display()
        self._apply_enabled_state()
        self._emit_team_selected()
        if focus_field:
            self._focus_first_field()

    def load_event(self, record: EventRecord, template: EventTemplate) -> None:
        self._errors_visible = False
        self._parse_errors.clear()
        self._manual_fields.clear()
        self._auto_filled_fields.clear()
        self._player_fill_target = None
        self._player_fill_teams.clear()
        self._mode = "edit"
        self._active_template = template
        self._draft = record
        if record.team is not None:
            self._last_team = record.team
        self._select_event_type_combo(record.event_type)
        self._build_form(template)
        self._sync_widgets_from_draft()
        self._refresh_validation_display()
        self._apply_enabled_state()
        self._emit_team_selected()
        self._focus_first_field()

    def _emit_team_selected(self) -> None:
        team = self._draft.team if self._draft is not None else None
        selected: int | None = None
        if not isinstance(team, bool):
            if isinstance(team, int) and team in (1, 2):
                selected = team
            elif isinstance(team, str) and team.strip() in {"1", "2"}:
                selected = int(team.strip())
        self.teamSelected.emit(selected)

    def prepare_next_event_after_save(
        self,
        previous: EventRecord,
        context: VideoFrameContext | None = None,
    ) -> None:
        event_type = str(previous.event_type or "").strip().lower()
        swap_team = (
            event_type in {"pass", "dribble"} and previous.score == 0 and previous.team in (1, 2)
        )
        next_team = 3 - previous.team if swap_team else previous.team
        if next_team is not None:
            self._last_team = next_team
        next_type = (
            "pass"
            if "pass" in self._schema.event_types
            else (self._schema.event_types[0] if self._schema.event_types else "")
        )
        self.start_new_event(context=context, event_type=next_type, focus_field=False)
        values: dict[str, Any] = {}
        if next_team is not None:
            values["team"] = next_team
        if previous.to_player is not None and previous.event_type != "substitution":
            values["from"] = previous.to_player
        elif event_type == "dribble" and previous.score == 1 and previous.from_player is not None:
            values["from"] = previous.from_player
        if previous.half is not None:
            values["half"] = previous.half
        values["time"] = None
        values["frame"] = None
        self._draft = self._draft.set_values(values)
        self._draft = self._draft.with_metadata(
            video_elapsed_ms=None,
            frame_index=None,
            video_pts=None,
            video_time_base=None,
        )
        self._sync_widgets_from_draft()
        self._refresh_validation_display()
        self._emit_team_selected()
        focused = QApplication.focusWidget()
        if focused is not None and (focused is self or self.isAncestorOf(focused)):
            focused.clearFocus()

    def set_video_context(self, context: VideoFrameContext | None) -> None:
        self._video_context = context

    def _apply_context_to_draft(self, context: VideoFrameContext, *, refresh: bool = True) -> None:
        self._draft = self._draft.set_values(
            {"half": context.half, "time": context.match_time_ms}
        ).with_metadata(
            video_elapsed_ms=context.elapsed_ms,
            frame_index=context.frame_index,
            video_pts=context.pts,
            video_time_base=context.time_base,
        )
        self._manual_fields.discard("half")
        self._manual_fields.discard("time")
        self._manual_fields.discard("frame")
        self._parse_errors.pop("half", None)
        self._parse_errors.pop("time", None)
        self._parse_errors.pop("frame", None)
        self._sync_widgets_from_draft()
        if refresh:
            self._refresh_validation_display()

    def apply_current_video_frame(self) -> None:
        context = self._video_context
        if context is None:
            self._set_status("No video frame is available.")
            return
        if self._busy:
            return
        self._errors_visible = True
        self._apply_context_to_draft(context, refresh=False)
        self._update_badges()
        self._refresh_validation_display()
        clock = format_clock(context.match_time_ms)
        self._set_status(f"Half and match time set from current video frame ({clock}).")

    def sync_to_video_context(self, *, highlight: bool = False) -> bool:
        context = self._video_context
        if context is None or self._busy:
            return False
        self._apply_context_to_draft(context)
        if highlight:
            self._highlight_aligned_time_fields()
        return True

    def _highlight_aligned_time_fields(self) -> None:
        highlighted = {
            name
            for name in ("frame", "time")
            if isinstance(self._field_widgets.get(name), QLineEdit)
        }
        self._highlight_timer.stop()
        self._highlight_fade_timer.stop()
        self._highlight_fade_elapsed_ms = 0
        self._highlighted_fields = highlighted
        for name in highlighted:
            widget = self._field_widgets.get(name)
            if isinstance(widget, QLineEdit) and name not in self._highlight_base_palettes:
                self._highlight_base_palettes[name] = QPalette(widget.palette())
        if highlighted:
            self._highlight_timer.start(ALIGN_HIGHLIGHT_MS)
        self._refresh_validation_display()

    def _start_alignment_highlight_fade(self) -> None:
        self._highlight_timer.stop()
        if not self._highlighted_fields:
            return
        self._highlight_fade_elapsed_ms = 0
        self._highlight_fade_timer.start(ALIGN_HIGHLIGHT_FADE_INTERVAL_MS)

    def _advance_alignment_highlight_fade(self) -> None:
        if not self._highlighted_fields:
            self._highlight_fade_timer.stop()
            return
        self._highlight_fade_elapsed_ms += ALIGN_HIGHLIGHT_FADE_INTERVAL_MS
        if self._highlight_fade_elapsed_ms >= ALIGN_HIGHLIGHT_FADE_MS:
            self._highlight_fade_timer.stop()
            self._highlighted_fields.clear()
            self._refresh_validation_display()
            return
        self._refresh_validation_display()

    def _highlight_strength(self) -> float:
        if self._highlight_fade_elapsed_ms <= 0:
            return 1.0
        progress = self._highlight_fade_elapsed_ms / ALIGN_HIGHLIGHT_FADE_MS
        return max(0.0, 1.0 - progress)

    @staticmethod
    def _blend_highlight_color(highlight: QColor, base: QColor, strength: float) -> QColor:
        clamped = max(0.0, min(1.0, strength))
        return QColor(
            round(base.red() + (highlight.red() - base.red()) * clamped),
            round(base.green() + (highlight.green() - base.green()) * clamped),
            round(base.blue() + (highlight.blue() - base.blue()) * clamped),
        )

    def _apply_highlight_palette(self, name: str, widget: QLineEdit, strength: float) -> None:
        base = self._highlight_base_palettes.get(name)
        if base is None:
            base = QPalette(widget.palette())
            self._highlight_base_palettes[name] = base
        palette = QPalette(base)
        palette.setColor(
            QPalette.ColorRole.Base,
            self._blend_highlight_color(
                _ALIGN_HIGHLIGHT_BACKGROUND,
                base.color(QPalette.ColorRole.Base),
                strength,
            ),
        )
        palette.setColor(
            QPalette.ColorRole.Text,
            self._blend_highlight_color(
                _ALIGN_HIGHLIGHT_TEXT,
                base.color(QPalette.ColorRole.Text),
                strength,
            ),
        )
        widget.setPalette(palette)

    def _restore_highlight_palette(self, name: str, widget: QLineEdit) -> None:
        original = self._highlight_base_palettes.pop(name, None)
        if original is not None:
            widget.setPalette(original)

    def _on_event_type_changed(self, _index: int) -> None:
        if self._updating or self._busy:
            return
        new_type = self.event_type_combo.currentData()
        if not isinstance(new_type, str) or not new_type:
            return
        template = self._template_for_type(new_type)
        if template is None:
            self._set_status(f"No template defined for event type {new_type!r}.")
            self._select_event_type_combo(self._draft.event_type)
            return
        self._active_template = template
        self._player_fill_target = None
        old_type = self._draft.event_type
        self._draft = self._draft.set_values({"event": new_type})
        if self._draft.event_type != old_type:
            self._draft = self._apply_template_defaults(self._draft, template)
            template_sets_score = any(
                template_field.name == "score" and template_field.default is not None
                for template_field in template.fields
            )
            if (
                not template_sets_score
                and "score" not in self._manual_fields
                and (self._mode == "new" or self._draft.get_value("score") is None)
            ):
                default_score = self._default_score_for_event_type(new_type, template)
                self._draft = self._draft.set_values({"score": default_score})
        self._parse_errors.clear()
        self._build_form(template)
        self._sync_widgets_from_draft()
        self._refresh_validation_display()

    def _sync_widgets_from_draft(self) -> None:
        if self._active_template is None:
            return
        self._updating = True
        try:
            for template_field in self._editor_visible_fields(self._active_template):
                name = template_field.name
                if name not in self._schema.fields_by_name:
                    continue
                schema_field = self._schema.field(name)
                if schema_field.is_coordinate_pair and name in self._coordinate_widgets:
                    x_name, y_name = schema_field.components
                    widget = self._coordinate_widgets[name]
                    widget.set_values(
                        self._component_format(x_name, self._draft.get_value(x_name)),
                        self._component_format(y_name, self._draft.get_value(y_name)),
                    )
                    continue
                if schema_field.is_coordinate_list and name in self._coordinate_list_widgets:
                    value = self._draft.get_value(name)
                    self._coordinate_list_widgets[name].set_pairs(
                        value if isinstance(value, (list, tuple)) else None
                    )
                    continue
                widget = self._field_widgets.get(name)
                if widget is None:
                    continue
                value = self._draft.get_value(name)
                if isinstance(widget, QComboBox):
                    if value is None:
                        widget.setCurrentIndex(0)
                    else:
                        index = widget.findData(value)
                        widget.setCurrentIndex(index if index >= 0 else 0)
                elif isinstance(widget, QLineEdit):
                    widget.setText(format_field_value(schema_field, value))
        finally:
            self._updating = False
        self._update_badges()

    def _update_badges(self) -> None:
        if self._active_template is None:
            return
        for template_field in self._editor_visible_fields(self._active_template):
            label = self._badge_labels.get(template_field.name)
            if label is None:
                continue
            source = template_field.source
            base = _SOURCE_TEXT.get(source, source)
            if template_field.name in self._manual_fields:
                if source in {"video", "detection"}:
                    label.set_source_text(f"{base} (manual override)")
                else:
                    label.set_source_text("manual *")
            elif template_field.name in self._auto_filled_fields:
                label.set_source_text(_SOURCE_TEXT["detection"])
            else:
                label.set_source_text(base)

    def _on_scalar_changed(self, name: str, *_args: Any) -> None:
        if self._updating or self._busy:
            return
        widget = self._field_widgets.get(name)
        if widget is None:
            return
        schema_field = self._schema.field(name)
        self._manual_fields.add(name)
        if name in self._highlighted_fields:
            self._highlighted_fields.discard(name)
            if not self._highlighted_fields:
                self._highlight_timer.stop()
                self._highlight_fade_timer.stop()
                self._highlight_fade_elapsed_ms = 0
        if name in {"from", "to"}:
            self._player_fill_target = "to" if name == "from" else "from"
            self._player_fill_teams.pop(name, None)
        if isinstance(widget, QComboBox):
            value = widget.currentData()
            self._parse_errors.pop(name, None)
        else:
            assert isinstance(widget, QLineEdit)
            try:
                value = parse_field_text(schema_field, widget.text())
                self._parse_errors.pop(name, None)
            except ValueError as exc:
                self._parse_errors[name] = str(exc)
                self._errors_visible = True
                self._update_badges()
                self._refresh_validation_display()
                return
        if name == "team" and value is not None:
            self._last_team = value
        self._draft = self._draft.set_values({name: value})
        self._errors_visible = True
        self._update_badges()
        self._refresh_validation_display()
        if name == "team":
            self._emit_team_selected()

    def _parse_coordinate_widget(self, name: str) -> tuple[Any, Any] | None:
        schema_field = self._schema.field(name)
        widget = self._coordinate_widgets[name]
        x_name, y_name = schema_field.components
        x_text, y_text = widget.texts()
        errors: list[str] = []
        x_value: Any = None
        y_value: Any = None
        x_field = self._schema.fields_by_name.get(x_name)
        y_field = self._schema.fields_by_name.get(y_name)
        try:
            if x_field is None:
                raise ValueError("unknown x component")
            x_value = parse_field_text(x_field, x_text)
        except ValueError as exc:
            errors.append(f"x: {exc}")
        try:
            if y_field is None:
                raise ValueError("unknown y component")
            y_value = parse_field_text(y_field, y_text)
        except ValueError as exc:
            errors.append(f"y: {exc}")
        if errors:
            self._parse_errors[name] = "; ".join(errors)
            return None
        self._parse_errors.pop(name, None)
        return x_value, y_value

    def _on_coordinate_edited(self, name: str) -> None:
        if self._updating or self._busy:
            return
        self._manual_fields.add(name)
        parsed = self._parse_coordinate_widget(name)
        self._errors_visible = True
        if parsed is not None:
            schema_field = self._schema.field(name)
            x_name, y_name = schema_field.components
            self._draft = self._draft.set_values({x_name: parsed[0], y_name: parsed[1]})
        self._update_badges()
        self._refresh_validation_display()

    @staticmethod
    def _parse_list_coordinate_text(text: str, bound: float, label: str) -> float:
        try:
            value = float(text.strip())
        except ValueError as exc:
            raise ValueError(f"{label} must be a number") from exc
        if not math.isfinite(value):
            raise ValueError(f"{label} must be a finite number")
        if value < 0 or value > bound:
            raise ValueError(f"{label} must be between 0 and {bound:g} m")
        return value

    def _on_coordinate_list_edited(self, name: str) -> None:
        if self._updating or self._busy:
            return
        schema_field = self._schema.field(name)
        widget = self._coordinate_list_widgets[name]
        bound_x, bound_y = schema_field.bounds or (105.0, 68.0)
        pairs: list[list[float]] = []
        errors: list[str] = []
        for index, (x_text, y_text) in enumerate(widget.pairs_text(), start=1):
            x_stripped = x_text.strip()
            y_stripped = y_text.strip()
            if not x_stripped and not y_stripped:
                continue
            if not x_stripped or not y_stripped:
                errors.append(f"item {index}: requires both x and y coordinates")
                continue
            try:
                x_value = self._parse_list_coordinate_text(x_stripped, bound_x, "x")
                y_value = self._parse_list_coordinate_text(y_stripped, bound_y, "y")
            except ValueError as exc:
                errors.append(f"item {index}: {exc}")
                continue
            pairs.append([x_value, y_value])
        self._manual_fields.add(name)
        self._errors_visible = True
        if errors:
            self._parse_errors[name] = "; ".join(errors)
            self._update_badges()
            self._refresh_validation_display()
            return
        self._parse_errors.pop(name, None)
        self._draft = self._draft.set_values({name: pairs or None})
        self._update_badges()
        self._refresh_validation_display()

    def _on_coordinate_dropped(self, name: str, payload: object) -> None:
        if not isinstance(payload, DetectionDragPayload):
            return
        self.handle_detection_drop(name, payload)

    def handle_detection_drop(self, field_name: str, payload: DetectionDragPayload) -> bool:
        if self._busy:
            return False
        is_list = field_name in self._coordinate_list_widgets
        if field_name not in self._coordinate_widgets and not is_list:
            return False
        if payload.pitch_coordinates is None:
            self._set_status(
                f"{payload.kind.title()} {payload.source_id} has no pitch coordinates "
                "(calibration unavailable); coordinates were not filled."
            )
            return False
        field = self._schema.field(field_name)
        if is_list:
            x_value, y_value = payload.pitch_coordinates
            current = self._draft.get_value(field_name)
            pairs = [
                [float(pair[0]), float(pair[1])]
                for pair in (current if isinstance(current, (list, tuple)) else [])
                if isinstance(pair, (list, tuple)) and len(pair) == 2
            ]
            pairs.append([float(x_value), float(y_value)])
            self._draft = self._draft.set_values({field_name: pairs})
            self._manual_fields.add(field_name)
            self._parse_errors.pop(field_name, None)
            self._sync_widgets_from_draft()
            self._refresh_validation_display()
            self._set_status(
                f"{field.label} added from {payload.kind.title()} {payload.source_id} "
                f"({format_number(x_value)}, {format_number(y_value)}) m via drag-and-drop."
            )
            return True
        x_name, y_name = field.components
        x_value, y_value = payload.pitch_coordinates
        self._draft = self._draft.set_values({x_name: x_value, y_name: y_value})
        self._manual_fields.add(field_name)
        self._parse_errors.pop(field_name, None)
        self._sync_widgets_from_draft()
        self._refresh_validation_display()
        self._set_status(
            f"{field.label} filled from {payload.kind.title()} {payload.source_id} "
            f"({format_number(x_value)}, {format_number(y_value)}) m via drag-and-drop."
        )
        return True

    def _auto_fill_candidates(self) -> list[TemplateField]:
        if self._active_template is None:
            return []
        candidates: list[TemplateField] = []
        for template_field in self._editor_visible_fields(self._active_template):
            if not template_field.auto_fill_on_select:
                continue
            schema_field = self._schema.fields_by_name.get(template_field.name)
            if schema_field is not None and schema_field.is_coordinate_pair:
                candidates.append(template_field)
        return candidates

    def _coordinate_pair_is_empty(self, field_name: str) -> bool:
        field = self._schema.field(field_name)
        x_name, y_name = field.components
        return self._draft.get_value(x_name) is None and self._draft.get_value(y_name) is None

    def fill_coordinates_from_detection(
        self, pitch_coordinates: tuple[float, float] | None, detection_label: str
    ) -> tuple[bool, str]:
        if self._mode != "new" or self._active_template is None:
            return False, ""
        candidates = self._auto_fill_candidates()
        if not candidates:
            return False, ""
        available = [item for item in candidates if item.name not in self._manual_fields]
        if not available:
            field = self._schema.field(candidates[0].name)
            return (
                False,
                f"{field.label} kept because it was manually edited; "
                "drag the detection box onto the field to replace it.",
            )
        if pitch_coordinates is None:
            field = self._schema.field(available[0].name)
            return (
                False,
                f"{detection_label} has no pitch coordinates (calibration unavailable); "
                f"{field.label} was not auto-filled.",
            )
        target = next(
            (item for item in available if self._coordinate_pair_is_empty(item.name)),
            None,
        )
        if target is None:
            labels = " and ".join(self._schema.field(item.name).label for item in available)
            return (
                False,
                f"{labels} already filled; drag a detection box onto the field to replace it.",
            )
        field = self._schema.field(target.name)
        x_value, y_value = pitch_coordinates
        x_name, y_name = field.components
        self._draft = self._draft.set_values({x_name: x_value, y_name: y_value})
        self._auto_filled_fields.add(target.name)
        self._parse_errors.pop(target.name, None)
        self._sync_widgets_from_draft()
        self._refresh_validation_display()
        message = (
            f"{field.label} auto-filled from {detection_label} "
            f"({format_number(x_value)}, {format_number(y_value)}) m."
        )
        next_target = next(
            (
                item
                for item in available
                if item.name != target.name and self._coordinate_pair_is_empty(item.name)
            ),
            None,
        )
        if next_target is not None:
            next_field = self._schema.field(next_target.name)
            message += f" Next click fills {next_field.label}."
        return True, message

    def _player_fill_candidates(self) -> list[str]:
        if self._active_template is None:
            return []
        visible = {
            template_field.name
            for template_field in self._editor_visible_fields(self._active_template)
        }
        return [name for name in ("from", "to") if name in visible]

    def fill_player_number(self, player_id: str, team_id: str | None = None) -> bool:
        if self._busy or not self._project_enabled:
            return False
        candidates = self._player_fill_candidates()
        if not candidates:
            self._set_status("This event type has no player number fields to fill.")
            return False
        target = self._player_fill_target if self._player_fill_target in candidates else None
        empty = [name for name in candidates if self._draft.get_value(name) is None]
        if target is not None and target in empty:
            pass
        elif empty:
            target = empty[0]
        elif target is None:
            target = candidates[0]
        schema_field = self._schema.field(target)
        try:
            value = parse_field_text(schema_field, str(player_id))
        except ValueError as exc:
            self._set_status(f"Could not fill {self._field_label(target, schema_field)}: {exc}")
            return False
        self._draft = self._draft.set_values({target: value})
        self._manual_fields.add(target)
        self._parse_errors.pop(target, None)
        if team_id:
            self._player_fill_teams[target] = str(team_id)
        else:
            self._player_fill_teams.pop(target, None)
        remaining = [name for name in candidates if name != target]
        self._player_fill_target = remaining[0] if remaining else target
        self._sync_widgets_from_draft()
        self._refresh_validation_display()
        source = f"Team {team_id} formation" if team_id else "formation"
        label = self._field_label(target, schema_field)
        message = f"{label} set to {player_id} from {source}."
        if remaining:
            next_field = self._schema.field(self._player_fill_target)
            message += (
                f" Next click fills {self._field_label(self._player_fill_target, next_field)}."
            )
        if team_id and (self._draft.team is None or str(self._draft.team) != str(team_id)):
            if self._draft.team is None:
                message += f" Team {team_id} formation does not match: no Team is selected."
            else:
                message += (
                    f" Team {team_id} formation does not match selected Team {self._draft.team}."
                )
        self._set_status(message)
        return True

    def _player_fill_team_issues(self) -> list[ValidationIssue]:
        if self._active_template is None or not self._player_fill_teams:
            return []
        visible = {item.name for item in self._editor_visible_fields(self._active_template)}
        issues: list[ValidationIssue] = []
        for name, source_team in self._player_fill_teams.items():
            if name not in visible:
                continue
            value = self._draft.get_value(name)
            if value is None:
                continue
            selected = self._draft.team
            if selected is not None and str(selected) == str(source_team):
                continue
            if selected is None:
                message = (
                    f"{value} was chosen from Team {source_team} formation, but no Team is selected"
                )
            else:
                message = (
                    f"{value} was chosen from Team {source_team} formation, "
                    f"but Team {selected} is selected"
                )
            issues.append(ValidationIssue(name, message))
        return issues

    def _player_lineup_issues(self, existing_fields: set[str]) -> list[ValidationIssue]:
        if self._active_template is None or self._draft.team is None:
            return []
        roster = self._team_lineups.get(str(self._draft.team))
        if not roster:
            return []
        visible = {item.name for item in self._editor_visible_fields(self._active_template)}
        event_type = str(self._draft.event_type or "").strip().lower()
        if event_type in {"substitution", "sub"}:
            if self._mode == "edit":
                return []
            names: tuple[str, ...] = ("from",)
        else:
            names = ("from", "to")
        issues: list[ValidationIssue] = []
        for name in names:
            if name not in visible or name in existing_fields or name in self._parse_errors:
                continue
            value = self._draft.get_value(name)
            if value is None or str(value).strip() in roster:
                continue
            issues.append(
                ValidationIssue(
                    name,
                    f"{value} is not in the Team {self._draft.team} config lineup",
                )
            )
        return issues

    def validate_draft(self) -> list[ValidationIssue]:
        issues = [
            ValidationIssue(field=name, message=message)
            for name, message in self._parse_errors.items()
        ]
        if self._active_template is not None:
            issues.extend(validate_event_record(self._draft, self._schema, self._active_template))
        else:
            issues.extend(validate_event_record(self._draft, self._schema))
        issues.extend(self._player_fill_team_issues())
        existing_fields = {issue.field for issue in issues}
        issues.extend(self._player_lineup_issues(existing_fields))
        return issues

    def _format_issue_for_field(self, name: str, issue: ValidationIssue) -> str:
        if issue.field == name:
            return issue.message
        schema_field = self._schema.fields_by_name.get(issue.field)
        if schema_field is not None:
            return f"{self._field_label(issue.field, schema_field)}: {issue.message}"
        return f"{issue.field}: {issue.message}" if issue.field else issue.message

    def _field_label(self, name: str, schema_field: SchemaField) -> str:
        event_type = self._draft.event_type if self._draft is not None else None
        if event_type == "substitution":
            if name == "from":
                return "Player out"
            if name == "to":
                return "Player in"
        return schema_field.label

    def _format_issue_for_status(self, issue: ValidationIssue) -> str:
        if not issue.field:
            return issue.message
        schema_field = self._schema.fields_by_name.get(issue.field)
        if schema_field is None:
            return f"{issue.field}: {issue.message}"
        return f"{self._field_label(issue.field, schema_field)}: {issue.message}"

    def _issues_for_visible_field(self, name: str, issues: list[ValidationIssue]) -> list[str]:
        schema_field = self._schema.fields_by_name.get(name)
        matching_fields = {name}
        if schema_field is not None and schema_field.is_coordinate_pair:
            matching_fields.update(schema_field.components)
        messages: list[str] = []
        for issue in issues:
            if issue.field in matching_fields:
                messages.append(self._format_issue_for_field(name, issue))
        return messages

    def _refresh_validation_display(self) -> list[ValidationIssue]:
        issues = self.validate_draft()
        visible_issues = issues if self._errors_visible else []
        self._show_validation_issues(visible_issues)
        return issues

    def _show_validation_issues(self, visible_issues: list[ValidationIssue]) -> None:
        key = (
            tuple((issue.field, issue.message) for issue in visible_issues),
            tuple(sorted(self._highlighted_fields)),
            self._highlight_fade_elapsed_ms,
        )
        if key == self._last_validation_key:
            return
        self._last_validation_key = key
        if self._active_template is not None:
            for template_field in self._editor_visible_fields(self._active_template):
                name = template_field.name
                messages = self._issues_for_visible_field(name, visible_issues)
                error_label = self._error_labels.get(name)
                if error_label is not None:
                    error_label.setText("\n".join(messages))
                    error_label.setVisible(bool(messages))
                widget = (
                    self._coordinate_widgets.get(name)
                    or self._coordinate_list_widgets.get(name)
                    or self._field_widgets.get(name)
                )
                if isinstance(widget, (CoordinatePairWidget, CoordinateListWidget)):
                    widget.set_invalid(bool(messages))
                elif isinstance(widget, _EventComboBox):
                    widget.set_invalid(bool(messages))
                elif isinstance(widget, QComboBox):
                    widget.setStyleSheet(_INVALID_STYLE if messages else "")
                elif isinstance(widget, QLineEdit):
                    if name in self._highlighted_fields and not messages:
                        self._apply_highlight_palette(name, widget, self._highlight_strength())
                    else:
                        self._restore_highlight_palette(name, widget)
                    widget.setStyleSheet(_INVALID_STYLE if messages else "")

    def validation_errors(self) -> list[str]:
        return [str(issue) for issue in self.validate_draft()]

    def field_error_text(self, name: str) -> str:
        label = self._error_labels.get(name)
        return label.text() if label is not None else ""

    def _set_status(self, message: str) -> None:
        self.statusMessage.emit(message)

    def _focus_first_field(self) -> None:
        for widget in self._field_widgets.values():
            if isinstance(widget, QLineEdit) and widget.isEnabled():
                widget.setFocus(Qt.FocusReason.OtherFocusReason)
                return
        for widget in self._coordinate_widgets.values():
            widget.x_edit.setFocus(Qt.FocusReason.OtherFocusReason)
            return
        for widget in self._coordinate_list_widgets.values():
            widget.focus_first()
            return
        self.event_type_combo.setFocus(Qt.FocusReason.OtherFocusReason)

    def _on_save_clicked(self) -> None:
        if self._busy:
            return
        self._errors_visible = True
        issues = self._refresh_validation_display()
        if issues:
            first_field = issues[0].field
            widget = (
                self._coordinate_widgets.get(first_field)
                or self._coordinate_list_widgets.get(first_field)
                or self._field_widgets.get(first_field)
            )
            if isinstance(widget, CoordinatePairWidget):
                widget.x_edit.setFocus(Qt.FocusReason.OtherFocusReason)
            elif isinstance(widget, CoordinateListWidget):
                widget.focus_first()
            elif widget is not None:
                widget.setFocus(Qt.FocusReason.OtherFocusReason)
            reasons = "; ".join(self._format_issue_for_status(issue) for issue in issues)
            self._set_status(f"Cannot save: {reasons}")
            return
        record = self._draft
        if self._mode == "new":
            record = record.with_metadata(
                id=None,
                project_id=None,
                template_version=None,
                template_snapshot=None,
            )
        self.saveRequested.emit(record)

    def clear_draft(self, status: str = "Draft cleared — new event form.") -> bool:
        if self._busy:
            return False
        self.start_new_event(context=self._video_context)
        self._set_status(status)
        self.draftCleared.emit()
        return True

    def _on_clear_clicked(self) -> None:
        self.clear_draft()

    def _on_jump_backward_clicked(self) -> None:
        self.jumpRequested.emit(-5.0)

    def _on_jump_forward_clicked(self) -> None:
        self.jumpRequested.emit(5.0)

    def _on_delete_clicked(self) -> None:
        if not self._can_delete_current():
            return
        self.deleteRequested.emit(self._draft.id, self._draft.record_version)
