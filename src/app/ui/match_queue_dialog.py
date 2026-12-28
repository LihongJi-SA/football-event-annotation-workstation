from __future__ import annotations

import math
import os
import threading
import time
from functools import partial
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.processing.live_pipeline import MAX_PIPELINE_WORKERS
from app.processing.match_queue import (
    DEFAULT_MATCH_WORKERS,
    MatchFolder,
    MatchQueueManager,
    annotation_progress_percent,
    format_match_progress,
    is_match_folder_completed,
    match_progress_percent,
    match_report_ready,
    scan_match_folders,
)
from app.ui.responsive import fit_dialog_size, scaled_px

__all__ = [
    "MATCH_QUEUE_COLUMNS",
    "ProgressCell",
    "MatchQueueDialog",
    "format_eta_seconds",
]

MATCH_QUEUE_COLUMNS = (
    "Round",
    "Team 1",
    "Team 2",
    "Video",
    "Match Process Progress",
    "Workers",
    "Action",
    "Annotation Progress",
    "Report",
)

SORTABLE_COLUMNS = (0, 1, 2, 3)
MATCH_PROGRESS_COLUMN = 4
WORKERS_COLUMN = 5
ACTION_COLUMN = 6
ANNOTATION_PROGRESS_COLUMN = 7
REPORT_COLUMN = 8
QUEUE_ACTIVE_ROLE = int(Qt.ItemDataRole.UserRole) + 1
PROGRESS_FILL_COLOR = QColor(10, 110, 180, 225)
PROGRESS_WAVE_COLOR = QColor("#0A6EB4")
PROGRESS_SAND_COLOR = QColor("#E9D6AA")
PROGRESS_FOAM_COLOR = QColor(255, 255, 255, 175)
PROGRESS_INSET_X = 3.0
PROGRESS_INSET_Y = 3.0
PROGRESS_CORNER_RADIUS = 7.0
ACTION_START_STYLESHEET = (
    "QPushButton { background-color: #16a34a; color: #ffffff; border: 1px solid #15803d; "
    "border-radius: 6px; padding: 4px 10px; } "
    "QPushButton:hover { background-color: #15803d; border: 1px solid #166534; } "
    "QPushButton:pressed { background-color: #166534; border: 1px solid #14532d; }"
)
ACTION_PAUSE_STYLESHEET = (
    "QPushButton { background-color: #f59e0b; color: #111827; border: 1px solid #d97706; "
    "border-radius: 6px; padding: 4px 10px; } "
    "QPushButton:hover { background-color: #fbbf24; border: 1px solid #f59e0b; } "
    "QPushButton:pressed { background-color: #d97706; border: 1px solid #b45309; }"
)
ACTION_CANCEL_STYLESHEET = (
    "QPushButton { background-color: #dc2626; color: #ffffff; border: 1px solid #b91c1c; "
    "border-radius: 6px; padding: 4px 10px; } "
    "QPushButton:hover { background-color: #b91c1c; border: 1px solid #991b1b; } "
    "QPushButton:pressed { background-color: #991b1b; border: 1px solid #7f1d1d; }"
)
ACTION_COMPLETED_STYLESHEET = (
    "QPushButton { background-color: #dcfce7; color: #166534; border: 1px solid #86efac; "
    "border-radius: 6px; padding: 4px 10px; } "
    "QPushButton:disabled { background-color: #dcfce7; color: #166534; "
    "border: 1px solid #86efac; }"
)
ACTION_NO_VIDEO_STYLESHEET = (
    "QPushButton { background-color: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; "
    "border-radius: 6px; padding: 4px 10px; } "
    "QPushButton:disabled { background-color: #fee2e2; color: #991b1b; "
    "border: 1px solid #fca5a5; }"
)
ACTION_NO_REPORT_STYLESHEET = (
    "QPushButton { background-color: #fef9c3; color: #854d0e; border: 1px solid #fde047; "
    "border-radius: 6px; padding: 4px 10px; } "
    "QPushButton:disabled { background-color: #fef9c3; color: #854d0e; "
    "border: 1px solid #fde047; }"
)


def _set_action_button_style(button: QPushButton, stylesheet: str) -> None:
    if button.styleSheet() != stylesheet:
        button.setStyleSheet(stylesheet)


def _mark(available: bool) -> str:
    return "√" if available else "×"


def _same_library_path(left: Path, right: Path | None) -> bool:
    if right is None:
        return False
    return os.path.normcase(os.path.abspath(str(left))) == os.path.normcase(
        os.path.abspath(str(right))
    )


def _create_mark_font(base: QFont) -> QFont:
    font = QFont(base)
    font.setBold(False)
    font.setItalic(False)
    if base.pointSizeF() > 0:
        font.setPointSizeF(base.pointSizeF() + 4.0)
    elif base.pixelSize() > 0:
        font.setPixelSize(base.pixelSize() + 5)
    return font


def _apply_mark_style(item: QTableWidgetItem, available: bool, font: QFont | None = None) -> None:
    item.setText(_mark(available))
    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    if font is not None:
        item.setFont(font)


def format_eta_seconds(seconds: float | None) -> str:
    if seconds is None:
        return "--:--"
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return "--:--"
    if not math.isfinite(value) or value < 0:
        return "--:--"
    total = int(value)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class ProgressCell(QWidget):
    def __init__(self, parent: QWidget | None = None, *, show_eta: bool = True) -> None:
        super().__init__(parent)
        self._percent = 0.0
        self._eta_seconds: float | None = None
        self._show_eta = bool(show_eta)
        self._animated = False
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(90)
        self._timer.timeout.connect(self._advance_phase)
        self.setMinimumHeight(22)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )

    @property
    def percent(self) -> float:
        return self._percent

    @property
    def eta_seconds(self) -> float | None:
        return self._eta_seconds

    @property
    def animated(self) -> bool:
        return self._animated

    @property
    def show_eta(self) -> bool:
        return self._show_eta

    @property
    def wave_color(self) -> QColor:
        return QColor(PROGRESS_WAVE_COLOR)

    @property
    def fill_color(self) -> QColor:
        return QColor(PROGRESS_FILL_COLOR)

    @property
    def sand_color(self) -> QColor:
        return QColor(PROGRESS_SAND_COLOR)

    def set_progress(
        self,
        percent: float,
        eta_seconds: float | None = None,
        *,
        animated: bool = False,
    ) -> None:
        try:
            value = float(percent)
        except (TypeError, ValueError):
            value = 0.0
        self._percent = max(0.0, min(100.0, value))
        if eta_seconds is None:
            self._eta_seconds = None
        else:
            try:
                eta_value = float(eta_seconds)
            except (TypeError, ValueError):
                eta_value = None
            if eta_value is not None and math.isfinite(eta_value) and eta_value >= 0:
                self._eta_seconds = eta_value
            else:
                self._eta_seconds = None
        self._set_animated(animated)
        self.update()

    def set_animated(self, animated: bool) -> None:
        self._set_animated(animated)
        self.update()

    def _set_animated(self, animated: bool) -> None:
        should_animate = bool(animated) and 0.0 < self._percent < 100.0
        self._animated = should_animate
        if should_animate:
            if not self._timer.isActive():
                self._timer.start()
        elif self._timer.isActive():
            self._timer.stop()

    def _advance_phase(self) -> None:
        self._phase += 0.28
        self.update()

    def _draw_wave(self, painter: QPainter, edge_x: float, rect: QRectF) -> None:
        top = rect.top()
        bottom = rect.bottom()
        wave_fill = QColor(PROGRESS_WAVE_COLOR)
        wave_fill.setAlpha(220)
        fill_path = QPainterPath()
        fill_path.moveTo(edge_x - 8.0, top - 2.0)
        y = top - 2.0
        while y <= bottom + 2.0:
            local_y = y - top
            x = edge_x + 2.5 + math.sin(local_y / 5.0 + self._phase) * 3.1
            fill_path.lineTo(x, y)
            y += 2.0
        fill_path.lineTo(edge_x - 8.0, bottom + 2.0)
        fill_path.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(wave_fill)
        painter.drawPath(fill_path)
        waves = (
            (0.0, QColor(10, 110, 180, 235), 2.6, 2.8),
            (-4.5, QColor(10, 110, 180, 145), 1.6, 2.0),
            (1.5, QColor(10, 110, 180, 170), 1.1, 2.3),
        )
        for horizontal_offset, color, width, amplitude in waves:
            pen = QPen(color)
            pen.setWidthF(width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            path = QPainterPath()
            y = top - 2.0
            first = True
            while y <= bottom + 2.0:
                local_y = y - top
                x = edge_x + horizontal_offset + math.sin(local_y / 5.0 + self._phase) * amplitude
                if first:
                    path.moveTo(x, y)
                    first = False
                else:
                    path.lineTo(x, y)
                y += 2.0
            painter.drawPath(path)
        self._draw_splash(painter, edge_x, rect)

    def _draw_splash(self, painter: QPainter, edge_x: float, rect: QRectF) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(16):
            seed = (math.sin((index + 1) * 12.9898) * 43758.5453) % 1.0
            seed_alt = (math.sin((index + 1) * 78.233) * 12543.123) % 1.0
            cycle = (self._phase * 0.12 + seed) % 1.0
            if cycle >= 0.86:
                continue
            age = cycle / 0.86
            origin_y = rect.top() + rect.height() * (0.15 + 0.70 * seed_alt)
            travel = 5.0 + 11.0 * seed
            x = edge_x + 1.5 + travel * age
            lift = math.sin(age * math.pi) * (1.8 + 3.8 * seed_alt)
            y = origin_y - lift + (seed_alt - 0.5) * 4.0 * age
            radius = 1.25 + 1.95 * (1.0 - age) * (0.55 + 0.45 * seed)
            alpha = int(205 * (1.0 - age) ** 1.25)
            if alpha <= 0:
                continue
            if x <= edge_x + 5.6:
                droplet_color = QColor(255, 255, 255)
            else:
                droplet_color = QColor(PROGRESS_WAVE_COLOR)
            droplet_color.setAlpha(max(0, min(255, alpha)))
            painter.setBrush(droplet_color)
            painter.drawEllipse(
                QRectF(
                    x - radius,
                    y - radius * 0.85,
                    radius * 2.0,
                    radius * 1.7,
                )
            )
        foam_alpha = int(120 + 55 * (0.5 + 0.5 * math.sin(self._phase * 1.7)))
        foam_color = QColor(PROGRESS_FOAM_COLOR)
        foam_color.setAlpha(max(0, min(255, foam_alpha)))
        painter.setBrush(foam_color)
        for index in range(5):
            offset = (index * 2.7 + self._phase * 1.4) % 8.0
            foam_y = rect.top() + rect.height() * (0.18 + index * 0.15)
            foam_radius = 1.1 + 0.5 * math.sin(self._phase + index)
            painter.drawEllipse(
                QRectF(
                    edge_x + 1.0 + offset * 0.35 - foam_radius,
                    foam_y - foam_radius,
                    foam_radius * 2.0,
                    foam_radius * 2.0,
                )
            )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        width = float(self.width())
        height = float(self.height())
        rect = QRectF(
            PROGRESS_INSET_X,
            PROGRESS_INSET_Y,
            max(0.0, width - PROGRESS_INSET_X * 2.0),
            max(0.0, height - PROGRESS_INSET_Y * 2.0),
        )
        radius = min(PROGRESS_CORNER_RADIUS, rect.height() / 2.0, rect.width() / 2.0)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, radius, radius)
        ratio = self._percent / 100.0
        fill_right = rect.left() + max(0.0, min(rect.width(), rect.width() * ratio))
        painter.save()
        painter.setClipPath(clip_path)
        painter.fillRect(rect, PROGRESS_SAND_COLOR)
        if fill_right > rect.left():
            painter.fillRect(
                QRectF(rect.left(), rect.top(), fill_right - rect.left(), rect.height()),
                PROGRESS_FILL_COLOR,
            )
        if self._animated and fill_right > rect.left() and fill_right < rect.right():
            self._draw_wave(painter, fill_right, rect)
        painter.restore()
        metrics = painter.fontMetrics()
        painter.setPen(self.palette().text().color())
        if not self._show_eta:
            percent_text = f"{self._percent:.2f}%"
            percent_rect = QRectF(
                rect.left() + 4.0,
                rect.top(),
                max(0.0, rect.width() - 8.0),
                rect.height(),
            )
            painter.drawText(
                percent_rect,
                int(Qt.AlignmentFlag.AlignCenter),
                percent_text,
            )
            painter.end()
            return
        percent_text = f"{self._percent:6.2f}%"
        eta_text = f"ETA {format_eta_seconds(self._eta_seconds)}"
        percent_width = float(metrics.horizontalAdvance("100.00%") + 6)
        eta_width = float(metrics.horizontalAdvance("ETA 00:00:00") + 6)
        percent_rect = QRectF(rect.left() + 4.0, rect.top(), percent_width, rect.height())
        painter.drawText(
            percent_rect,
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            percent_text,
        )
        eta_x = max(percent_rect.right() + 4.0, rect.right() - eta_width - 4.0)
        eta_rect = QRectF(eta_x, rect.top(), eta_width, rect.height())
        painter.drawText(
            eta_rect,
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            eta_text,
        )
        painter.end()


class _AnnotationProgressThread(QThread):
    resultsReady = Signal(object)

    def __init__(self, folders: list[str], parent=None) -> None:
        super().__init__(parent)
        self._folders = list(folders)
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        results: dict[str, float] = {}
        for folder in self._folders:
            if self._stop_event.is_set():
                break
            try:
                percent = float(annotation_progress_percent(folder))
            except Exception:
                percent = 0.0
            if not math.isfinite(percent):
                percent = 0.0
            results[folder] = max(0.0, min(100.0, percent))
        if not self._stop_event.is_set():
            self.resultsReady.emit(results)


class MatchQueueDialog(QDialog):
    libraryRootChanged = Signal(str)

    def __init__(
        self,
        manager: MatchQueueManager,
        match_root: str | Path,
        parent=None,
        *,
        auto_rescan: bool = True,
    ) -> None:
        super().__init__(parent)
        self._manager = manager
        self._match_root = Path(match_root)
        self._last_notified_root: Path | None = (
            self._match_root if self._match_root.is_dir() else None
        )
        self._matches: list[MatchFolder] = []
        self._action_buttons: list[QPushButton] = []
        self._worker_spins: list[QSpinBox] = []
        self._progress_cells: list[ProgressCell] = []
        self._annotation_progress_cells: list[ProgressCell] = []
        self._annotation_progress: dict[str, float] = {}
        self._annotation_thread: _AnnotationProgressThread | None = None
        self._annotation_scan_pending = False
        self._last_annotation_scan = 0.0
        self._closing = False
        self._worker_values: dict[str, int] = {}
        self._updating_queue_list = False
        self._queue_reorder_pending = False
        self._sort_column = 0
        self._sort_order = Qt.SortOrder.AscendingOrder
        self.setWindowTitle("Match Panel")
        fit_dialog_size(self, 1180, 680, minimum_width=960, minimum_height=520)

        layout = QVBoxLayout(self)
        library_row = QHBoxLayout()
        library_row.setSpacing(scaled_px(4, self, minimum=2))
        self.library_label = QLabel("Match folder library:", self)
        library_row.addWidget(self.library_label)
        self.library_edit = QLineEdit(str(self._match_root), self)
        self.library_edit.setToolTip(
            "Folder containing match folders; browse or type a path and press Enter"
        )
        library_row.addWidget(self.library_edit, 1)
        self.library_browse_button = QPushButton("Browse...", self)
        self.library_browse_button.setToolTip("Choose the match folder library")
        self.library_browse_button.setMinimumWidth(max(88, scaled_px(88, self)))
        library_row.addWidget(self.library_browse_button)
        layout.addLayout(library_row)
        self.summary_label = QLabel(self)
        layout.addWidget(self.summary_label)

        self.table = QTableWidget(0, len(MATCH_QUEUE_COLUMNS), self)
        self.table.setHorizontalHeaderLabels(list(MATCH_QUEUE_COLUMNS))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionsClickable(True)
        header.setSortIndicatorShown(True)
        header.setSortIndicator(self._sort_column, self._sort_order)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(0, max(96, scaled_px(96, self)))
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(1, max(120, scaled_px(120, self)))
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(2, max(120, scaled_px(120, self)))
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(MATCH_PROGRESS_COLUMN, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(WORKERS_COLUMN, QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(WORKERS_COLUMN, max(84, scaled_px(84, self)))
        header.setSectionResizeMode(ACTION_COLUMN, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(ANNOTATION_PROGRESS_COLUMN, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(REPORT_COLUMN, QHeaderView.ResizeMode.ResizeToContents)
        self._mark_font = _create_mark_font(self.table.font())
        layout.addWidget(self.table, 1)

        self.queue_group = QGroupBox("Processing Queue", self)
        queue_layout = QVBoxLayout(self.queue_group)
        self.queue_summary_label = QLabel("No matches active or waiting", self.queue_group)
        queue_layout.addWidget(self.queue_summary_label)
        self.queue_list = QListWidget(self.queue_group)
        self.queue_list.setMaximumHeight(max(150, scaled_px(150, self)))
        self.queue_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.queue_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.queue_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.queue_list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.queue_list.setDragDropOverwriteMode(False)
        self.queue_list.setDropIndicatorShown(True)
        self.queue_list.setDragEnabled(True)
        self.queue_list.setAcceptDrops(True)
        queue_layout.addWidget(self.queue_list)
        self.status_label = QLabel("Ready.", self.queue_group)
        self.status_label.setWordWrap(True)
        queue_layout.addWidget(self.status_label)
        layout.addWidget(self.queue_group)

        buttons = QHBoxLayout()
        self.rescan_button = QPushButton("Rescan", self)
        self.rescan_button.setToolTip("Scan the match folder library again")
        self.queue_toggle_button = QPushButton("Start Queue", self)
        self.queue_toggle_button.setToolTip("Start processing queued matches in order")
        self.queue_toggle_button.setMinimumWidth(max(112, scaled_px(112, self)))
        self.close_button = QPushButton("Close", self)
        buttons.addWidget(self.rescan_button)
        buttons.addWidget(self.queue_toggle_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(1000)
        self._refresh_timer.timeout.connect(self.refresh_progress)
        self.rescan_button.clicked.connect(self.rescan)
        self.library_browse_button.clicked.connect(self._browse_library)
        self.library_edit.returnPressed.connect(self.rescan)
        self.library_edit.editingFinished.connect(self._on_library_edit_finished)
        self.queue_toggle_button.clicked.connect(self._toggle_queue)
        self.close_button.clicked.connect(self.close)
        header.sectionClicked.connect(self._on_header_clicked)
        self.table.customContextMenuRequested.connect(self._show_context_menu)
        self.queue_list.customContextMenuRequested.connect(self._show_queue_context_menu)
        queue_model = self.queue_list.model()
        queue_model.rowsMoved.connect(self._schedule_queue_order_sync)
        queue_model.rowsInserted.connect(self._schedule_queue_order_sync)
        queue_model.rowsRemoved.connect(self._schedule_queue_order_sync)
        self._manager.queueChanged.connect(self._on_queue_changed)
        self._manager.jobStarted.connect(self._on_job_event)
        self._manager.jobProgress.connect(self._on_job_progress)
        self._manager.jobEtaUpdated.connect(self._on_job_eta)
        self._manager.jobFinished.connect(self._on_job_finished)
        if auto_rescan:
            self.rescan()

    @property
    def matches(self) -> tuple[MatchFolder, ...]:
        return tuple(self._matches)

    @property
    def library_root(self) -> Path:
        return self._match_root

    def _library_change_blocked(self) -> bool:
        return self._manager.is_running or bool(self._manager.queued_matches)

    def _update_library_controls(self) -> None:
        blocked = self._library_change_blocked()
        self.library_edit.setEnabled(not blocked)
        self.library_browse_button.setEnabled(not blocked)
        if blocked:
            tooltip = "Finish or cancel queued matches before changing the match folder library."
        else:
            tooltip = "Folder containing match folders; browse or type a path and press Enter"
        self.library_edit.setToolTip(tooltip)
        self.library_browse_button.setToolTip(
            tooltip if blocked else "Choose the match folder library"
        )

    def _notify_library_root_changed(self) -> None:
        if not self._match_root.is_dir():
            return
        if _same_library_path(self._match_root, self._last_notified_root):
            return
        self._last_notified_root = self._match_root
        self._manager.set_match_root(self._match_root)
        self.libraryRootChanged.emit(str(self._match_root))

    def _browse_library(self) -> None:
        if self._library_change_blocked():
            self.status_label.setText(
                "Finish or cancel queued matches before changing the match folder library."
            )
            return
        start_dir = self._match_root if self._match_root.is_dir() else self._match_root.parent
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select Match Folder Library",
            str(start_dir),
        )
        if not selected:
            return
        self.library_edit.setText(selected)
        self.rescan()

    def _on_library_edit_finished(self) -> None:
        text = self.library_edit.text().strip()
        if not text or _same_library_path(Path(text), self._match_root):
            return
        self.rescan()

    def _rescan_current(self) -> None:
        self._matches = scan_match_folders(self._match_root)
        self._sort_matches()
        self._annotation_scan_pending = True
        self._last_annotation_scan = 0.0
        self._populate_table()
        count = len(self._matches)
        if self._match_root.is_dir():
            self.summary_label.setText(f"{count} match folders found.")
        else:
            self.summary_label.setText(f"Match folder library not found: {self._match_root}")
        self._update_queue_display()
        self.refresh_progress()

    def rescan(self) -> None:
        text = self.library_edit.text().strip()
        if not text:
            self.library_edit.setText(str(self._match_root))
            self._rescan_current()
            self.status_label.setText("Match folder library path cannot be empty.")
            return
        candidate = Path(text)
        if not _same_library_path(candidate, self._match_root):
            if self._library_change_blocked():
                self.library_edit.setText(str(self._match_root))
                self._rescan_current()
                self.status_label.setText(
                    "Finish or cancel queued matches before changing the match folder library."
                )
                return
            self._match_root = candidate
            self.library_edit.setText(str(candidate))
        self._rescan_current()
        self._notify_library_root_changed()

    def _sort_matches(self) -> None:
        baseline = sorted(
            self._matches,
            key=lambda match: (
                match.round_number,
                match.team1,
                match.team2,
                match.folder_name,
            ),
        )
        reverse = self._sort_order == Qt.SortOrder.DescendingOrder
        if self._sort_column == 0:
            self._matches = sorted(
                baseline,
                key=lambda match: match.round_number,
                reverse=reverse,
            )
        elif self._sort_column == 1:
            self._matches = sorted(
                baseline,
                key=lambda match: match.team1.casefold(),
                reverse=reverse,
            )
        elif self._sort_column == 2:
            self._matches = sorted(
                baseline,
                key=lambda match: match.team2.casefold(),
                reverse=reverse,
            )
        else:
            self._matches = sorted(
                baseline,
                key=lambda match: match.video_available,
                reverse=reverse,
            )

    def _populate_table(self) -> None:
        self._action_buttons = []
        self._worker_spins = []
        self._progress_cells = []
        self._annotation_progress_cells = []
        self.table.setRowCount(len(self._matches))
        for row, match in enumerate(self._matches):
            round_item = QTableWidgetItem(match.round_label)
            team1_item = QTableWidgetItem(match.team1)
            team2_item = QTableWidgetItem(match.team2)
            video_item = QTableWidgetItem()
            _apply_mark_style(video_item, match.video_available, self._mark_font)
            progress_item = QTableWidgetItem()
            progress_item.setToolTip(format_match_progress(0.0))
            progress_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            annotation_item = QTableWidgetItem()
            report_ready = match_report_ready(match)
            annotation_percent = (
                100.0 if report_ready else self._annotation_progress.get(str(match.path), 0.0)
            )
            annotation_item.setToolTip(format_match_progress(annotation_percent))
            annotation_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            report_item = QTableWidgetItem()
            _apply_mark_style(report_item, report_ready, self._mark_font)
            self.table.setItem(row, 0, round_item)
            self.table.setItem(row, 1, team1_item)
            self.table.setItem(row, 2, team2_item)
            self.table.setItem(row, 3, video_item)
            self.table.setItem(row, MATCH_PROGRESS_COLUMN, progress_item)
            progress_cell = ProgressCell(self.table)
            self.table.setCellWidget(row, MATCH_PROGRESS_COLUMN, progress_cell)
            self._progress_cells.append(progress_cell)
            self.table.setItem(row, ANNOTATION_PROGRESS_COLUMN, annotation_item)
            annotation_cell = ProgressCell(self.table, show_eta=False)
            annotation_cell.set_progress(annotation_percent, animated=False)
            self.table.setCellWidget(row, ANNOTATION_PROGRESS_COLUMN, annotation_cell)
            self._annotation_progress_cells.append(annotation_cell)
            self.table.setItem(row, REPORT_COLUMN, report_item)
            workers = self._worker_values.get(
                match.folder_name,
                self._manager.worker_count_for(match),
            )
            spin = QSpinBox(self.table)
            spin.setRange(1, MAX_PIPELINE_WORKERS)
            spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
            spin.setToolTip("Number of pipeline workers for this match (1-8)")
            spin.setValue(workers)
            spin.valueChanged.connect(partial(self._on_workers_changed, match))
            self._worker_values[match.folder_name] = int(spin.value())
            self.table.setCellWidget(row, WORKERS_COLUMN, spin)
            self._worker_spins.append(spin)
            button = QPushButton("Start", self.table)
            button.setMinimumWidth(max(96, scaled_px(96, self)))
            button.clicked.connect(partial(self._on_action_clicked, match))
            self.table.setCellWidget(row, ACTION_COLUMN, button)
            self._action_buttons.append(button)

    def _apply_annotation_progress(self) -> None:
        for row, match in enumerate(self._matches):
            percent = (
                100.0
                if match_report_ready(match)
                else self._annotation_progress.get(str(match.path), 0.0)
            )
            annotation_item = self.table.item(row, ANNOTATION_PROGRESS_COLUMN)
            if annotation_item is not None:
                annotation_item.setText("")
                annotation_item.setToolTip(format_match_progress(percent))
            if row < len(self._annotation_progress_cells):
                self._annotation_progress_cells[row].set_progress(
                    percent,
                    animated=False,
                )

    def _on_annotation_progress_ready(self, results: object) -> None:
        if self._closing or not isinstance(results, dict):
            return
        for folder, value in results.items():
            try:
                percent = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(percent):
                continue
            self._annotation_progress[str(folder)] = max(0.0, min(100.0, percent))
        self._apply_annotation_progress()

    def _on_annotation_thread_finished(self) -> None:
        worker = self.sender()
        if not isinstance(worker, _AnnotationProgressThread):
            return
        if self._annotation_thread is worker:
            self._annotation_thread = None
        worker.deleteLater()
        if self._closing:
            return
        if self._annotation_scan_pending:
            self._annotation_scan_pending = False
            self._last_annotation_scan = 0.0
            self._request_annotation_scan(force=True)

    def _request_annotation_scan(self, *, force: bool = False) -> None:
        if self._closing or not self._matches:
            return
        now = time.monotonic()
        if not force and now - self._last_annotation_scan < 1.0:
            return
        thread = self._annotation_thread
        if thread is not None and thread.isRunning():
            self._annotation_scan_pending = True
            return
        self._annotation_scan_pending = False
        self._last_annotation_scan = now
        folders = [str(match.path) for match in self._matches]
        worker = _AnnotationProgressThread(folders, self)
        worker.resultsReady.connect(self._on_annotation_progress_ready)
        worker.finished.connect(self._on_annotation_thread_finished)
        self._annotation_thread = worker
        worker.start()

    def refresh_progress(self) -> None:
        for row, match in enumerate(self._matches):
            report_ready = match_report_ready(match)
            percent = match_progress_percent(match, report_ready=report_ready)
            progress_item = self.table.item(row, MATCH_PROGRESS_COLUMN)
            if progress_item is not None:
                progress_item.setText("")
                progress_item.setToolTip(format_match_progress(percent))
            report_item = self.table.item(row, REPORT_COLUMN)
            if report_item is not None:
                _apply_mark_style(report_item, report_ready, self._mark_font)
            video_item = self.table.item(row, 3)
            if video_item is not None:
                _apply_mark_style(video_item, match.video_available, self._mark_font)
            annotation_percent = (
                100.0 if report_ready else self._annotation_progress.get(str(match.path), 0.0)
            )
            annotation_item = self.table.item(row, ANNOTATION_PROGRESS_COLUMN)
            if annotation_item is not None:
                annotation_item.setText("")
                annotation_item.setToolTip(format_match_progress(annotation_percent))
            if row < len(self._annotation_progress_cells):
                self._annotation_progress_cells[row].set_progress(
                    annotation_percent,
                    animated=False,
                )
            active = self._manager.is_active(match)
            eta = self._manager.active_eta_seconds if active else None
            if row < len(self._progress_cells):
                self._progress_cells[row].set_progress(
                    percent,
                    eta,
                    animated=active,
                )
            self._update_action_button(row, match, report_ready=report_ready)
        self._request_annotation_scan()

    def _on_header_clicked(self, column: int) -> None:
        header = self.table.horizontalHeader()
        if column not in SORTABLE_COLUMNS:
            header.setSortIndicator(self._sort_column, self._sort_order)
            return
        if column == self._sort_column:
            self._sort_order = (
                Qt.SortOrder.DescendingOrder
                if self._sort_order == Qt.SortOrder.AscendingOrder
                else Qt.SortOrder.AscendingOrder
            )
        else:
            self._sort_column = column
            self._sort_order = Qt.SortOrder.AscendingOrder
        header.setSortIndicator(self._sort_column, self._sort_order)
        self._sort_matches()
        self._populate_table()
        self._update_queue_display()
        self.refresh_progress()

    def _on_workers_changed(self, match: MatchFolder, value: int) -> None:
        self._worker_values[match.folder_name] = int(value)

    def _update_action_button(
        self, row: int, match: MatchFolder, *, report_ready: bool | None = None
    ) -> None:
        if row < 0 or row >= len(self._action_buttons):
            return
        button = self._action_buttons[row]
        spin = self._worker_spins[row] if row < len(self._worker_spins) else None
        if self._manager.is_active(match):
            button.setText("Pause")
            button.setEnabled(True)
            button.setToolTip("Pause processing and remove this match from the queue")
            _set_action_button_style(button, ACTION_PAUSE_STYLESHEET)
            if spin is not None:
                spin.setEnabled(False)
            return
        if self._manager.is_queued(match):
            button.setText("Cancel")
            button.setEnabled(True)
            button.setToolTip("Remove this match from the processing queue")
            _set_action_button_style(button, ACTION_CANCEL_STYLESHEET)
            if spin is not None:
                spin.setEnabled(False)
            return
        if not match.video_available:
            button.setText("No Video")
            button.setEnabled(False)
            button.setToolTip("No first-half and second-half match videos found for this folder")
            _set_action_button_style(button, ACTION_NO_VIDEO_STYLESHEET)
            if spin is not None:
                spin.setEnabled(False)
            return
        if report_ready is None:
            report_ready = match_report_ready(match)
        if report_ready:
            button.setText("Completed")
            button.setToolTip("This match has a report PDF under output/report ready")
            _set_action_button_style(button, ACTION_COMPLETED_STYLESHEET)
            button.setEnabled(False)
            if spin is not None:
                spin.setEnabled(False)
            return
        if is_match_folder_completed(match, report_ready=report_ready):
            button.setText("No Report")
            button.setToolTip(
                "This match is fully processed but the report PDF under output/report is missing"
            )
            _set_action_button_style(button, ACTION_NO_REPORT_STYLESHEET)
            button.setEnabled(False)
            if spin is not None:
                spin.setEnabled(False)
            return
        button.setText("Start")
        button.setEnabled(True)
        button.setToolTip("Queue this match for Process Match")
        _set_action_button_style(button, ACTION_START_STYLESHEET)
        if spin is not None:
            spin.setEnabled(True)

    def _update_queue_toggle_button(self) -> None:
        button = self.queue_toggle_button
        if self._manager.is_queue_running:
            button.setText("Pause Queue")
            button.setToolTip("Pause queue processing after the current checkpoint")
            button.setEnabled(True)
            _set_action_button_style(button, ACTION_PAUSE_STYLESHEET)
            return
        button.setText("Start Queue")
        button.setToolTip("Start processing queued matches in order")
        has_queue = bool(self._manager.queued_matches)
        button.setEnabled(has_queue)
        if has_queue:
            _set_action_button_style(button, ACTION_START_STYLESHEET)
        else:
            _set_action_button_style(button, "")

    def _update_queue_display(self) -> None:
        self._update_library_controls()
        self._updating_queue_list = True
        try:
            self.queue_list.clear()
            active_root = self._manager.active_root
            active_match = self._manager.active_match
            queued = self._manager.queued_matches
            if active_root is not None:
                if active_match is not None:
                    active_name = active_match.folder_name
                else:
                    active_name = active_root.name
                item = QListWidgetItem(f"Active: {active_name}")
                item.setData(Qt.ItemDataRole.UserRole, str(active_root))
                item.setData(QUEUE_ACTIVE_ROLE, True)
                flags = item.flags()
                flags &= ~Qt.ItemFlag.ItemIsDragEnabled
                flags &= ~Qt.ItemFlag.ItemIsDropEnabled
                item.setFlags(flags)
                self.queue_list.addItem(item)
            for index, match in enumerate(queued, start=1):
                item = QListWidgetItem(f"{index}. {match.folder_name}")
                item.setData(Qt.ItemDataRole.UserRole, str(match.path.resolve()))
                item.setData(QUEUE_ACTIVE_ROLE, False)
                flags = item.flags()
                flags |= Qt.ItemFlag.ItemIsDragEnabled
                flags |= Qt.ItemFlag.ItemIsDropEnabled
                item.setFlags(flags)
                self.queue_list.addItem(item)
        finally:
            self._updating_queue_list = False
        if active_root is not None or queued:
            parts: list[str] = []
            if active_root is not None:
                parts.append("1 active")
            if queued:
                suffix = "match" if len(queued) == 1 else "matches"
                parts.append(f"{len(queued)} {suffix} waiting")
            self.queue_summary_label.setText(", ".join(parts))
        else:
            self.queue_summary_label.setText("No matches active or waiting")
        self.status_label.setText(self._manager.last_message)
        self._update_queue_toggle_button()

    def _toggle_queue(self) -> None:
        if self._manager.is_queue_running:
            self._manager.pause_queue()
        else:
            self._manager.start_queue()
        self._update_queue_display()
        self.refresh_progress()

    def _schedule_queue_order_sync(self, *_args) -> None:
        if self._updating_queue_list or self._queue_reorder_pending:
            return
        self._queue_reorder_pending = True
        QTimer.singleShot(0, self._apply_dragged_queue_order)

    def _apply_dragged_queue_order(self) -> None:
        self._queue_reorder_pending = False
        paths: list[str] = []
        for row in range(self.queue_list.count()):
            item = self.queue_list.item(row)
            if item is None:
                continue
            if bool(item.data(QUEUE_ACTIVE_ROLE)):
                continue
            value = item.data(Qt.ItemDataRole.UserRole)
            if value:
                paths.append(str(value))
        changed = self._manager.reorder_queue(paths)
        if not changed:
            self._update_queue_display()

    def _cancel_match(self, match: MatchFolder, _checked: bool = False) -> None:
        if self._manager.cancel(match):
            self.refresh_progress()

    def _cancel_queue_path(self, path: Path, _checked: bool = False) -> None:
        if self._manager.cancel(path):
            self.refresh_progress()

    def _build_row_context_menu(self, match: MatchFolder) -> QMenu:
        menu = QMenu(self.table)
        cancel_action = menu.addAction("Cancel")
        cancel_action.setEnabled(self._manager.is_active(match) or self._manager.is_queued(match))
        cancel_action.triggered.connect(partial(self._cancel_match, match))
        return menu

    def _build_queue_context_menu(self, target: MatchFolder | str | Path) -> QMenu:
        path = target.path if isinstance(target, MatchFolder) else Path(str(target))
        menu = QMenu(self.queue_list)
        cancel_action = menu.addAction("Cancel")
        cancel_action.setEnabled(
            self._manager.is_active_path(path) or self._manager.is_queued_path(path)
        )
        cancel_action.triggered.connect(partial(self._cancel_queue_path, path))
        return menu

    def _show_context_menu(self, pos) -> None:
        index = self.table.indexAt(pos)
        if not index.isValid():
            return
        row = index.row()
        if row < 0 or row >= len(self._matches):
            return
        self.table.selectRow(row)
        menu = self._build_row_context_menu(self._matches[row])
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _show_queue_context_menu(self, pos) -> None:
        item = self.queue_list.itemAt(pos)
        if item is None:
            return
        self.queue_list.setCurrentItem(item)
        path = item.data(Qt.ItemDataRole.UserRole)
        if not path:
            return
        menu = self._build_queue_context_menu(Path(str(path)))
        menu.exec(self.queue_list.viewport().mapToGlobal(pos))

    def _on_action_clicked(self, match: MatchFolder, _checked: bool = False) -> None:
        if self._manager.is_active(match) or self._manager.is_queued(match):
            self._cancel_match(match)
            return
        workers = self._worker_values.get(match.folder_name, DEFAULT_MATCH_WORKERS)
        self._manager.enqueue(match, workers=workers)
        self.refresh_progress()

    def _on_queue_changed(self) -> None:
        self._update_queue_display()
        self.refresh_progress()

    def _on_job_event(self, _match: object) -> None:
        self._update_queue_display()
        self.refresh_progress()

    def _on_job_progress(self, _match: object, message: str) -> None:
        self.status_label.setText(message)

    def _on_job_eta(self, _match: object, _seconds: float) -> None:
        self.refresh_progress()

    def _on_job_finished(self, _match: object, _ok: bool, message: str) -> None:
        if message:
            self.status_label.setText(message)
        self.refresh_progress()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._closing = False
        self._refresh_timer.start()
        self.refresh_progress()

    def hideEvent(self, event) -> None:
        self._refresh_timer.stop()
        for cell in self._progress_cells:
            cell.set_animated(False)
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self._closing = True
        self._refresh_timer.stop()
        for cell in self._progress_cells:
            cell.set_animated(False)
        worker = self._annotation_thread
        if worker is not None:
            worker.stop()
            worker.wait()
            if self._annotation_thread is worker:
                self._annotation_thread = None
        super().closeEvent(event)
