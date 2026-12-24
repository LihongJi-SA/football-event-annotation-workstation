from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from app.ui.responsive import scaled_px
from app.video.time_mapping import format_clock

_H_MARGIN = 14.0
_TRACK_HEIGHT = 6.0
_HANDLE_RADIUS = 7.0
_PROCESSED_HEIGHT = 4.0
_PROCESSED_COLOR = QColor("#22c55e")


def clamp_ms(value_ms: int, duration_ms: int) -> int:
    if duration_ms <= 0:
        return 0
    return max(0, min(int(value_ms), int(duration_ms)))


def ms_to_x(value_ms: int, duration_ms: int, width: int) -> float:
    usable = max(0.0, width - 2.0 * _H_MARGIN)
    if duration_ms <= 0 or usable <= 0.0:
        return _H_MARGIN
    ratio = max(0.0, min(1.0, value_ms / duration_ms))
    return _H_MARGIN + ratio * usable


def x_to_ms(x: float, duration_ms: int, width: int) -> int:
    usable = width - 2.0 * _H_MARGIN
    if duration_ms <= 0 or usable <= 0.0:
        return 0
    ratio = (x - _H_MARGIN) / usable
    ratio = max(0.0, min(1.0, ratio))
    return int(round(ratio * duration_ms))


def normalize_ranges_ms(
    ranges_ms: Iterable[tuple[int, int]], duration_ms: int
) -> list[tuple[int, int]]:
    normalized: list[tuple[int, int]] = []
    for start_ms, end_ms in ranges_ms:
        start = max(0, int(start_ms))
        end = max(0, int(end_ms))
        if duration_ms > 0:
            start = min(start, int(duration_ms))
            end = min(end, int(duration_ms))
        if end <= start:
            continue
        normalized.append((start, end))
    normalized.sort()
    merged: list[tuple[int, int]] = []
    for start, end in normalized:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


class TimelineWidget(QWidget):
    seekRequested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._duration_ms = 0
        self._value_ms = 0
        self._anchor_ms = 0
        self._processed_ranges_ms: list[tuple[int, int]] = []
        self._dragging = False
        self.setMinimumHeight(max(44, scaled_px(44, self)))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setToolTip(
            "Click or drag to seek. Green segments in the track mark processed video ranges."
        )

    def sizeHint(self) -> QSize:
        return QSize(640, 48)

    @property
    def duration_ms(self) -> int:
        return self._duration_ms

    @property
    def value_ms(self) -> int:
        return self._value_ms

    @property
    def anchor_ms(self) -> int:
        return self._anchor_ms

    @property
    def processed_ranges_ms(self) -> tuple[tuple[int, int], ...]:
        return tuple(self._processed_ranges_ms)

    def set_duration_ms(self, duration_ms: int) -> None:
        self._duration_ms = max(0, int(duration_ms))
        self._value_ms = clamp_ms(self._value_ms, self._duration_ms)
        self._processed_ranges_ms = normalize_ranges_ms(
            self._processed_ranges_ms, self._duration_ms
        )
        self.update()

    def set_processed_ranges(self, ranges_ms: Iterable[tuple[int, int]]) -> None:
        normalized = normalize_ranges_ms(ranges_ms, self._duration_ms)
        if normalized != self._processed_ranges_ms:
            self._processed_ranges_ms = normalized
            self.update()

    def set_value_ms(self, value_ms: int) -> None:
        new_value = clamp_ms(value_ms, self._duration_ms)
        if new_value != self._value_ms:
            self._value_ms = new_value
            self.update()

    def set_anchor_ms(self, anchor_ms: int) -> None:
        self._anchor_ms = int(anchor_ms)
        self.update()

    def _track_center_y(self) -> float:
        return round(float(self.height()) * 0.40)

    def _handle_center(self) -> tuple[float, float]:
        return (ms_to_x(self._value_ms, self._duration_ms, self.width()), self._track_center_y())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
        if event.button() == Qt.MouseButton.LeftButton and self._duration_ms > 0:
            self._dragging = True
            self._seek_to_x(event.position().x())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.buttons() & Qt.MouseButton.LeftButton:
            self._seek_to_x(event.position().x())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self._seek_to_x(event.position().x())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _seek_to_x(self, x: float) -> None:
        value = x_to_ms(x, self._duration_ms, self.width())
        self._value_ms = value
        self.update()
        self.seekRequested.emit(value)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            width = float(self.width())
            y = self._track_center_y()
            left = _H_MARGIN
            right = max(left, width - _H_MARGIN)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(62, 66, 74))
            painter.drawRoundedRect(
                QRectF(left, y - _TRACK_HEIGHT / 2.0, right - left, _TRACK_HEIGHT),
                _TRACK_HEIGHT / 2.0,
                _TRACK_HEIGHT / 2.0,
            )

            handle_x = ms_to_x(self._value_ms, self._duration_ms, self.width())
            if self._duration_ms > 0:
                painter.setBrush(QColor(72, 148, 235))
                painter.drawRoundedRect(
                    QRectF(left, y - _TRACK_HEIGHT / 2.0, max(0.0, handle_x - left), _TRACK_HEIGHT),
                    _TRACK_HEIGHT / 2.0,
                    _TRACK_HEIGHT / 2.0,
                )

            if self._duration_ms > 0 and self._processed_ranges_ms:
                processed_y = y - _PROCESSED_HEIGHT / 2.0
                painter.setBrush(_PROCESSED_COLOR)
                for range_start, range_end in self._processed_ranges_ms:
                    start_x = ms_to_x(range_start, self._duration_ms, self.width())
                    end_x = ms_to_x(range_end, self._duration_ms, self.width())
                    range_width = max(_PROCESSED_HEIGHT, end_x - start_x)
                    painter.drawRoundedRect(
                        QRectF(start_x, processed_y, range_width, _PROCESSED_HEIGHT),
                        _PROCESSED_HEIGHT / 2.0,
                        _PROCESSED_HEIGHT / 2.0,
                    )

            painter.setPen(QPen(QColor(235, 240, 248), 2.0))
            painter.setBrush(QColor(72, 148, 235))
            painter.drawEllipse(
                QRectF(
                    handle_x - _HANDLE_RADIUS,
                    y - _HANDLE_RADIUS,
                    2.0 * _HANDLE_RADIUS,
                    2.0 * _HANDLE_RADIUS,
                )
            )

            label_y = min(float(self.height()) - 2.0, y + 22.0)
            painter.setPen(QColor(170, 176, 186))
            font = painter.font()
            font.setPointSizeF(max(7.0, font.pointSizeF() - 1.0))
            painter.setFont(font)
            start_text = format_clock(self._anchor_ms)
            end_text = format_clock(self._anchor_ms + self._duration_ms)
            painter.drawText(
                QRectF(left, label_y - 12.0, 80.0, 16.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                start_text,
            )
            painter.drawText(
                QRectF(right - 80.0, label_y - 12.0, 80.0, 16.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                end_text,
            )
        finally:
            painter.end()
