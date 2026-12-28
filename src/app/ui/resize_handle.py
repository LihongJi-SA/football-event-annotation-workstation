from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPalette
from PySide6.QtWidgets import QWidget

from app.ui.responsive import scaled_px


class VerticalResizeHandle(QWidget):
    dragStarted = Signal()
    dragMoved = Signal(int)
    dragFinished = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dragging = False
        self._hovered = False
        self._press_global_y = 0
        self.setFixedHeight(max(6, scaled_px(6, self, minimum=4)))
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setMouseTracking(True)
        self.setToolTip("Drag to resize the collected event list")

    def is_dragging(self) -> bool:
        return self._dragging

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._press_global_y = int(event.globalPosition().y())
            self.dragStarted.emit()
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            current_y = int(event.globalPosition().y())
            self.dragMoved.emit(current_y - self._press_global_y)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.dragFinished.emit()
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        palette = self.palette()
        if self._dragging or self._hovered:
            color = palette.color(QPalette.ColorRole.Highlight)
        else:
            color = palette.color(QPalette.ColorRole.Mid)
        self._paint_grip(painter, QColor(color))

    def _paint_grip(self, painter: QPainter, color: QColor) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        width = max(28, scaled_px(28, self, minimum=16))
        thickness = max(2, scaled_px(2, self))
        x = (self.width() - width) // 2
        y = (self.height() - thickness) // 2
        painter.drawRoundedRect(x, y, width, thickness, thickness / 2, thickness / 2)
