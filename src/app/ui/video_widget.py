from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget

from app.ui.loading_overlay import ProjectLoadingOverlay
from app.ui.responsive import scaled_px
from app.video.decoder import DecodedFrame

RectTuple = tuple[float, float, float, float]


def letterbox_rect(
    container_width: int,
    container_height: int,
    video_width: int,
    video_height: int,
) -> RectTuple:
    if container_width <= 0 or container_height <= 0:
        return (0.0, 0.0, 0.0, 0.0)
    if video_width <= 0 or video_height <= 0:
        return (0.0, 0.0, 0.0, 0.0)
    scale = min(container_width / video_width, container_height / video_height)
    draw_width = video_width * scale
    draw_height = video_height * scale
    offset_x = (container_width - draw_width) / 2.0
    offset_y = (container_height - draw_height) / 2.0
    return (offset_x, offset_y, draw_width, draw_height)


def widget_to_video_point(
    widget_x: float,
    widget_y: float,
    container_width: int,
    container_height: int,
    video_width: int,
    video_height: int,
) -> tuple[float, float] | None:
    rect_x, rect_y, rect_w, rect_h = letterbox_rect(
        container_width, container_height, video_width, video_height
    )
    if rect_w <= 0.0 or rect_h <= 0.0:
        return None
    if not (rect_x <= widget_x < rect_x + rect_w and rect_y <= widget_y < rect_y + rect_h):
        return None
    video_x = (widget_x - rect_x) / rect_w * video_width
    video_y = (widget_y - rect_y) / rect_h * video_height
    return (video_x, video_y)


def video_to_widget_point(
    video_x: float,
    video_y: float,
    container_width: int,
    container_height: int,
    video_width: int,
    video_height: int,
) -> tuple[float, float] | None:
    if video_width <= 0 or video_height <= 0:
        return None
    rect_x, rect_y, rect_w, rect_h = letterbox_rect(
        container_width, container_height, video_width, video_height
    )
    if rect_w <= 0.0 or rect_h <= 0.0:
        return None
    widget_x = rect_x + video_x / video_width * rect_w
    widget_y = rect_y + video_y / video_height * rect_h
    return (widget_x, widget_y)


def video_bbox_to_widget_rect(
    bbox: tuple[float, float, float, float],
    container_width: int,
    container_height: int,
    video_width: int,
    video_height: int,
) -> QRectF:
    if video_width <= 0 or video_height <= 0:
        return QRectF()
    x1, y1, x2, y2 = bbox
    rect_x, rect_y, rect_w, rect_h = letterbox_rect(
        container_width, container_height, video_width, video_height
    )
    if rect_w <= 0.0 or rect_h <= 0.0:
        return QRectF()
    left = rect_x + x1 / video_width * rect_w
    top = rect_y + y1 / video_height * rect_h
    right = rect_x + x2 / video_width * rect_w
    bottom = rect_y + y2 / video_height * rect_h
    return QRectF(left, top, max(0.0, right - left), max(0.0, bottom - top))


class VideoCanvas(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._frame: DecodedFrame | None = None
        self._image: QImage | None = None
        self._placeholder = "Open a match video to begin."
        self._overlay_widget: QWidget | None = None
        self.loading_overlay = ProjectLoadingOverlay(self)
        self.setMinimumSize(
            max(320, scaled_px(320, self)),
            max(180, scaled_px(180, self)),
        )
        self.setAutoFillBackground(False)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        super().mousePressEvent(event)

    def set_overlay_widget(self, widget: QWidget | None) -> None:
        self._overlay_widget = widget
        if widget is not None:
            widget.setGeometry(self.rect())
            widget.raise_()
        if self.loading_overlay.active:
            self.loading_overlay.raise_()

    @property
    def overlay_widget(self) -> QWidget | None:
        return self._overlay_widget

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._overlay_widget is not None:
            self._overlay_widget.setGeometry(self.rect())
            self._overlay_widget.raise_()
        self.loading_overlay.setGeometry(self.rect())
        if self.loading_overlay.active:
            self.loading_overlay.raise_()

    @property
    def has_frame(self) -> bool:
        return self._frame is not None

    def set_frame(self, frame: DecodedFrame) -> None:
        height, width = frame.rgb.shape[:2]
        image = QImage(
            frame.rgb.data,
            width,
            height,
            3 * width,
            QImage.Format.Format_RGB888,
        ).copy()
        self._frame = frame
        self._image = image
        self.update()

    def clear(self) -> None:
        self._frame = None
        self._image = None
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def frame_size(self) -> tuple[int, int]:
        if self._image is None:
            return (0, 0)
        return (self._image.width(), self._image.height())

    def video_rect(self) -> QRectF:
        width, height = self.frame_size()
        x, y, w, h = letterbox_rect(self.width(), self.height(), width, height)
        return QRectF(x, y, w, h)

    def widget_to_video_point(self, point: QPointF) -> tuple[float, float] | None:
        width, height = self.frame_size()
        return widget_to_video_point(
            point.x(), point.y(), self.width(), self.height(), width, height
        )

    def video_to_widget_point(self, video_x: float, video_y: float) -> QPointF | None:
        width, height = self.frame_size()
        mapped = video_to_widget_point(video_x, video_y, self.width(), self.height(), width, height)
        if mapped is None:
            return None
        return QPointF(mapped[0], mapped[1])

    def video_bbox_to_widget_rect(self, bbox: tuple[float, float, float, float]) -> QRectF:
        width, height = self.frame_size()
        return video_bbox_to_widget_rect(bbox, self.width(), self.height(), width, height)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), QColor(14, 14, 16))
            if self._image is None:
                painter.setPen(QColor(190, 190, 195))
                painter.drawText(
                    self.rect(),
                    Qt.AlignmentFlag.AlignCenter,
                    self._placeholder,
                )
                return
            rect = self.video_rect()
            if rect.width() > 0.0 and rect.height() > 0.0:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                painter.drawImage(rect, self._image)
        finally:
            painter.end()
