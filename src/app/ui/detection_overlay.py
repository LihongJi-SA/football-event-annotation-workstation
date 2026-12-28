from __future__ import annotations

from PySide6.QtCore import QByteArray, QMimeData, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDrag,
    QFontMetrics,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QApplication, QWidget

from app.detection.coordinate_service import (
    DETECTION_MIME_TYPE,
    build_detection_payload,
    format_detection_name,
    format_pitch_coordinates,
    format_short_name,
    hit_test,
)
from app.detection.detection_loader import DetectionRecord, FrameDetections
from app.detection.pitch_homography import (
    PitchHomography,
    format_keypoint_coordinate,
    project_pitch_circle,
    project_pitch_lines,
)
from app.ui.video_widget import VideoCanvas

_KIND_COLORS: dict[str, QColor] = {
    "player": QColor(56, 189, 248),
    "goalkeeper": QColor(167, 139, 250),
    "ball": QColor(251, 146, 60),
}
_DEFAULT_COLOR = QColor(203, 213, 225)
_SELECTED_COLOR = QColor(253, 224, 71)
_PENDING_COLOR = QColor(244, 114, 182)
_PITCH_LINE_COLOR = QColor(248, 113, 113, 235)
_PITCH_LINE_HALO_COLOR = QColor(0, 0, 0, 150)
_KEYPOINT_COLOR = QColor(255, 255, 255, 245)
_KEYPOINT_HALO_COLOR = QColor(0, 0, 0, 200)


def _map_point(
    mapping: tuple[float, float, float, float, int, int],
    video_x: float,
    video_y: float,
) -> QPointF | None:
    rect_x, rect_y, rect_w, rect_h, frame_width, frame_height = mapping
    if rect_w <= 0.0 or rect_h <= 0.0 or frame_width <= 0 or frame_height <= 0:
        return None
    return QPointF(
        rect_x + video_x / frame_width * rect_w,
        rect_y + video_y / frame_height * rect_h,
    )


def _map_bbox(
    mapping: tuple[float, float, float, float, int, int],
    bbox: tuple[float, float, float, float],
) -> QRectF:
    rect_x, rect_y, rect_w, rect_h, frame_width, frame_height = mapping
    if rect_w <= 0.0 or rect_h <= 0.0 or frame_width <= 0 or frame_height <= 0:
        return QRectF()
    x1, y1, x2, y2 = bbox
    left = rect_x + x1 / frame_width * rect_w
    top = rect_y + y1 / frame_height * rect_h
    right = rect_x + x2 / frame_width * rect_w
    bottom = rect_y + y2 / frame_height * rect_h
    return QRectF(left, top, max(0.0, right - left), max(0.0, bottom - top))


class DetectionOverlayWidget(QWidget):
    selectionChanged = Signal(object)
    ambiguityRequested = Signal(object, object)
    statusMessage = Signal(str)

    def __init__(self, canvas: VideoCanvas) -> None:
        super().__init__(canvas)
        self._canvas = canvas
        self._frame_index: int | None = None
        self._frame_detections: FrameDetections | None = None
        self._selected_id: str | None = None
        self._pending_candidates: tuple[DetectionRecord, ...] = ()
        self._drag_candidate: DetectionRecord | None = None
        self._drag_press_pos: QPointF | None = None
        self._drag_active = False
        self._show_ids = True
        self._show_coordinates = False
        self._show_pitch_lines = False
        self._show_keypoints = False
        self._detections_visible = True
        self._half: int | None = None
        self._match_time_ms: int | None = None

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAutoFillBackground(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

        canvas.set_overlay_widget(self)
        self.show()

    @property
    def frame_index(self) -> int | None:
        return self._frame_index

    @property
    def detections(self) -> tuple[DetectionRecord, ...]:
        if self._frame_detections is None:
            return ()
        return self._frame_detections.detections

    @property
    def selected_detection(self) -> DetectionRecord | None:
        if self._selected_id is None or self._frame_detections is None:
            return None
        return self._frame_detections.find(self._selected_id)

    @property
    def selected_detection_id(self) -> str | None:
        return self._selected_id

    @property
    def pending_candidates(self) -> tuple[DetectionRecord, ...]:
        return self._pending_candidates

    @property
    def show_ids(self) -> bool:
        return self._show_ids

    @property
    def show_coordinates(self) -> bool:
        return self._show_coordinates

    @property
    def show_pitch_lines(self) -> bool:
        return self._show_pitch_lines

    @property
    def show_keypoints(self) -> bool:
        return self._show_keypoints

    @property
    def keypoints(self) -> tuple[tuple[str, float, float], ...]:
        if self._frame_detections is None:
            return ()
        return self._frame_detections.keypoints

    @property
    def pitch_homography(self) -> PitchHomography | None:
        if self._frame_detections is None:
            return None
        return self._frame_detections.homography

    @property
    def half(self) -> int | None:
        return self._half

    @property
    def match_time_ms(self) -> int | None:
        return self._match_time_ms

    def _find_detection(self, detection_id: str) -> DetectionRecord | None:
        if self._frame_detections is None:
            return None
        return self._frame_detections.find(detection_id)

    def _apply_selection(self, record: DetectionRecord | None) -> bool:
        new_id = record.detection_id if record is not None else None
        if new_id == self._selected_id:
            self.update()
            return False
        self._selected_id = new_id
        self.update()
        self.selectionChanged.emit(record)
        return True

    def set_time_context(self, half: int | None, match_time_ms: int | None) -> None:
        self._half = half
        self._match_time_ms = match_time_ms

    def set_frame(self, frame_index: int, frame_detections: FrameDetections | None) -> None:
        matching = (
            frame_detections
            if frame_detections is not None and frame_detections.frame_index == frame_index
            else None
        )
        frame_changed = frame_index != self._frame_index
        self._frame_index = frame_index
        self._frame_detections = matching
        self._pending_candidates = ()
        self._drag_candidate = None
        self._drag_press_pos = None
        self._drag_active = False
        if frame_changed:
            had_selection = self._selected_id is not None
            self._selected_id = None
            if had_selection:
                self.selectionChanged.emit(None)
        elif self._selected_id is not None and matching is not None:
            if matching.find(self._selected_id) is None:
                self._selected_id = None
                self.selectionChanged.emit(None)
        elif self._selected_id is not None and matching is None:
            self._selected_id = None
            self.selectionChanged.emit(None)
        self.update()

    def clear(self) -> None:
        had_selection = self._selected_id is not None
        self._frame_index = None
        self._frame_detections = None
        self._selected_id = None
        self._pending_candidates = ()
        self._drag_candidate = None
        self._drag_press_pos = None
        self._drag_active = False
        self.update()
        if had_selection:
            self.selectionChanged.emit(None)

    def select_detection(self, detection_id: str | None) -> bool:
        self._pending_candidates = ()
        self._drag_candidate = None
        self._drag_press_pos = None
        if detection_id is None:
            self._apply_selection(None)
            self.update()
            return True
        record = self._find_detection(detection_id)
        if record is None:
            self.update()
            return False
        self._apply_selection(record)
        self.update()
        return True

    def cancel_ambiguity(self) -> None:
        self._pending_candidates = ()
        self._drag_candidate = None
        self._drag_press_pos = None
        self.update()

    def set_show_ids(self, show: bool) -> None:
        self._show_ids = bool(show)
        self.update()

    def set_show_coordinates(self, show: bool) -> None:
        self._show_coordinates = bool(show)
        self.update()

    def set_show_pitch_lines(self, show: bool) -> None:
        show = bool(show)
        self._show_pitch_lines = show
        self._sync_visibility()
        self.update()
        if show and self._frame_index is not None and self.pitch_homography is None:
            self.statusMessage.emit(
                "No pitch lines on this frame: fewer than four valid keypoint matches."
            )

    def set_show_keypoints(self, show: bool) -> None:
        show = bool(show)
        self._show_keypoints = show
        self._sync_visibility()
        self.update()
        if show and self._frame_index is not None and not self.keypoints:
            self.statusMessage.emit("No detected pitch keypoints on this frame.")

    def set_overlay_visible(self, visible: bool) -> None:
        self._detections_visible = bool(visible)
        if not self._detections_visible:
            self._pending_candidates = ()
            self._drag_candidate = None
            self._drag_press_pos = None
        self._sync_visibility()

    def _sync_visibility(self) -> None:
        visible = self._detections_visible or self._show_pitch_lines or self._show_keypoints
        self.setVisible(visible)
        if visible:
            self.raise_()
            self.update()

    def _ensure_geometry(self) -> None:
        canvas_rect = self._canvas.rect()
        if self.geometry() != canvas_rect:
            self.setGeometry(canvas_rect)

    def _event_position(self, event: QMouseEvent) -> QPointF:
        self._ensure_geometry()
        return event.position()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        if not self._detections_visible:
            event.ignore()
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self._drag_candidate = None
        self._drag_press_pos = None
        self._drag_active = False
        if not self.isVisible():
            event.ignore()
            return
        position = self._event_position(event)
        pixel = self._canvas.widget_to_video_point(position)
        self._pending_candidates = ()
        if pixel is None:
            self._apply_selection(None)
            event.accept()
            return
        video_x, video_y = pixel
        result = hit_test(self.detections, video_x, video_y)
        if result.is_empty:
            self._apply_selection(None)
            event.accept()
            return
        if not result.is_ambiguous:
            record = result.single
            assert record is not None
            self._apply_selection(record)
            self._drag_candidate = record
            self._drag_press_pos = position
            event.accept()
            return
        self._pending_candidates = result.candidates
        self.update()
        self.ambiguityRequested.emit(result.candidates, position.toPoint())
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._drag_candidate is not None
            and not self._drag_active
            and self._drag_press_pos is not None
            and event.buttons() & Qt.MouseButton.LeftButton
        ):
            position = self._event_position(event)
            distance = (position - self._drag_press_pos).manhattanLength()
            if distance >= QApplication.startDragDistance():
                record = self._drag_candidate
                self._drag_candidate = None
                self._drag_press_pos = None
                self._drag_active = True
                self._begin_drag(record)
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_candidate = None
            self._drag_press_pos = None
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            if self._pending_candidates:
                self.cancel_ambiguity()
                event.accept()
                return
            if self._selected_id is not None:
                self.select_detection(None)
                event.accept()
                return
        super().keyPressEvent(event)

    def _begin_drag(self, record: DetectionRecord) -> None:
        if self._frame_detections is None or not self._detections_visible:
            self._drag_active = False
            return
        payload = build_detection_payload(
            record,
            self._frame_detections,
            half=self._half,
            match_time_ms=self._match_time_ms,
        )
        mime = QMimeData()
        mime.setData(DETECTION_MIME_TYPE, QByteArray(payload.to_json_bytes()))
        mime.setText(payload.to_mime_text())
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(self._make_drag_pixmap(record))
        drag.setHotSpot(QPoint(12, 12))
        if not payload.has_pitch_coordinates:
            self.statusMessage.emit(
                f"{format_detection_name(record)} has no pitch coordinates "
                "(calibration unavailable)."
            )
        try:
            drag.exec(Qt.DropAction.CopyAction, Qt.DropAction.CopyAction)
        finally:
            self._drag_active = False
            self.update()

    def _make_drag_pixmap(self, record: DetectionRecord) -> QPixmap:
        pixmap = QPixmap(190, 44)
        pixmap.fill(QColor(0, 0, 0, 0))
        painter = QPainter(pixmap)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(20, 20, 24, 225))
            painter.drawRoundedRect(QRectF(0.5, 0.5, 189, 43), 6, 6)
            painter.setPen(QColor(245, 245, 245))
            painter.drawText(
                QRectF(8, 4, 174, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                format_detection_name(record),
            )
            painter.setPen(QColor(203, 213, 225))
            painter.drawText(
                QRectF(8, 22, 174, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"pitch {format_pitch_coordinates(record.pitch_coordinates)}",
            )
        finally:
            painter.end()
        return pixmap

    def _label_text(self, record: DetectionRecord, *, selected: bool) -> str:
        parts: list[str] = []
        show_ids = self._show_ids or selected
        show_coordinates = self._show_coordinates or selected
        if show_ids:
            parts.append(format_short_name(record))
        if show_coordinates:
            coords = format_pitch_coordinates(record.pitch_coordinates)
            parts.append(coords if record.pitch_coordinates is not None else "no pitch")
        return " ".join(parts)

    def _draw_box(
        self,
        painter: QPainter,
        record: DetectionRecord,
        *,
        selected: bool,
        pending: bool,
        mapping: tuple[float, float, float, float, int, int],
        metrics: QFontMetrics,
    ) -> None:
        rect = _map_bbox(mapping, record.bbox)
        if rect.width() <= 0.0 and rect.height() <= 0.0:
            return
        color = _SELECTED_COLOR if selected else _KIND_COLORS.get(record.kind, _DEFAULT_COLOR)
        if pending:
            pen = QPen(_PENDING_COLOR, 2.5, Qt.PenStyle.DashLine)
        else:
            pen = QPen(color, 3.0 if selected else 2.0)
        if selected and not pending:
            painter.setPen(QPen(QColor(0, 0, 0, 190), 5.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect)

        text = self._label_text(record, selected=selected)
        if not text:
            return
        text_width = metrics.horizontalAdvance(text)
        text_height = metrics.height()
        x = max(0.0, min(rect.left(), self.width() - text_width - 6.0))
        y = rect.top() - text_height - 4.0
        if y < 0.0:
            y = min(self.height() - text_height - 4.0, rect.bottom() + 4.0)
        y = max(0.0, y)
        label_rect = QRectF(x, y, text_width + 6.0, text_height + 2.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 180))
        painter.drawRect(label_rect)
        painter.setPen(color if not selected else _SELECTED_COLOR)
        painter.drawText(
            label_rect.adjusted(3.0, 0.0, -3.0, 0.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            text,
        )

    def _draw_pitch_lines(
        self,
        painter: QPainter,
        homography: PitchHomography,
        frame_width: int,
        frame_height: int,
        mapping: tuple[float, float, float, float, int, int],
    ) -> None:
        projected = project_pitch_lines(
            homography, frame_width, frame_height
        ) + project_pitch_circle(homography, frame_width, frame_height)
        widget_segments: list[tuple[QPointF, QPointF]] = []
        for start_x, start_y, end_x, end_y in projected:
            start = _map_point(mapping, start_x, start_y)
            end = _map_point(mapping, end_x, end_y)
            if start is None or end is None:
                continue
            widget_segments.append((start, end))
        if not widget_segments:
            return
        painter.save()
        try:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(
                QPen(
                    _PITCH_LINE_HALO_COLOR,
                    4.0,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
            )
            for start, end in widget_segments:
                painter.drawLine(start, end)
            painter.setPen(
                QPen(
                    _PITCH_LINE_COLOR,
                    2.0,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
            )
            for start, end in widget_segments:
                painter.drawLine(start, end)
        finally:
            painter.restore()

    def _draw_keypoints(
        self,
        painter: QPainter,
        keypoints: tuple[tuple[str, float, float], ...],
        frame_width: int,
        frame_height: int,
        mapping: tuple[float, float, float, float, int, int],
        metrics: QFontMetrics,
    ) -> None:
        for _label, image_x, image_y in keypoints:
            if image_x < 0.0 or image_y < 0.0:
                continue
            if image_x >= frame_width or image_y >= frame_height:
                continue
            point = _map_point(mapping, image_x, image_y)
            if point is None:
                continue
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(_KEYPOINT_HALO_COLOR, 2.5))
            painter.drawEllipse(point, 5.0, 5.0)
            painter.setBrush(_KEYPOINT_COLOR)
            painter.setPen(QPen(QColor(0, 0, 0, 220), 1.0))
            painter.drawEllipse(point, 3.5, 3.5)
            text = format_keypoint_coordinate(_label)
            if text is None:
                continue
            text_width = metrics.horizontalAdvance(text)
            text_height = metrics.height()
            label_x = min(max(0.0, point.x() + 7.0), self.width() - text_width - 6.0)
            label_y = min(
                max(0.0, point.y() - text_height - 2.0),
                self.height() - text_height - 2.0,
            )
            label_rect = QRectF(label_x, label_y, text_width + 6.0, text_height + 2.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 180))
            painter.drawRect(label_rect)
            painter.setPen(_KEYPOINT_COLOR)
            painter.drawText(
                label_rect.adjusted(3.0, 0.0, -3.0, 0.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                text,
            )

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        frame_width, frame_height = self._canvas.frame_size()
        if frame_width <= 0 or frame_height <= 0:
            return
        detections = self.detections if self._detections_visible else ()
        homography = self.pitch_homography
        draw_pitch_lines = self._show_pitch_lines and homography is not None
        keypoints = self.keypoints if self._show_keypoints else ()
        if not detections and not draw_pitch_lines and not keypoints:
            return
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            font = painter.font()
            if font.pointSize() > 8:
                font.setPointSize(8)
                painter.setFont(font)
            metrics = painter.fontMetrics()
            rect = self._canvas.video_rect()
            mapping = (
                rect.x(),
                rect.y(),
                rect.width(),
                rect.height(),
                frame_width,
                frame_height,
            )

            if draw_pitch_lines:
                assert homography is not None
                self._draw_pitch_lines(painter, homography, frame_width, frame_height, mapping)
            if keypoints:
                self._draw_keypoints(
                    painter, keypoints, frame_width, frame_height, mapping, metrics
                )
            if not detections:
                return

            selected_id = self._selected_id
            selected = self.selected_detection
            pending_ids = {record.detection_id for record in self._pending_candidates}

            for record in detections:
                if selected is not None and record.detection_id == selected_id:
                    continue
                self._draw_box(
                    painter,
                    record,
                    selected=False,
                    pending=record.detection_id in pending_ids,
                    mapping=mapping,
                    metrics=metrics,
                )
            if selected is not None:
                self._draw_box(
                    painter,
                    selected,
                    selected=True,
                    pending=selected.detection_id in pending_ids,
                    mapping=mapping,
                    metrics=metrics,
                )
        finally:
            painter.end()
