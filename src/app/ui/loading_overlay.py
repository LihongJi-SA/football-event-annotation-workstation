from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPaintEvent,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import QWidget

from app.ui.responsive import scaled_font, scaled_px

LOADING_STAGE_PENDING = "pending"
LOADING_STAGE_ACTIVE = "active"
LOADING_STAGE_DONE = "done"
LOADING_STAGE_SKIPPED = "skipped"
LOADING_STAGE_FAILED = "failed"

_LOADING_STAGE_STATUSES = {
    LOADING_STAGE_PENDING,
    LOADING_STAGE_ACTIVE,
    LOADING_STAGE_DONE,
    LOADING_STAGE_SKIPPED,
    LOADING_STAGE_FAILED,
}

PROJECT_LOADING_STAGES: tuple[tuple[str, str], ...] = (
    ("database", "Project database"),
    ("events", "Events"),
    ("history", "Event history"),
    ("video", "Video"),
    ("annotation", "Annotation file"),
    ("formation", "Formation"),
)

_DEFAULT_DETAILS = {
    LOADING_STAGE_PENDING: "Waiting",
    LOADING_STAGE_ACTIVE: "Loading...",
    LOADING_STAGE_DONE: "Done",
    LOADING_STAGE_SKIPPED: "Skipped",
    LOADING_STAGE_FAILED: "Failed",
}

_ACCENT_COLOR = QColor(56, 189, 248)
_SUCCESS_COLOR = QColor(34, 197, 94)
_ERROR_COLOR = QColor(248, 113, 113)
_BACKDROP_COLOR = QColor(0, 0, 0, 160)


def _mix(left: QColor, right: QColor, amount: float) -> QColor:
    return QColor(
        round(left.red() + (right.red() - left.red()) * amount),
        round(left.green() + (right.green() - left.green()) * amount),
        round(left.blue() + (right.blue() - left.blue()) * amount),
    )


def _label_colors(palette: QPalette) -> dict[str, QColor]:
    text = palette.color(QPalette.ColorRole.WindowText)
    window = palette.color(QPalette.ColorRole.Window)
    return {
        LOADING_STAGE_PENDING: _mix(text, window, 0.45),
        LOADING_STAGE_ACTIVE: text,
        LOADING_STAGE_DONE: _mix(text, window, 0.15),
        LOADING_STAGE_SKIPPED: _mix(text, window, 0.55),
        LOADING_STAGE_FAILED: _ERROR_COLOR,
    }


def _detail_colors(palette: QPalette) -> dict[str, QColor]:
    text = palette.color(QPalette.ColorRole.WindowText)
    window = palette.color(QPalette.ColorRole.Window)
    return {
        LOADING_STAGE_PENDING: _mix(text, window, 0.5),
        LOADING_STAGE_ACTIVE: _ACCENT_COLOR,
        LOADING_STAGE_DONE: _SUCCESS_COLOR,
        LOADING_STAGE_SKIPPED: _mix(text, window, 0.6),
        LOADING_STAGE_FAILED: _ERROR_COLOR,
    }


@dataclass(slots=True)
class LoadingStage:
    key: str
    label: str
    status: str = LOADING_STAGE_PENDING
    detail: str = ""


class ProjectLoadingOverlay(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._title = "Opening project"
        self._subtitle = ""
        self._stages: list[LoadingStage] = []
        self._active = False
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAutoFillBackground(False)
        self.hide()

    @property
    def active(self) -> bool:
        return self._active

    @property
    def title(self) -> str:
        return self._title

    @property
    def subtitle(self) -> str:
        return self._subtitle

    @property
    def stages(self) -> tuple[LoadingStage, ...]:
        return tuple(self._stages)

    def stage(self, key: str) -> LoadingStage | None:
        for stage in self._stages:
            if stage.key == key:
                return stage
        return None

    def stage_status(self, key: str) -> str | None:
        stage = self.stage(key)
        return stage.status if stage is not None else None

    def stage_detail(self, key: str) -> str | None:
        stage = self.stage(key)
        return stage.detail if stage is not None else None

    def active_stage_key(self) -> str | None:
        for stage in self._stages:
            if stage.status == LOADING_STAGE_ACTIVE:
                return stage.key
        return None

    def progress_fraction(self) -> float:
        if not self._stages:
            return 0.0
        resolved = sum(
            1
            for stage in self._stages
            if stage.status in {LOADING_STAGE_DONE, LOADING_STAGE_SKIPPED, LOADING_STAGE_FAILED}
        )
        if any(stage.status == LOADING_STAGE_ACTIVE for stage in self._stages):
            value = float(resolved) + 0.35
        else:
            value = float(resolved)
        return max(0.0, min(1.0, value / float(len(self._stages))))

    def start(self, title: str = "Opening project", subtitle: str = "") -> None:
        self._title = title
        self._subtitle = subtitle
        self._stages = [LoadingStage(key, label) for key, label in PROJECT_LOADING_STAGES]
        self._active = True
        self.show()
        self.raise_()
        self.update()

    def finish(self) -> None:
        self._active = False
        self.hide()

    def set_stage(self, key: str, status: str, detail: str = "") -> None:
        if status not in _LOADING_STAGE_STATUSES:
            raise ValueError(f"Unknown loading stage status: {status}")
        for stage in self._stages:
            if stage.key == key:
                stage.status = status
                stage.detail = detail
                self.update()
                return
        raise KeyError(key)

    def _detail_text(self, stage: LoadingStage) -> str:
        if stage.detail:
            return stage.detail
        return _DEFAULT_DETAILS.get(stage.status, "")

    def _draw_status_icon(
        self,
        painter: QPainter,
        status: str,
        center: QPointF,
        radius: float,
        palette: QPalette,
    ) -> None:
        text = palette.color(QPalette.ColorRole.WindowText)
        window = palette.color(QPalette.ColorRole.Window)
        muted = _mix(text, window, 0.55)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if status == LOADING_STAGE_PENDING:
            pen = QPen(muted, max(1.2, radius * 0.22))
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, radius * 0.72, radius * 0.72)
        elif status == LOADING_STAGE_ACTIVE:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_ACCENT_COLOR)
            painter.drawEllipse(center, radius * 0.82, radius * 0.82)
            painter.setBrush(window)
            painter.drawEllipse(center, radius * 0.28, radius * 0.28)
        elif status == LOADING_STAGE_DONE:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_SUCCESS_COLOR)
            painter.drawEllipse(center, radius * 0.82, radius * 0.82)
            pen = QPen(window, max(1.4, radius * 0.26))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            points = [
                QPointF(center.x() - radius * 0.4, center.y() + radius * 0.02),
                QPointF(center.x() - radius * 0.1, center.y() + radius * 0.32),
                QPointF(center.x() + radius * 0.42, center.y() - radius * 0.3),
            ]
            painter.drawPolyline(points)
        elif status == LOADING_STAGE_FAILED:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_ERROR_COLOR)
            painter.drawEllipse(center, radius * 0.82, radius * 0.82)
            pen = QPen(window, max(1.4, radius * 0.26))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            offset = radius * 0.34
            painter.drawLine(
                QPointF(center.x() - offset, center.y() - offset),
                QPointF(center.x() + offset, center.y() + offset),
            )
            painter.drawLine(
                QPointF(center.x() + offset, center.y() - offset),
                QPointF(center.x() - offset, center.y() + offset),
            )
        elif status == LOADING_STAGE_SKIPPED:
            pen = QPen(muted, max(1.2, radius * 0.22))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, radius * 0.72, radius * 0.72)
            painter.drawLine(
                QPointF(center.x() - radius * 0.36, center.y()),
                QPointF(center.x() + radius * 0.36, center.y()),
            )
        painter.restore()

    def paintEvent(self, event: QPaintEvent) -> None:
        if not self._active or not self._stages:
            return
        painter = QPainter(self)
        try:
            palette = self.palette()
            window_color = palette.color(QPalette.ColorRole.Window)
            text_color = palette.color(QPalette.ColorRole.WindowText)
            border_color = palette.color(QPalette.ColorRole.Midlight)
            base_color = palette.color(QPalette.ColorRole.Base)
            muted_color = _mix(text_color, window_color, 0.5)
            label_colors = _label_colors(palette)
            detail_colors = _detail_colors(palette)
            painter.fillRect(self.rect(), _BACKDROP_COLOR)
            base_font = self.font()
            title_font = scaled_font(base_font, 1.2)
            title_font.setBold(True)
            subtitle_font = QFont(base_font)
            row_font = QFont(base_font)
            active_row_font = QFont(base_font)
            active_row_font.setBold(True)
            status_font = scaled_font(base_font, 0.9)
            title_metrics = QFontMetrics(title_font)
            subtitle_metrics = QFontMetrics(subtitle_font)
            row_metrics = QFontMetrics(row_font)
            active_row_metrics = QFontMetrics(active_row_font)
            status_metrics = QFontMetrics(status_font)

            padding = scaled_px(16, self)
            icon_slot = scaled_px(20, self)
            status_gap = scaled_px(12, self)
            row_height = max(scaled_px(20, self), row_metrics.height() + scaled_px(6, self))
            header_spacing = scaled_px(8, self)
            progress_height = max(4, scaled_px(6, self))
            progress_spacing = scaled_px(10, self)
            max_label_width = max(
                max(
                    row_metrics.horizontalAdvance(stage.label),
                    active_row_metrics.horizontalAdvance(stage.label),
                )
                for stage in self._stages
            ) + scaled_px(6, self)
            max_status_width = max(
                status_metrics.horizontalAdvance(self._detail_text(stage)) for stage in self._stages
            )
            content_width = max(
                title_metrics.horizontalAdvance(self._title),
                subtitle_metrics.horizontalAdvance(self._subtitle) if self._subtitle else 0,
                icon_slot + max_label_width + status_gap + max_status_width,
            )
            panel_width = max(scaled_px(320, self), content_width + 2 * padding)
            max_panel_width = max(scaled_px(160, self), self.width() - scaled_px(24, self))
            panel_width = min(panel_width, max_panel_width)
            title_height = title_metrics.height()
            subtitle_height = (
                subtitle_metrics.height() + scaled_px(2, self) if self._subtitle else 0
            )
            fixed_height = (
                2 * padding
                + title_height
                + subtitle_height
                + header_spacing
                + progress_height
                + progress_spacing
            )
            panel_height = fixed_height + len(self._stages) * row_height
            max_panel_height = max(scaled_px(96, self), self.height() - scaled_px(24, self))
            if panel_height > max_panel_height:
                available_steps = max(0, max_panel_height - fixed_height)
                row_height = max(scaled_px(16, self), available_steps // len(self._stages))
                panel_height = min(max_panel_height, fixed_height + len(self._stages) * row_height)
            panel = QRectF(
                (self.width() - panel_width) / 2.0,
                (self.height() - panel_height) / 2.0,
                float(panel_width),
                float(panel_height),
            )
            radius = float(max(4, scaled_px(6, self)))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(border_color, 1.0))
            painter.setBrush(window_color)
            painter.drawRoundedRect(panel, radius, radius)

            content_width_px = max(1, panel_width - 2 * padding)
            x = panel.left() + padding
            y = panel.top() + padding
            painter.setFont(title_font)
            painter.setPen(text_color)
            elided_title = title_metrics.elidedText(
                self._title, Qt.TextElideMode.ElideRight, content_width_px
            )
            painter.drawText(
                QRectF(x, y, content_width_px, title_height),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                elided_title,
            )
            y += title_height
            if self._subtitle:
                painter.setFont(subtitle_font)
                painter.setPen(muted_color)
                elided_subtitle = subtitle_metrics.elidedText(
                    self._subtitle, Qt.TextElideMode.ElideRight, content_width_px
                )
                painter.drawText(
                    QRectF(x, y, content_width_px, subtitle_height),
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    elided_subtitle,
                )
                y += subtitle_height
            y += header_spacing

            bar_rect = QRectF(x, y, float(content_width_px), float(progress_height))
            bar_radius = float(progress_height) / 2.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(base_color)
            painter.drawRoundedRect(bar_rect, bar_radius, bar_radius)
            fraction = self.progress_fraction()
            if fraction > 0.0:
                fill_width = bar_rect.width() * fraction
                fill_radius = min(bar_radius, fill_width / 2.0)
                fill_rect = QRectF(bar_rect.left(), bar_rect.top(), fill_width, bar_rect.height())
                painter.setBrush(_ACCENT_COLOR)
                painter.drawRoundedRect(fill_rect, fill_radius, fill_radius)
            y += progress_height + progress_spacing

            label_width = min(
                max_label_width,
                max(0.0, float(content_width_px - icon_slot - status_gap)),
            )
            status_left = x + icon_slot + label_width + status_gap
            status_width = max(0.0, panel.right() - padding - status_left)
            icon_radius = max(5.0, float(scaled_px(6, self)))
            icon_center_x = x + icon_radius + max(0.0, float(scaled_px(1, self)))
            for index, stage in enumerate(self._stages):
                row_top = y + index * row_height
                if row_top >= panel.bottom() - 2:
                    break
                center_y = row_top + row_height / 2.0
                self._draw_status_icon(
                    painter,
                    stage.status,
                    QPointF(icon_center_x, center_y),
                    icon_radius,
                    palette,
                )
                painter.setFont(
                    active_row_font if stage.status == LOADING_STAGE_ACTIVE else row_font
                )
                painter.setPen(label_colors.get(stage.status, text_color))
                label_rect = QRectF(
                    x + icon_slot,
                    row_top,
                    label_width,
                    float(row_height),
                )
                label_metrics = (
                    active_row_metrics if stage.status == LOADING_STAGE_ACTIVE else row_metrics
                )
                elided_label = label_metrics.elidedText(
                    stage.label, Qt.TextElideMode.ElideRight, max(0, int(label_width))
                )
                painter.drawText(
                    label_rect,
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    elided_label,
                )
                detail_text = self._detail_text(stage)
                painter.setFont(status_font)
                painter.setPen(detail_colors.get(stage.status, muted_color))
                status_rect = QRectF(
                    status_left,
                    row_top,
                    status_width,
                    float(row_height),
                )
                elided_detail = status_metrics.elidedText(
                    detail_text, Qt.TextElideMode.ElideRight, max(0, int(status_width))
                )
                painter.drawText(
                    status_rect,
                    int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                    elided_detail,
                )
        finally:
            painter.end()
