from __future__ import annotations

from PySide6.QtCore import QMargins
from PySide6.QtGui import (
    QFont,
    QFontMetrics,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLineEdit,
    QProxyStyle,
    QStyle,
    QWidget,
)

REFERENCE_FONT_HEIGHT = 15.0
MIN_UI_SCALE = 0.8
MAX_UI_SCALE = 1.6
_APP_STYLE_FLAG = "_football_stylesheet_applied"
_ROUNDED_STYLE_FLAG = "_football_rounded_style_installed"


def ui_scale(widget: QWidget | None = None) -> float:
    app = QApplication.instance()
    if widget is not None:
        font = widget.font()
    elif app is not None:
        font = app.font()
    else:
        return 1.0
    height = QFontMetrics(font).height()
    if height <= 0:
        return 1.0
    return max(MIN_UI_SCALE, min(MAX_UI_SCALE, height / REFERENCE_FONT_HEIGHT))


def scaled_px(value: float, widget: QWidget | None = None, minimum: int = 1) -> int:
    return max(minimum, int(round(float(value) * ui_scale(widget))))


def scaled_margins(
    left: int,
    top: int,
    right: int,
    bottom: int,
    widget: QWidget | None = None,
) -> QMargins:
    return QMargins(
        scaled_px(left, widget, 0),
        scaled_px(top, widget, 0),
        scaled_px(right, widget, 0),
        scaled_px(bottom, widget, 0),
    )


def scaled_font(base_font: QFont, factor: float, min_point_size: float = 7.0) -> QFont:
    font = QFont(base_font)
    if font.pointSizeF() > 0:
        font.setPointSizeF(max(min_point_size, font.pointSizeF() * factor))
    elif font.pixelSize() > 0:
        font.setPixelSize(max(8, int(round(font.pixelSize() * factor))))
    return font


class _RoundedLineEditStyle(QProxyStyle):
    def drawPrimitive(self, element, option, painter, widget=None) -> None:
        if element == QStyle.PrimitiveElement.PE_PanelLineEdit and isinstance(widget, QLineEdit):
            self._draw_line_edit_panel(option, painter, widget)
            return
        super().drawPrimitive(element, option, painter, widget)

    def _draw_line_edit_panel(self, option, painter, widget: QLineEdit) -> None:
        palette = option.palette
        enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
        focused = bool(option.state & QStyle.StateFlag.State_HasFocus) and enabled
        fill_role = QPalette.ColorRole.Base if enabled else QPalette.ColorRole.Window
        if focused:
            border_role = QPalette.ColorRole.Highlight
        elif enabled:
            border_role = QPalette.ColorRole.Midlight
        else:
            border_role = QPalette.ColorRole.Mid
        radius = max(4, int(round(6 * ui_scale(widget))))
        rect = option.rect.adjusted(0, 0, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillPath(path, palette.color(fill_role))
        painter.setPen(QPen(palette.color(border_role), 1))
        painter.drawPath(path)
        painter.restore()


def build_app_stylesheet(scale: float | None = None) -> str:
    if scale is None:
        scale = ui_scale()
    radius = max(4, int(round(6 * scale)))
    pad_v = max(2, int(round(3 * scale)))
    btn_h = max(6, int(round(10 * scale)))
    return f"""
QPushButton {{
    border: 1px solid palette(midlight);
    border-radius: {radius}px;
    padding: {pad_v}px {btn_h}px;
    background-color: palette(button);
    color: palette(button-text);
}}
QPushButton:hover {{
    background-color: palette(midlight);
}}
QPushButton:pressed {{
    background-color: palette(dark);
}}
QPushButton:checked {{
    background-color: palette(highlight);
    border-color: palette(highlight);
    color: palette(highlighted-text);
}}
QPushButton:disabled {{
    background-color: palette(button);
    border-color: palette(mid);
    color: palette(midlight);
}}
"""


def _install_rounded_line_edit_style(app: QApplication) -> None:
    if getattr(app, _ROUNDED_STYLE_FLAG, False):
        return
    app.setStyle(_RoundedLineEditStyle())
    setattr(app, _ROUNDED_STYLE_FLAG, True)


def apply_app_stylesheet(app: QApplication | None = None) -> None:
    target = app if app is not None else QApplication.instance()
    if target is None or getattr(target, _APP_STYLE_FLAG, False):
        return
    _install_rounded_line_edit_style(target)
    target.setStyleSheet(build_app_stylesheet())
    setattr(target, _APP_STYLE_FLAG, True)


def fit_dialog_size(
    dialog: QDialog,
    preferred_width: int,
    preferred_height: int,
    *,
    minimum_width: int = 480,
    minimum_height: int = 320,
) -> None:
    scale = max(1.0, ui_scale(dialog))
    width = int(round(preferred_width * scale))
    height = int(round(preferred_height * scale))
    screen = dialog.screen() or QGuiApplication.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        width = min(width, int(round(available.width() * 0.92)))
        height = min(height, int(round(available.height() * 0.88)))
    dialog.resize(max(minimum_width, width), max(minimum_height, height))
