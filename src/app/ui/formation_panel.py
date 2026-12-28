from __future__ import annotations

from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.formation import (
    FORMATION_IMAGE_HEIGHT,
    FORMATION_IMAGE_WIDTH,
    MARKER_HIT_RADIUS,
    TEAM_IDS,
    FormationDisplay,
    FormationTeamDisplay,
    formation_click_positions,
)
from app.ui.responsive import scaled_px

FORMATION_CARD_MIN_HEIGHT = 232
FORMATION_PANEL_MIN_HEIGHT = 252
SELECTION_HIGHLIGHT_ORANGE = "#f97316"
SELECTION_HIGHLIGHT_WHITE_MIX = 0.30
FORMATION_SOURCE_CROPS: dict[str, tuple[int, int, int, int]] = {
    "rendered": (33, 33, 532, 824),
    "png": (34, 34, 531, 820),
}
FORMATION_CARD_ASPECT_RATIO = max(
    crop_width / crop_height
    for _crop_x, _crop_y, crop_width, crop_height in FORMATION_SOURCE_CROPS.values()
)


def _soft_selection_color() -> QColor:
    base = QColor(SELECTION_HIGHLIGHT_ORANGE)
    mix = SELECTION_HIGHLIGHT_WHITE_MIX
    return QColor(
        round(base.red() + (255 - base.red()) * mix),
        round(base.green() + (255 - base.green()) * mix),
        round(base.blue() + (255 - base.blue()) * mix),
    )


class _FormationImageLabel(QLabel):
    clicked = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._highlight_color: QColor | None = None

    @property
    def highlight_color(self) -> QColor | None:
        return self._highlight_color

    def set_highlight_color(self, color: QColor | None) -> None:
        normalized = QColor(color) if color is not None else None
        if normalized == self._highlight_color:
            return
        self._highlight_color = normalized
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._highlight_color is None:
            return
        width = max(2.0, float(scaled_px(3, self)))
        inset = width / 2.0
        rect = QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        if rect.width() <= 0 or rect.height() <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(self._highlight_color, width)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        radius = max(3.0, float(scaled_px(6, self)))
        painter.drawRoundedRect(rect, radius, radius)
        painter.end()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(event.position().toPoint())
        super().mouseReleaseEvent(event)


class FormationCard(QFrame):
    playerClicked = Signal(str, str)

    def __init__(self, team_id: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.team_id = team_id
        self.team_title = f"Team {team_id}"
        self.source = "empty"
        self.image_path: str | None = None
        self.message = ""
        self._selected = False
        self._source_pixmap: QPixmap | None = None
        self._scaled_pixmap: QPixmap | None = None
        self._source_cropped: QPixmap | None = None
        self._scaled_target: QSize | None = None
        self._source_crop = (0, 0, 0, 0)
        self._player_points: list[tuple[str, float, float]] = []
        self.setObjectName("formationCard")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setMinimumWidth(max(120, scaled_px(120, self)))
        self.setMinimumHeight(
            max(FORMATION_CARD_MIN_HEIGHT, scaled_px(FORMATION_CARD_MIN_HEIGHT, self))
        )
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.image_label = _FormationImageLabel(self)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setWordWrap(True)
        self.image_label.setMinimumSize(QSize(0, 0))
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image_label.clicked.connect(self._on_image_clicked)
        layout.addWidget(self.image_label)
        self.set_placeholder("Formation not loaded")

    @property
    def has_image(self) -> bool:
        return self._source_pixmap is not None and not self._source_pixmap.isNull()

    @property
    def is_selected(self) -> bool:
        return self._selected

    def set_selected(self, selected: bool) -> None:
        selected = bool(selected)
        if selected == self._selected:
            return
        self._selected = selected
        color = _soft_selection_color() if selected else None
        self.image_label.set_highlight_color(color)

    def _clear_player_points(self) -> None:
        self._player_points = []
        self.image_label.setToolTip("")
        self.image_label.setCursor(Qt.CursorShape.ArrowCursor)

    def _set_player_points(self, team: FormationTeamDisplay) -> None:
        self._player_points = list(formation_click_positions(team))
        if self._player_points:
            self.image_label.setToolTip("Click a player circle to fill the event player number")
            self.image_label.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.image_label.setToolTip("")
            self.image_label.setCursor(Qt.CursorShape.ArrowCursor)

    def set_placeholder(self, text: str) -> None:
        self._source_pixmap = None
        self._scaled_pixmap = None
        self._source_cropped = None
        self._scaled_target = None
        self._source_crop = (0, 0, 0, 0)
        self._clear_player_points()
        self.image_label.setPixmap(QPixmap())
        self.image_label.setText(text)

    def set_loading(self, title: str | None = None) -> None:
        if title:
            self.team_title = title
        self.source = "loading"
        self.image_path = None
        self.message = "Loading formation..."
        self.set_placeholder(f"{self.team_title}\nLoading formation...")

    def set_empty(self, title: str, message: str = "") -> None:
        self.team_title = title
        self.source = "empty"
        self.image_path = None
        self.message = message
        text = title
        if message:
            text = f"{title}\n{message}"
        self.set_placeholder(text)

    def set_display(self, team: FormationTeamDisplay | None) -> None:
        if team is None:
            self.set_empty(self.team_title)
            return
        self.team_title = team.title
        self.source = team.source
        self.image_path = team.image_path
        self.message = team.message
        if team.image is None or team.image.isNull():
            self.set_empty(team.title, team.message)
            return
        self._source_pixmap = QPixmap.fromImage(team.image)
        self._source_cropped = None
        self._scaled_target = None
        self._set_player_points(team)
        self.image_label.setText("")
        self._rescale()

    def _rescale(self) -> None:
        if self._source_pixmap is None or self._source_pixmap.isNull():
            self._scaled_pixmap = None
            self._source_cropped = None
            self._scaled_target = None
            self._source_crop = (0, 0, 0, 0)
            return
        target = self.image_label.size()
        if target.width() <= 2 or target.height() <= 2:
            target = QSize(FORMATION_CARD_MIN_HEIGHT * 2 // 3, FORMATION_CARD_MIN_HEIGHT - 8)
        if self._scaled_pixmap is not None and self._scaled_target == target:
            return
        if self._source_cropped is None:
            source_width = self._source_pixmap.width()
            source_height = self._source_pixmap.height()
            crop = FORMATION_SOURCE_CROPS.get(self.source)
            if (
                crop is None
                or source_width != FORMATION_IMAGE_WIDTH
                or source_height != FORMATION_IMAGE_HEIGHT
            ):
                crop = (0, 0, source_width, source_height)
            self._source_crop = crop
            crop_x, crop_y, crop_width, crop_height = crop
            self._source_cropped = self._source_pixmap.copy(crop_x, crop_y, crop_width, crop_height)
        scaled = self._source_cropped.scaled(
            target,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._scaled_pixmap = scaled
        self._scaled_target = QSize(target)
        self.image_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _label_geometry(self) -> tuple[float, float, float, float] | None:
        if self._source_pixmap is None or self._scaled_pixmap is None:
            return None
        if self._source_pixmap.isNull() or self._scaled_pixmap.isNull():
            return None
        source_width = self._source_pixmap.width()
        source_height = self._source_pixmap.height()
        scaled_width = self._scaled_pixmap.width()
        scaled_height = self._scaled_pixmap.height()
        if source_width <= 0 or source_height <= 0 or scaled_width <= 0 or scaled_height <= 0:
            return None
        rect = self.image_label.contentsRect()
        offset_x = rect.x() + (rect.width() - scaled_width) / 2.0
        offset_y = rect.y() + (rect.height() - scaled_height) / 2.0
        _crop_x, _crop_y, crop_width, crop_height = self._source_crop
        return (
            offset_x,
            offset_y,
            crop_width / scaled_width,
            crop_height / scaled_height,
        )

    def _source_point_for_position(self, position: QPoint) -> QPointF | None:
        geometry = self._label_geometry()
        if geometry is None or self._scaled_pixmap is None:
            return None
        offset_x, offset_y, scale_x, scale_y = geometry
        scaled_width = self._scaled_pixmap.width()
        scaled_height = self._scaled_pixmap.height()
        if (
            position.x() < offset_x
            or position.y() < offset_y
            or position.x() > offset_x + scaled_width
            or position.y() > offset_y + scaled_height
        ):
            return None
        crop_left, crop_top, _crop_width, _crop_height = self._source_crop
        return QPointF(
            crop_left + (position.x() - offset_x) * scale_x,
            crop_top + (position.y() - offset_y) * scale_y,
        )

    def player_at_label_pos(self, position: QPoint) -> str | None:
        point = self._source_point_for_position(position)
        if point is None or not self._player_points:
            return None
        radius = MARKER_HIT_RADIUS
        best_player: str | None = None
        best_distance = radius * radius
        for player_id, x, y in self._player_points:
            distance = (point.x() - x) ** 2 + (point.y() - y) ** 2
            if distance <= best_distance:
                best_distance = distance
                best_player = player_id
        return best_player

    def player_label_point(self, player_id: str) -> QPoint | None:
        geometry = self._label_geometry()
        if geometry is None or self._scaled_pixmap is None:
            return None
        offset_x, offset_y, scale_x, scale_y = geometry
        crop_left, crop_top, _crop_width, _crop_height = self._source_crop
        for candidate, x, y in self._player_points:
            if candidate != player_id:
                continue
            return QPoint(
                round(offset_x + (x - crop_left) / scale_x),
                round(offset_y + (y - crop_top) / scale_y),
            )
        return None

    def _on_image_clicked(self, position: object) -> None:
        if not isinstance(position, QPoint):
            return
        player_id = self.player_at_label_pos(position)
        if player_id is not None:
            self.playerClicked.emit(self.team_id, player_id)


class FormationPanel(QWidget):
    playerClicked = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("formationPanel")
        self.setMinimumHeight(
            max(FORMATION_PANEL_MIN_HEIGHT, scaled_px(FORMATION_PANEL_MIN_HEIGHT, self))
        )
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(
            scaled_px(4, self, minimum=0),
            scaled_px(4, self, minimum=0),
            scaled_px(4, self, minimum=0),
            scaled_px(4, self, minimum=0),
        )
        layout.setSpacing(scaled_px(3, self, minimum=2))

        self.formation_separator = QFrame(self)
        self.formation_separator.setFrameShape(QFrame.Shape.HLine)
        self.formation_separator.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(self.formation_separator)

        cards_layout = QHBoxLayout()
        cards_layout.setContentsMargins(0, 0, 0, 0)
        cards_layout.setSpacing(scaled_px(4, self, minimum=2))
        self._cards_layout = cards_layout
        self._half = 1
        self.team1_card = FormationCard("1", self)
        self.team2_card = FormationCard("2", self)
        self.team1_card.playerClicked.connect(self.playerClicked)
        self.team2_card.playerClicked.connect(self.playerClicked)
        self.cards: tuple[FormationCard, FormationCard] = (self.team1_card, self.team2_card)
        cards_layout.addWidget(self.team1_card, 1)
        cards_layout.addWidget(self.team2_card, 1)
        layout.addLayout(cards_layout)
        self._display: FormationDisplay | None = None
        self._selected_team: str | None = None
        self.set_placeholder("No project open")

    @property
    def display(self) -> FormationDisplay | None:
        return self._display

    @property
    def selected_team(self) -> str | None:
        return self._selected_team

    def set_selected_team(self, team: object) -> None:
        normalized: str | None = None
        if team is not None and not isinstance(team, bool):
            text = str(team).strip()
            if text in TEAM_IDS:
                normalized = text
        if normalized == self._selected_team:
            return
        self._selected_team = normalized
        for card in self.cards:
            card.set_selected(card.team_id == normalized)

    @property
    def half(self) -> int:
        return self._half

    @property
    def visible_cards(self) -> tuple[FormationCard, FormationCard]:
        if self._half == 2:
            return (self.team2_card, self.team1_card)
        return (self.team1_card, self.team2_card)

    def preferred_aspect_width(self) -> int:
        margins = self.layout().contentsMargins()
        separator_height = self.formation_separator.sizeHint().height()
        card_height = (
            self.height()
            - margins.top()
            - margins.bottom()
            - separator_height
            - self.layout().spacing()
        )
        if card_height <= 0:
            card_height = max(FORMATION_CARD_MIN_HEIGHT, scaled_px(FORMATION_CARD_MIN_HEIGHT, self))
        card_width = max(1, int(round(card_height * FORMATION_CARD_ASPECT_RATIO)))
        return card_width * 2 + margins.left() + margins.right() + self._cards_layout.spacing()

    def set_half(self, half: int) -> None:
        normalized = 2 if half == 2 else 1
        if normalized == self._half:
            return
        self._half = normalized
        for card in self.visible_cards:
            self._cards_layout.removeWidget(card)
        for card in self.visible_cards:
            self._cards_layout.addWidget(card, 1)
        self.updateGeometry()

    def set_placeholder(self, message: str) -> None:
        self._display = None
        self.team1_card.set_empty("Team 1", message)
        self.team2_card.set_empty("Team 2", message)
        self.setToolTip(message)

    def set_loading(self, titles: tuple[str, str] = ("Team 1", "Team 2")) -> None:
        self._display = None
        self.team1_card.set_loading(titles[0])
        self.team2_card.set_loading(titles[1])
        self.setToolTip("Loading team formations...")

    def set_display(self, display: FormationDisplay) -> None:
        self._display = display
        self.team1_card.set_display(display.teams[0])
        self.team2_card.set_display(display.teams[1])
        tooltip_parts = []
        if display.config_path:
            tooltip_parts.append(f"Formation config: {display.config_path}")
        elif display.message:
            tooltip_parts.append(display.message)
        for team in display.teams:
            if team.image_path:
                tooltip_parts.append(f"{team.title}: {team.image_path}")
            elif team.source == "rendered":
                tooltip_parts.append(f"{team.title}: rendered from config")
            if team.message:
                tooltip_parts.append(f"{team.title}: {team.message}")
        self.setToolTip("\n".join(tooltip_parts))

    def set_error(self, message: str) -> None:
        self._display = None
        self.team1_card.set_empty("Team 1", f"Formation load failed: {message}")
        self.team2_card.set_empty("Team 2", f"Formation load failed: {message}")
        self.setToolTip(f"Formation load failed: {message}")
