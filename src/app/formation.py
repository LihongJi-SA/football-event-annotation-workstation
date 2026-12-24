from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen

from app.project_config import (
    find_project_config,
    save_project_config,
    team_names_from_config,
)

FORMATION_IMAGE_WIDTH = 598
FORMATION_IMAGE_HEIGHT = 887
PITCH_LEFT = 34.0
PITCH_RIGHT = 564.0
PITCH_TOP = 34.0
PITCH_BOTTOM = 856.0
TEAM_IDS = ("1", "2")
TEAM_COLORS = {"1": "#e02020", "2": "#2664ed"}
DEFAULT_TEAM_COLOR = "#2664ed"
GOALKEEPER_COLOR = "#f49e0d"
STRIPE_DARK = "#1b8d4f"
STRIPE_LIGHT = "#289f5b"
LINE_COLOR = "#f8fafc"
BADGE_TEXT_COLOR = "#1f2937"
TEAM_BADGE_FONT_SIZE = 24
TEAM_BADGE_HEIGHT = 44.0
TEAM_BADGE_MIN_WIDTH = 82.0
TEAM_BADGE_PADDING_X = 14.0
TEAM_BADGE_LEFT = 42.0
TEAM_BADGE_TOP = 42.0
ROLE_BAND_WIDTH = 8.0
MARKER_RADIUS = 29.0
MARKER_HIT_RADIUS = MARKER_RADIUS + 6.0
POSITION_CODES: tuple[str, ...] = (
    "GK",
    "LWB",
    "LB",
    "LCB",
    "CB",
    "RCB",
    "RB",
    "RWB",
    "LM",
    "CM",
    "RM",
    "LAM",
    "CAM",
    "RAM",
    "LDM",
    "CDM",
    "RDM",
    "LW",
    "ST",
    "CF",
    "RW",
    "LCM",
    "RCM",
    "RF",
    "LF",
)
ROLE_CATEGORIES: tuple[str, ...] = ("goalkeeper", "defender", "midfielder", "striker")
POSITION_ROLE_MAP: dict[str, str] = {
    "GK": "goalkeeper",
    "LWB": "defender",
    "LB": "defender",
    "LCB": "defender",
    "CB": "defender",
    "RCB": "defender",
    "RB": "defender",
    "RWB": "defender",
    "LWD": "defender",
    "RWD": "defender",
    "LM": "midfielder",
    "CM": "midfielder",
    "RM": "midfielder",
    "LCM": "midfielder",
    "RCM": "midfielder",
    "LAM": "midfielder",
    "CAM": "midfielder",
    "RAM": "midfielder",
    "LDM": "midfielder",
    "CDM": "midfielder",
    "RDM": "midfielder",
    "DM": "midfielder",
    "AM": "midfielder",
    "LW": "midfielder",
    "RW": "midfielder",
    "ST": "striker",
    "CF": "striker",
    "SF": "striker",
    "LF": "striker",
    "RF": "striker",
    "SS": "striker",
}
ROLE_POSITIONS: dict[str, tuple[float, float]] = {
    "GK": (5.0, 34.0),
    "LB": (18.0, 10.0),
    "RB": (18.0, 58.0),
    "LWD": (30.0, 8.0),
    "RWD": (30.0, 60.0),
    "CB": (18.0, 34.0),
    "LCB": (18.0, 26.0),
    "RCB": (18.0, 42.0),
    "CDM": (42.0, 34.0),
    "LDM": (42.0, 26.0),
    "RDM": (42.0, 42.0),
    "CM": (62.0, 34.0),
    "LCM": (62.0, 24.0),
    "RCM": (62.0, 44.0),
    "LAM": (74.0, 26.0),
    "CAM": (74.0, 34.0),
    "RAM": (74.0, 42.0),
    "LM": (60.0, 10.0),
    "RM": (60.0, 58.0),
    "LW": (86.0, 10.0),
    "RW": (86.0, 58.0),
    "SF": (84.0, 34.0),
    "CF": (93.0, 34.0),
    "LF": (93.0, 24.0),
    "RF": (93.0, 44.0),
}
ROLE_ALIASES = {
    "LWB": "LWD",
    "RWB": "RWD",
    "DM": "CDM",
    "AM": "CAM",
    "SS": "SF",
    "ST": "CF",
}
GENERATED_ROLE_POSITIONS: dict[str, tuple[float, float]] = {
    "GK": (5.0, 34.0),
    "LB": (24.0, 10.0),
    "RB": (24.0, 58.0),
    "LWD": (36.0, 8.0),
    "RWD": (36.0, 60.0),
    "CB": (18.0, 34.0),
    "LCB": (18.0, 26.0),
    "RCB": (18.0, 42.0),
    "CDM": (52.0, 34.0),
    "LDM": (52.0, 26.0),
    "RDM": (52.0, 42.0),
    "CM": (62.0, 34.0),
    "LCM": (62.0, 24.0),
    "RCM": (62.0, 44.0),
    "CAM": (74.0, 34.0),
    "LM": (60.0, 10.0),
    "RM": (60.0, 58.0),
    "LW": (86.0, 10.0),
    "RW": (86.0, 58.0),
    "SF": (84.0, 34.0),
    "CF": (93.0, 34.0),
    "LF": (93.0, 24.0),
    "RF": (93.0, 44.0),
}
GENERATED_ROLE_BANDS: dict[str, float] = {
    "CB": 20.0,
    "CDM": 12.0,
    "CM": 20.0,
    "CAM": 12.0,
    "SF": 8.0,
}
GENERATED_SINGLE_ROLE_BAND = 8.0


def position_role(position: str) -> str:
    cleaned = position.strip().upper()
    code = ROLE_ALIASES.get(cleaned, cleaned)
    return POSITION_ROLE_MAP.get(code, POSITION_ROLE_MAP.get(cleaned, ""))


GENERATED_IMAGE_RELATIVE_PATHS = (
    "output/report/figs/formation_team{team_id}.png",
    "report/figs/formation_team{team_id}.png",
    "figs/formation_team{team_id}.png",
    "output/figs/formation_team{team_id}.png",
    "formation_team{team_id}.png",
)
NAMED_IMAGE_RELATIVE_PATHS = (
    "output/match_stats/formation_{team_name}.png",
    "match_stats/formation_{team_name}.png",
    "output/report/figs/formation_{team_name}.png",
)


@dataclass(frozen=True, slots=True)
class FormationTeamDisplay:
    team_id: str
    title: str
    image: QImage | None
    source: str
    image_path: str | None = None
    message: str = ""
    roles: tuple[tuple[str, str], ...] = ()
    effective_roles: tuple[tuple[str, str], ...] = ()
    language: int = 1


@dataclass(frozen=True, slots=True)
class FormationDisplay:
    project_root: str
    config_path: str | None
    teams: tuple[FormationTeamDisplay, FormationTeamDisplay]
    message: str = ""


@dataclass(frozen=True, slots=True)
class FormationConfigSync:
    changed: bool = False
    config_path: str | None = None
    error: str | None = None
    formations: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = ()


def _app_font(pixel_size: int, *, bold: bool = False) -> QFont:
    font = QFont()
    font.setFamilies(["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial"])
    font.setPixelSize(pixel_size)
    font.setBold(bold)
    return font


def find_formation_config(project_root: str | Path) -> tuple[Path | None, dict]:
    return find_project_config(project_root)


def _team_titles(config: dict) -> dict[str, str]:
    return team_names_from_config(config)


def _team_formations(config: dict) -> dict[str, dict[str, str]]:
    raw = config.get("formation")
    formations: dict[str, dict[str, str]] = {}
    if not isinstance(raw, dict):
        return formations
    for team_id in TEAM_IDS:
        team_raw = raw.get(team_id)
        if not isinstance(team_raw, dict):
            continue
        entries: dict[str, str] = {}
        for player_id, role in team_raw.items():
            if not isinstance(player_id, str) or player_id.startswith("_"):
                continue
            if not isinstance(role, str):
                continue
            cleaned = role.strip().upper()
            if not cleaned:
                continue
            entries[player_id.strip()] = cleaned
        formations[team_id] = entries
    return formations


def find_formation_image(
    project_root: str | Path, team_id: str, team_name: str
) -> tuple[Path | None, QImage | None]:
    root = Path(project_root)
    relative_paths: list[str] = []
    for template in GENERATED_IMAGE_RELATIVE_PATHS:
        relative_paths.append(template.format(team_id=team_id))
    safe_name = team_name.strip()
    if safe_name:
        for template in NAMED_IMAGE_RELATIVE_PATHS:
            relative_paths.append(template.format(team_name=safe_name))
    for relative in relative_paths:
        candidate = root / relative
        if not candidate.is_file():
            continue
        image = QImage(str(candidate))
        if not image.isNull():
            return candidate, image
    return None, None


def _layout_formation_positions(
    roles: dict[str, str],
    role_positions: dict[str, tuple[float, float]],
    role_bands: dict[str, float],
    fallback_band: float,
    *,
    facing: str = "right",
) -> list[tuple[str, float, float, bool]]:
    grouped: dict[str, list[str]] = {}
    order: list[str] = []
    for player_id, raw_role in roles.items():
        role = ROLE_ALIASES.get(raw_role, raw_role)
        if role not in role_positions:
            continue
        if role not in grouped:
            grouped[role] = []
            order.append(role)
        grouped[role].append(player_id)
    positions: list[tuple[str, float, float, bool]] = []
    flip = facing.strip().lower() == "left"
    for role in order:
        depth, lateral = role_positions[role]
        players = grouped[role]
        count = len(players)
        band = role_bands.get(role, fallback_band)
        for index, player_id in enumerate(players):
            if count == 1:
                placed_lateral = lateral
            else:
                placed_lateral = lateral - band / 2.0 + (band * index / (count - 1))
            x = PITCH_LEFT + (placed_lateral / 68.0) * (PITCH_RIGHT - PITCH_LEFT)
            y = PITCH_BOTTOM - (depth / 105.0) * (PITCH_BOTTOM - PITCH_TOP)
            if flip:
                x = PITCH_LEFT + PITCH_RIGHT - x
            positions.append((player_id, x, y, role == "GK"))
    return positions


def formation_positions(
    roles: dict[str, str], *, facing: str = "right"
) -> list[tuple[str, float, float, bool]]:
    return _layout_formation_positions(
        roles,
        ROLE_POSITIONS,
        {},
        ROLE_BAND_WIDTH,
        facing=facing,
    )


def generated_formation_positions(
    roles: dict[str, str], *, facing: str = "right"
) -> list[tuple[str, float, float, bool]]:
    return _layout_formation_positions(
        roles,
        GENERATED_ROLE_POSITIONS,
        GENERATED_ROLE_BANDS,
        GENERATED_SINGLE_ROLE_BAND,
        facing=facing,
    )


def formation_click_positions(
    team: FormationTeamDisplay,
) -> list[tuple[str, float, float]]:
    roles = dict(team.effective_roles or team.roles)
    if not roles or team.image is None or team.image.isNull():
        return []
    if team.source == "png":
        if (
            team.image.width() != FORMATION_IMAGE_WIDTH
            or team.image.height() != FORMATION_IMAGE_HEIGHT
        ):
            return []
        positions = generated_formation_positions(roles)
    else:
        positions = formation_positions(roles)
    return [(player_id, x, y) for player_id, x, y, _is_keeper in positions]


def _draw_team_badge(painter: QPainter, title: str) -> None:
    badge_font = _app_font(TEAM_BADGE_FONT_SIZE, bold=True)
    painter.setFont(badge_font)
    metrics = QFontMetrics(badge_font)
    badge_width = max(
        TEAM_BADGE_MIN_WIDTH,
        metrics.horizontalAdvance(title) + 2.0 * TEAM_BADGE_PADDING_X,
    )
    badge_rect = QRectF(TEAM_BADGE_LEFT, TEAM_BADGE_TOP, badge_width, TEAM_BADGE_HEIGHT)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#ffffff"))
    painter.drawRoundedRect(badge_rect, 8.0, 8.0)
    painter.setPen(QColor(BADGE_TEXT_COLOR))
    painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, title)


def _draw_player_markers(
    painter: QPainter,
    team_id: str,
    positions: Iterable[tuple[str, float, float, bool]],
) -> None:
    team_color = QColor(TEAM_COLORS.get(team_id, DEFAULT_TEAM_COLOR))
    keeper_color = QColor(GOALKEEPER_COLOR)
    outline_pen = QPen(QColor("#ffffff"))
    outline_pen.setWidthF(3.0)
    number_font = _app_font(26, bold=True)
    painter.setFont(number_font)
    for player_id, x, y, is_keeper in positions:
        center = QPointF(x, y)
        painter.setPen(outline_pen)
        painter.setBrush(keeper_color if is_keeper else team_color)
        painter.drawEllipse(center, MARKER_RADIUS, MARKER_RADIUS)
        painter.setPen(QColor("#ffffff"))
        text_rect = QRectF(
            x - MARKER_RADIUS, y - MARKER_RADIUS, MARKER_RADIUS * 2.0, MARKER_RADIUS * 2.0
        )
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, str(player_id))


def _decorate_generated_formation_image(
    image: QImage,
    team_id: str,
    title: str,
    roles: dict[str, str],
) -> QImage:
    if image.width() != FORMATION_IMAGE_WIDTH or image.height() != FORMATION_IMAGE_HEIGHT:
        return image
    result = QImage(
        FORMATION_IMAGE_WIDTH,
        FORMATION_IMAGE_HEIGHT,
        QImage.Format.Format_ARGB32_Premultiplied,
    )
    result.fill(Qt.GlobalColor.transparent)
    painter = QPainter(result)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    painter.drawImage(0, 0, image)
    if roles:
        _draw_player_markers(painter, team_id, generated_formation_positions(roles))
    _draw_team_badge(painter, title)
    painter.end()
    return result


def render_formation_image(
    team_id: str,
    title: str,
    roles: dict[str, str],
    *,
    language: int = 1,
) -> QImage:
    image = QImage(
        FORMATION_IMAGE_WIDTH,
        FORMATION_IMAGE_HEIGHT,
        QImage.Format.Format_ARGB32_Premultiplied,
    )
    image.fill(QColor("#ffffff"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    pitch_rect = QRectF(PITCH_LEFT, PITCH_TOP, PITCH_RIGHT - PITCH_LEFT, PITCH_BOTTOM - PITCH_TOP)
    stripe_count = 10
    stripe_height = pitch_rect.height() / stripe_count
    for stripe in range(stripe_count):
        color = QColor(STRIPE_LIGHT if stripe % 2 == 0 else STRIPE_DARK)
        painter.fillRect(
            QRectF(
                pitch_rect.left(),
                pitch_rect.top() + stripe * stripe_height,
                pitch_rect.width(),
                stripe_height,
            ),
            color,
        )

    line_pen = QPen(QColor(LINE_COLOR))
    line_pen.setWidthF(2.2)
    painter.setPen(line_pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRect(pitch_rect)
    mid_y = (PITCH_TOP + PITCH_BOTTOM) / 2.0
    center_x = (PITCH_LEFT + PITCH_RIGHT) / 2.0
    painter.drawLine(QPointF(PITCH_LEFT, mid_y), QPointF(PITCH_RIGHT, mid_y))
    circle_radius = 72.0
    painter.drawEllipse(QPointF(center_x, mid_y), circle_radius, circle_radius)
    painter.setBrush(QColor(LINE_COLOR))
    painter.drawEllipse(QPointF(center_x, mid_y), 2.8, 2.8)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    penalty_width = 314.0
    penalty_depth = 129.0
    goal_area_width = 143.0
    goal_area_depth = 43.0
    penalty_spot_depth = 86.0
    top_box = QRectF(center_x - penalty_width / 2.0, PITCH_TOP, penalty_width, penalty_depth)
    bottom_box = QRectF(
        center_x - penalty_width / 2.0, PITCH_BOTTOM - penalty_depth, penalty_width, penalty_depth
    )
    painter.drawRect(top_box)
    painter.drawRect(bottom_box)
    painter.drawRect(
        QRectF(center_x - goal_area_width / 2.0, PITCH_TOP, goal_area_width, goal_area_depth)
    )
    painter.drawRect(
        QRectF(
            center_x - goal_area_width / 2.0,
            PITCH_BOTTOM - goal_area_depth,
            goal_area_width,
            goal_area_depth,
        )
    )

    arc_radius = 72.0
    dy = penalty_depth - penalty_spot_depth
    half_span_degrees = math.degrees(math.acos(dy / arc_radius))
    top_span = 2.0 * half_span_degrees
    top_start = 270.0 - half_span_degrees
    top_spot = QPointF(center_x, PITCH_TOP + penalty_spot_depth)
    bottom_spot = QPointF(center_x, PITCH_BOTTOM - penalty_spot_depth)
    painter.drawArc(
        QRectF(
            top_spot.x() - arc_radius,
            top_spot.y() - arc_radius,
            arc_radius * 2.0,
            arc_radius * 2.0,
        ),
        int(round(top_start * 16.0)),
        int(round(top_span * 16.0)),
    )
    painter.drawArc(
        QRectF(
            bottom_spot.x() - arc_radius,
            bottom_spot.y() - arc_radius,
            arc_radius * 2.0,
            arc_radius * 2.0,
        ),
        int(round((90.0 - half_span_degrees) * 16.0)),
        int(round(top_span * 16.0)),
    )
    painter.setBrush(QColor(LINE_COLOR))
    painter.drawEllipse(top_spot, 2.6, 2.6)
    painter.drawEllipse(bottom_spot, 2.6, 2.6)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    corner_radius = 10.0
    painter.drawArc(
        QRectF(
            PITCH_LEFT - corner_radius,
            PITCH_TOP - corner_radius,
            corner_radius * 2.0,
            corner_radius * 2.0,
        ),
        270 * 16,
        90 * 16,
    )
    painter.drawArc(
        QRectF(
            PITCH_RIGHT - corner_radius,
            PITCH_TOP - corner_radius,
            corner_radius * 2.0,
            corner_radius * 2.0,
        ),
        180 * 16,
        90 * 16,
    )
    painter.drawArc(
        QRectF(
            PITCH_LEFT - corner_radius,
            PITCH_BOTTOM - corner_radius,
            corner_radius * 2.0,
            corner_radius * 2.0,
        ),
        0,
        90 * 16,
    )
    painter.drawArc(
        QRectF(
            PITCH_RIGHT - corner_radius,
            PITCH_BOTTOM - corner_radius,
            corner_radius * 2.0,
            corner_radius * 2.0,
        ),
        90 * 16,
        90 * 16,
    )

    _draw_team_badge(painter, title)

    attack_text = "进攻 ↑" if language == 1 else "Attack ↑"
    attack_rect = QRectF(PITCH_RIGHT - 128.0, PITCH_BOTTOM - 36.0, 118.0, 20.0)
    attack_alignment = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    attack_font = _app_font(13)
    painter.setFont(attack_font)
    attack_color = QColor("#ffffff")
    attack_color.setAlpha(225)
    painter.setPen(attack_color)
    painter.drawText(attack_rect, attack_alignment, attack_text)

    _draw_player_markers(painter, team_id, formation_positions(roles))
    painter.end()
    return image


def _substitution_selection(events: Iterable[Any]) -> list[tuple[int, int, int, str, str, str]]:
    selected: list[tuple[int, int, int, str, str, str]] = []
    for event in events:
        if getattr(event, "event_type", None) != "substitution":
            continue
        event_half = getattr(event, "half", None)
        event_time = getattr(event, "match_time_ms", None)
        team = getattr(event, "team", None)
        player_out = getattr(event, "from_player", None)
        player_in = getattr(event, "to_player", None)
        if event_half not in (1, 2) or team not in (1, 2):
            continue
        if event_time is None or player_out is None or player_in is None:
            continue
        event_id = getattr(event, "id", None)
        selected.append(
            (
                event_half,
                int(event_time),
                int(event_id) if isinstance(event_id, int) else 0,
                str(team),
                str(player_out),
                str(player_in),
            )
        )
    selected.sort(key=lambda item: (item[0], item[1], item[2]))
    return selected


def _group_substitution_swaps(
    selected: Iterable[tuple[int, int, int, str, str, str]],
) -> dict[str, list[tuple[str, str]]]:
    swaps: dict[str, list[tuple[str, str]]] = {}
    for _half, _time, _id, team, player_out, player_in in selected:
        swaps.setdefault(team, []).append((player_out, player_in))
    return swaps


def _all_substitution_swaps(events: Iterable[Any]) -> dict[str, list[tuple[str, str]]]:
    return _group_substitution_swaps(_substitution_selection(events))


def substitution_swaps(
    events: Iterable[Any], half: int, match_time_ms: int
) -> dict[str, list[tuple[str, str]]]:
    selected = [
        item
        for item in _substitution_selection(events)
        if item[0] < half or (item[0] == half and item[1] <= match_time_ms)
    ]
    return _group_substitution_swaps(selected)


def apply_substitution_swaps(
    roles: dict[str, str], swaps: Iterable[tuple[str, str]]
) -> tuple[dict[str, str], bool]:
    current = dict(roles)
    changed = False
    for player_out, player_in in swaps:
        if player_out == player_in or player_out not in current:
            continue
        updated: dict[str, str] = {}
        for player_id, role in current.items():
            if player_id == player_out:
                updated[player_in] = role
            elif player_id == player_in:
                continue
            else:
                updated[player_id] = role
        if list(updated.keys()) != list(current.keys()) or updated != current:
            current = updated
            changed = True
    return current, changed


def revert_substitution_swaps(
    roles: dict[str, str], swaps: Iterable[tuple[str, str]]
) -> dict[str, str]:
    inverse = [(player_in, player_out) for player_out, player_in in reversed(list(swaps))]
    reverted, _changed = apply_substitution_swaps(roles, inverse)
    return reverted


def display_with_substitutions(
    display: FormationDisplay,
    events: Iterable[Any],
    half: int,
    match_time_ms: int,
) -> FormationDisplay:
    events = tuple(events)
    active_swaps = substitution_swaps(events, half, match_time_ms)
    all_swaps = _all_substitution_swaps(events)
    if not all_swaps:
        return display
    teams: list[FormationTeamDisplay] = []
    replaced = False
    for team in display.teams:
        base_roles = dict(team.roles)
        if not base_roles:
            teams.append(team)
            continue
        team_all_swaps = all_swaps.get(team.team_id, [])
        team_swaps = active_swaps.get(team.team_id, [])
        baseline_roles = revert_substitution_swaps(base_roles, team_all_swaps)
        updated_roles, _changed = apply_substitution_swaps(baseline_roles, team_swaps)
        if updated_roles == base_roles:
            teams.append(team)
            continue
        rendered = render_formation_image(
            team.team_id,
            team.title,
            updated_roles,
            language=team.language,
        )
        message = ""
        if team_swaps:
            swaps_text = ", ".join(f"{old} → {new}" for old, new in team_swaps)
            message = f"Substitutions: {swaps_text}"
        teams.append(
            FormationTeamDisplay(
                team_id=team.team_id,
                title=team.title,
                image=rendered,
                source="rendered",
                image_path=None,
                message=message,
                roles=team.roles,
                effective_roles=tuple(updated_roles.items()),
                language=team.language,
            )
        )
        replaced = True
    if not replaced:
        return display
    first, second = teams
    return FormationDisplay(
        project_root=display.project_root,
        config_path=display.config_path,
        teams=(first, second),
        message=display.message,
    )


def sync_formation_config_with_substitutions(
    project_root: str | Path,
    old_events: Iterable[Any],
    new_events: Iterable[Any],
) -> FormationConfigSync:
    old_swaps = _all_substitution_swaps(old_events)
    new_swaps = _all_substitution_swaps(new_events)
    if old_swaps == new_swaps:
        return FormationConfigSync(False)
    config_path, config = find_project_config(project_root)
    if config_path is None:
        return FormationConfigSync(False)
    formations = _team_formations(config)
    if not formations:
        return FormationConfigSync(False, str(config_path))
    formation_section = config.get("formation")
    if not isinstance(formation_section, dict):
        return FormationConfigSync(False, str(config_path))
    changed = False
    for team_id, current_roles in formations.items():
        baseline_roles = revert_substitution_swaps(current_roles, old_swaps.get(team_id, ()))
        desired_roles, _applied = apply_substitution_swaps(
            baseline_roles, new_swaps.get(team_id, ())
        )
        if desired_roles == current_roles:
            continue
        existing_team = formation_section.get(team_id)
        updated_team: dict[str, Any] = {}
        if isinstance(existing_team, dict):
            for key, value in existing_team.items():
                if isinstance(key, str) and key.startswith("_"):
                    updated_team[key] = value
        updated_team.update(desired_roles)
        formation_section[team_id] = updated_team
        changed = True
    if changed:
        config["formation"] = formation_section
        save_project_config(config_path, config)
    final_formations = _team_formations(config)
    payload = tuple((team_id, tuple(roles.items())) for team_id, roles in final_formations.items())
    return FormationConfigSync(changed, str(config_path), None, payload)


def load_formation_display(project_root: str | Path) -> FormationDisplay:
    root = Path(project_root)
    config_path, config = find_formation_config(root)
    titles = _team_titles(config)
    formations = _team_formations(config)
    language_value = config.get("language")
    language = (
        language_value
        if isinstance(language_value, int) and not isinstance(language_value, bool)
        else 1
    )
    teams: list[FormationTeamDisplay] = []
    for team_id in TEAM_IDS:
        title = titles[team_id]
        roles = formations.get(team_id)
        image_path, generated_image = find_formation_image(root, team_id, title)
        if generated_image is not None:
            generated_image = _decorate_generated_formation_image(
                generated_image, team_id, title, roles or {}
            )
            teams.append(
                FormationTeamDisplay(
                    team_id=team_id,
                    title=title,
                    image=generated_image,
                    source="png",
                    image_path=str(image_path) if image_path is not None else None,
                    roles=tuple(roles.items()) if roles else (),
                    language=language,
                )
            )
            continue
        if roles:
            rendered = render_formation_image(team_id, title, roles, language=language)
            teams.append(
                FormationTeamDisplay(
                    team_id=team_id,
                    title=title,
                    image=rendered,
                    source="rendered",
                    roles=tuple(roles.items()),
                    language=language,
                )
            )
            continue
        teams.append(
            FormationTeamDisplay(
                team_id=team_id,
                title=title,
                image=None,
                source="empty",
                message=f"No formation configured for {title}",
                language=language,
            )
        )
    message = ""
    if config_path is None:
        message = "No formation config found."
    elif not formations:
        message = "Formation config has no team lineups."
    first, second = teams
    return FormationDisplay(
        project_root=str(root),
        config_path=str(config_path) if config_path is not None else None,
        teams=(first, second),
        message=message,
    )
