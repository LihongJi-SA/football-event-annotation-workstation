from __future__ import annotations

import json
from pathlib import Path

import pytest
from PySide6.QtGui import QColor, QImage

from app.formation import (
    FORMATION_IMAGE_HEIGHT,
    FORMATION_IMAGE_WIDTH,
    GOALKEEPER_COLOR,
    MARKER_HIT_RADIUS,
    MARKER_RADIUS,
    PITCH_LEFT,
    PITCH_RIGHT,
    ROLE_ALIASES,
    ROLE_BAND_WIDTH,
    ROLE_POSITIONS,
    TEAM_BADGE_FONT_SIZE,
    TEAM_BADGE_HEIGHT,
    TEAM_BADGE_LEFT,
    TEAM_BADGE_TOP,
    find_formation_config,
    formation_click_positions,
    formation_positions,
    generated_formation_positions,
    load_formation_display,
    render_formation_image,
)

CONFIG = {
    "team_names": {"1": "Alpha", "2": "Beta"},
    "formation": {
        "1": {
            "30": "GK",
            "28": "LCB",
            "99": "RCB",
            "66": "ST",
            "47": "LM",
            "77": "RM",
        },
        "2": {
            "1": "GK",
            "63": "LB",
            "26": "RB",
            "79": "ST",
        },
    },
    "language": 1,
}


def write_config(path: Path, data: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data if data is not None else CONFIG), encoding="utf-8")
    return path


def write_png(path: Path, color: str, width: int = 120, height: int = 180) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(QColor(color))
    assert image.save(str(path))
    return path


def test_find_formation_config_searches_project_and_ancestor_input(qapp, tmp_path: Path) -> None:
    project_root = tmp_path / "match" / "output"
    project_root.mkdir(parents=True)
    config_path = write_config(tmp_path / "match" / "input" / "config.json")
    found_path, data = find_formation_config(project_root)
    assert found_path == config_path
    assert data["team_names"]["1"] == "Alpha"

    display = load_formation_display(project_root)
    assert display.config_path == str(config_path)
    assert display.message == ""
    assert [team.title for team in display.teams] == ["Alpha", "Beta"]
    assert [team.source for team in display.teams] == ["rendered", "rendered"]
    for team in display.teams:
        assert team.image is not None
        assert team.image.width() == FORMATION_IMAGE_WIDTH
        assert team.image.height() == FORMATION_IMAGE_HEIGHT


def test_load_formation_display_prefers_generated_png_and_falls_back_to_render(
    qapp, tmp_path: Path
) -> None:
    project_root = tmp_path / "project"
    write_config(project_root / "input" / "config.json")
    png_path = write_png(
        project_root / "output" / "report" / "figs" / "formation_team1.png", "#123456"
    )
    display = load_formation_display(project_root)
    first, second = display.teams
    assert first.source == "png"
    assert first.image_path == str(png_path)
    assert first.image is not None
    assert first.image.width() == 120
    assert QColor(first.image.pixel(5, 5)).name() == "#123456"
    assert second.source == "rendered"
    assert second.image_path is None
    assert second.image is not None
    assert second.image.width() == FORMATION_IMAGE_WIDTH


def test_load_formation_display_named_match_stats_image_and_root_config(
    qapp, tmp_path: Path
) -> None:
    project_root = tmp_path / "project"
    write_config(project_root / "config.json")
    named_path = write_png(
        project_root / "output" / "match_stats" / "formation_Beta.png", "#abcdef"
    )
    display = load_formation_display(project_root)
    first, second = display.teams
    assert first.source == "rendered"
    assert second.source == "png"
    assert second.image_path == str(named_path)
    assert second.image is not None
    assert QColor(second.image.pixel(4, 4)).name() == "#abcdef"


def test_load_formation_display_without_config_returns_two_placeholders(
    qapp, tmp_path: Path
) -> None:
    isolated = tmp_path / "isolated" / "project"
    isolated.mkdir(parents=True)
    display = load_formation_display(isolated)
    assert display.config_path is None
    assert display.message == "No formation config found."
    assert len(display.teams) == 2
    for index, team in enumerate(display.teams, start=1):
        assert team.team_id == str(index)
        assert team.title == f"Team {index}"
        assert team.source == "empty"
        assert team.image is None
        assert "No formation configured" in team.message


def test_formation_positions_facing_left_mirrors_laterally_and_keeps_depth(qapp) -> None:
    roles = {"30": "GK", "66": "ST", "47": "LM"}
    right = {item[0]: item for item in formation_positions(roles)}
    left = {item[0]: item for item in formation_positions(roles, facing="left")}
    for player_id, (_, x, y, _) in right.items():
        _, left_x, left_y, _ = left[player_id]
        assert left_x == pytest.approx(PITCH_LEFT + PITCH_RIGHT - x)
        assert left_y == pytest.approx(y)


def test_formation_positions_apply_aliases_band_and_unknown_roles(qapp) -> None:
    single = formation_positions({"66": "ST"})
    assert len(single) == 1
    player_id, x, y, is_keeper = single[0]
    assert player_id == "66"
    assert is_keeper is False
    depth, lateral = ROLE_POSITIONS["CF"]
    assert x == PITCH_LEFT + (lateral / 68.0) * (PITCH_RIGHT - PITCH_LEFT)
    assert y == 856.0 - (depth / 105.0) * (856.0 - 34.0)

    keeper = formation_positions({"30": "GK"})
    assert keeper[0][3] is True

    spread = formation_positions({"1": "RM", "2": "RM", "3": "RM", "4": "unknown"})
    assert [item[0] for item in spread] == ["1", "2", "3"]
    xs = [item[1] for item in spread]
    assert xs[0] < xs[1] < xs[2]
    unit = (ROLE_BAND_WIDTH / 68.0) * (PITCH_RIGHT - PITCH_LEFT)
    assert xs[1] - xs[0] == pytest.approx(unit / 2.0)
    assert xs[2] - xs[1] == pytest.approx(unit / 2.0)


def test_formation_positions_align_fullbacks_with_centre_backs_and_wing_backs(
    qapp,
) -> None:
    lcb = ROLE_POSITIONS["LCB"]
    lwb = ROLE_POSITIONS[ROLE_ALIASES["LWB"]]
    lb = ROLE_POSITIONS["LB"]
    rcb = ROLE_POSITIONS["RCB"]
    rwb = ROLE_POSITIONS[ROLE_ALIASES["RWB"]]
    rb = ROLE_POSITIONS["RB"]
    assert lb[0] == pytest.approx(lcb[0])
    assert rb[0] == pytest.approx(rcb[0])
    assert lb[1] < lcb[1] < rcb[1] < rb[1]
    assert lcb[0] < lwb[0] < 36.0
    assert rcb[0] < rwb[0] < 36.0
    assert lwb[1] < lb[1]
    assert rwb[1] > rb[1]
    for code in ("LDM", "CDM", "RDM"):
        assert ROLE_POSITIONS[code][0] < ROLE_POSITIONS["CM"][0]
        assert ROLE_POSITIONS[code][0] < 52.0


def test_render_formation_image_draws_keeper_and_team_colors(qapp) -> None:
    roles = {"30": "GK", "66": "ST", "28": "LCB"}
    image = render_formation_image("1", "Alpha", roles)
    assert image.width() == FORMATION_IMAGE_WIDTH
    assert image.height() == FORMATION_IMAGE_HEIGHT
    assert QColor(image.pixel(150, 300)).name() in {"#1b8d4f", "#289f5b"}
    positions = {
        player_id: (x, y, is_keeper) for player_id, x, y, is_keeper in formation_positions(roles)
    }
    keeper_x, keeper_y, _ = positions["30"]
    assert (
        QColor(image.pixel(int(round(keeper_x - 18)), int(round(keeper_y)))).name()
        == GOALKEEPER_COLOR
    )
    outer = int(round(MARKER_RADIUS - 4))
    assert (
        QColor(image.pixel(int(round(keeper_x + outer)), int(round(keeper_y)))).name()
        == GOALKEEPER_COLOR
    )
    striker_x, striker_y, _ = positions["66"]
    assert QColor(image.pixel(int(round(striker_x - 18)), int(round(striker_y)))).name() == (
        "#e02020"
    )
    assert QColor(image.pixel(int(round(striker_x + outer)), int(round(striker_y)))).name() == (
        "#e02020"
    )
    assert MARKER_HIT_RADIUS > MARKER_RADIUS


def test_render_formation_image_team_two_is_blue_with_keeper_at_bottom(qapp) -> None:
    roles = {"1": "GK", "79": "ST"}
    image = render_formation_image("2", "Beta", roles)
    positions = {
        player_id: (x, y, is_keeper) for player_id, x, y, is_keeper in formation_positions(roles)
    }
    keeper_x, keeper_y, _ = positions["1"]
    striker_x, striker_y, _ = positions["79"]
    assert keeper_y > striker_y
    assert keeper_y > image.height() * 0.7
    assert (
        QColor(image.pixel(int(round(keeper_x - 18)), int(round(keeper_y)))).name()
        == GOALKEEPER_COLOR
    )
    assert QColor(image.pixel(int(round(striker_x - 18)), int(round(striker_y)))).name() == (
        "#2664ed"
    )


def test_formation_team_name_badge_is_larger_for_rendered_and_generated_images(
    qapp, tmp_path: Path
) -> None:
    roles = {"1": "GK", "79": "ST"}
    image = render_formation_image("1", "Alpha", roles)
    assert TEAM_BADGE_FONT_SIZE > 16
    assert TEAM_BADGE_HEIGHT > 32
    badge_x = int(TEAM_BADGE_LEFT + 4)
    badge_y = int(TEAM_BADGE_TOP + TEAM_BADGE_HEIGHT / 2)
    assert QColor(image.pixel(badge_x, badge_y)).name() == "#ffffff"

    project_root = tmp_path / "generated"
    write_config(project_root / "input" / "config.json", CONFIG)
    generated_path = project_root / "output" / "report" / "figs" / "formation_team1.png"
    generated_path.parent.mkdir(parents=True, exist_ok=True)
    generated = QImage(FORMATION_IMAGE_WIDTH, FORMATION_IMAGE_HEIGHT, QImage.Format.Format_RGB32)
    generated.fill(QColor("#1b8d4f"))
    assert generated.save(str(generated_path))
    display = load_formation_display(project_root)
    team = display.teams[0]
    assert team.source == "png"
    assert team.image is not None
    assert QColor(team.image.pixel(badge_x, badge_y)).name() == "#ffffff"
    assert (
        QColor(team.image.pixel(FORMATION_IMAGE_WIDTH - 4, FORMATION_IMAGE_HEIGHT - 4)).name()
        != "#ffffff"
    )


def test_load_formation_display_uses_team_names_without_lineups(qapp, tmp_path: Path) -> None:
    project_root = tmp_path / "names_only"
    write_config(project_root / "input" / "config.json", {"team_names": {"1": "A", "2": "B"}})
    display = load_formation_display(project_root)
    assert display.config_path is not None
    assert display.message == "Formation config has no team lineups."
    assert [team.title for team in display.teams] == ["A", "B"]
    assert [team.source for team in display.teams] == ["empty", "empty"]


def test_formation_click_positions_match_rendered_and_generated_layouts(
    qapp, tmp_path: Path
) -> None:
    project_root = tmp_path / "click_project"
    config = {
        "team_names": {"1": "Alpha", "2": "Beta"},
        "formation": {
            "1": {"30": "GK", "63": "LB", "26": "RB", "66": "ST"},
            "2": {"1": "GK", "79": "ST"},
        },
    }
    write_config(project_root / "input" / "config.json", config)
    rendered = load_formation_display(project_root)
    rendered_team = rendered.teams[0]
    rendered_positions = {
        player_id: (x, y) for player_id, x, y in formation_click_positions(rendered_team)
    }
    expected_rendered = {
        player_id: (x, y)
        for player_id, x, y, _is_keeper in formation_positions(dict(rendered_team.roles))
    }
    assert rendered_positions == expected_rendered
    assert rendered_positions["63"][1] > generated_formation_positions({"63": "LB"})[0][2]

    write_png(
        project_root / "output" / "report" / "figs" / "formation_team1.png",
        "#123456",
        width=FORMATION_IMAGE_WIDTH,
        height=FORMATION_IMAGE_HEIGHT,
    )
    generated = load_formation_display(project_root)
    generated_team = generated.teams[0]
    assert generated_team.source == "png"
    generated_positions = {
        player_id: (x, y) for player_id, x, y in formation_click_positions(generated_team)
    }
    expected_generated = {
        player_id: (x, y)
        for player_id, x, y, _is_keeper in generated_formation_positions(dict(generated_team.roles))
    }
    assert generated_positions == expected_generated
    assert generated_positions["63"] != rendered_positions["63"]


def test_generated_png_player_markers_are_enlarged_and_clickable(qapp, tmp_path: Path) -> None:
    project_root = tmp_path / "generated_markers"
    write_config(project_root / "input" / "config.json", CONFIG)
    generated_path = project_root / "output" / "report" / "figs" / "formation_team1.png"
    generated_path.parent.mkdir(parents=True, exist_ok=True)
    generated = QImage(FORMATION_IMAGE_WIDTH, FORMATION_IMAGE_HEIGHT, QImage.Format.Format_RGB32)
    generated.fill(QColor("#1b8d4f"))
    assert generated.save(str(generated_path))
    display = load_formation_display(project_root)
    team = display.teams[0]
    assert team.source == "png"
    assert team.image is not None
    positions = {
        player_id: (x, y, is_keeper)
        for player_id, x, y, is_keeper in generated_formation_positions(dict(team.roles))
    }
    outer = int(round(MARKER_RADIUS - 4))
    striker_x, striker_y, _ = positions["66"]
    assert QColor(
        team.image.pixel(int(round(striker_x + outer)), int(round(striker_y)))
    ).name() == ("#e02020")
    keeper_x, keeper_y, _ = positions["30"]
    assert QColor(team.image.pixel(int(round(keeper_x + outer)), int(round(keeper_y)))).name() == (
        GOALKEEPER_COLOR
    )
    click_positions = {player_id: (x, y) for player_id, x, y in formation_click_positions(team)}
    assert click_positions["66"] == pytest.approx((striker_x, striker_y))
