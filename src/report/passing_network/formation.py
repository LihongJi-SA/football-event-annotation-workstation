"""Draw each team's formation from the lineup configured in ``input/config.json``.

Examples (``--root`` is the match folder; it is normally supplied by
``scripts/generate_passing_network.py``)::

    python formation.py --root /path/to/match
    python formation.py --root /path/to/match --team 1
    python formation.py --root /path/to/match --out-dir output/match_stats

The ``formation`` section of ``input/config.json`` holds one lineup per team,
mapping every player number to the role he plays that match::

    "formation": {
      "1": {"1": "GK", "35": "LWB", "11": "CB", "98": "CB", "55": "RWB",
            "16": "LDM", "61": "RDM", "10": "CAM", "88": "LW", "18": "CF",
            "37": "RW"},
      "2": {"1": "GK", "3": "LB", ...}
    }

The lineup is written per match, so a different formation, or the same
formation with different numbers, is just a different block in that file.

Every role has a nominal band on the 105 x 68 m pitch. Players sharing a role
are spread evenly across the band from one edge to the other, in config order,
the first listed nearest the top touchline; a lone player sits at the band's
centre. Coordinates attack to the right, ``y = 0`` is the top touchline and
the top of the figure is the team's left flank::

    Role  Nominal band (x, y)
    GK    (5, 34)
    LB    (24, 10)              RB  (24, 58)
    LWD   (36, 8)               RWD (36, 60)   wing-backs
    CB    (18, 24 - 44)         LCB (18, 26)  RCB (18, 42)
    CDM   (52, 28 - 40)         LDM (52, 26)  RDM (52, 42)
    CM    (62, 24 - 44)         LCM (62, 24)  RCM (62, 44)
    CAM   (74, 28 - 40)
    LM    (60, 10)              RM  (60, 58)
    LW    (86, 10)              RW  (86, 58)
    SF    (84, 30 - 38)         CF  (93, 34)
    LF    (93, 24)              RF  (93, 44)

Role names are case-insensitive. ``LWB``/``RWB`` are accepted for the
wing-backs, ``DM`` for CDM, ``AM`` for CAM and ``SS``/``ST`` for SF/CF.

Each team's figure is written to ``<out-dir>/formation_<team>.png`` in the
white-pitch style, portrait by default so it suits the report: a white pitch
with dark grey markings, one circle per player with the number
inside in white, the team name in a white rounded box at the top left and an
``ATTACK ^`` caption on the bottom touchline. The attacking goal is at the
top, so every team reads as attacking upward. The formation shape
(``"4-3-3"``) is not drawn, only the lineup itself. Team 1 wears red, team 2
blue and the goalkeeper orange.

With ``--facing auto`` (the default) both teams attack upward in the portrait
layout. ``--facing right``/``left`` forces a direction for every team;
``--horizontal`` restores the old landscape picture, where team 1 attacks to
the right and team 2 is rotated 180 degrees to attack left, so the two face
each other. ``<team>`` is the display name from the ``team_names`` section
(``team<id>`` when it has none) and ``--out-dir`` defaults to
``<root>/output/match_stats``. Teams are drawn in the order the ``formation``
section lists them; a team with an empty lineup is skipped, and a run with no
lineup at all prints a hint and writes nothing.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import workspace  # noqa: E402 - shared workspace resolver

# Read --root (FOOTBALL_ROOT / templates/config.json) before config is imported, so
# the config file is loaded from the match workspace.
workspace.set_root_from_argv()

from config import (
    CONFIG_PATH,
    load_section,
    report_focus_teams,
    team_label,
    team_slug,
)
from visualization import draw_formation

# Outfield circle colour per team: team 1 red, team 2 blue, anything else
# blue. The goalkeeper keeps the reference orange on both sides.
TEAM_COLORS = {"1": "#e02020", "2": "#2664ed"}
DEFAULT_TEAM_COLOR = "#2664ed"


# role -> (x, y centre, band width). Players sharing a role are spread evenly
# across the band from edge to edge; a lone player sits at its centre.
ROLES = {
    "GK": (5.0, 34.0, 0.0),
    "LB": (24.0, 10.0, 0.0),
    "RB": (24.0, 58.0, 0.0),
    "LWD": (36.0, 8.0, 0.0),
    "RWD": (36.0, 60.0, 0.0),
    "CB": (18.0, 34.0, 20.0),
    "LCB": (18.0, 26.0, 0.0),
    "RCB": (18.0, 42.0, 0.0),
    "CDM": (52.0, 34.0, 12.0),
    "LDM": (52.0, 26.0, 0.0),
    "RDM": (52.0, 42.0, 0.0),
    "CM": (62.0, 34.0, 20.0),
    "LCM": (62.0, 24.0, 0.0),
    "RCM": (62.0, 44.0, 0.0),
    "CAM": (74.0, 34.0, 12.0),
    "LAM": (74.0, 26.0, 0.0),
    "RAM": (74.0, 42.0, 0.0),
    "LM": (60.0, 10.0, 0.0),
    "RM": (60.0, 58.0, 0.0),
    "LW": (86.0, 10.0, 0.0),
    "RW": (86.0, 58.0, 0.0),
    "SF": (84.0, 34.0, 8.0),
    "CF": (93.0, 34.0, 0.0),
    "LF": (93.0, 24.0, 0.0),
    "RF": (93.0, 44.0, 0.0),
}

# Accepted spellings that are not the canonical code.
ALIASES = {
    "LWB": "LWD",
    "RWB": "RWD",
    "DM": "CDM",
    "AM": "CAM",
    "SS": "SF",
    "ST": "CF",
}

# A role that normally has one player (GK, LB, CF, ...) gets this band when
# several players are listed for it, so the extras spread out instead of
# being drawn on top of each other.
SINGLE_ROLE_BAND = 8.0

# The formation label counts the lines in this order, so a lineup of 4
# defenders, 1 holding midfielder, 4 midfielders and 1 striker reads
# "4-1-4-1"; an empty line is dropped from the label.
LINES = (
    ("LB", "RB", "LWD", "RWD", "CB", "LCB", "RCB"),
    ("CDM", "LDM", "RDM"),
    ("CM", "CAM", "LCM", "RCM", "LM", "RM", "LAM", "RAM"),
    ("LW", "RW", "SF", "CF", "LF", "RF"),
)

Position = Tuple[str, float, float, str]


def canonical_role(role: str) -> str:
    """The role code a config value names, or ``ValueError`` when unknown."""
    key = role.strip().upper().replace(" ", "")
    key = ALIASES.get(key, key)
    if key not in ROLES:
        raise ValueError(
            f"unknown role {role!r}; use one of {', '.join(ROLES)} "
            f"(or an alias: {', '.join(ALIASES)})"
        )
    return key


def role_positions(role: str, players: Sequence[str]) -> List[Position]:
    """Place the players of one role across its band, first listed at the top."""
    x, y_centre, band = ROLES[role]
    if len(players) == 1:
        return [(players[0], x, y_centre, role)]
    if band <= 0.0:
        band = SINGLE_ROLE_BAND
    step = band / (len(players) - 1)
    return [
        (player, x, y_centre - band / 2.0 + step * index, role)
        for index, player in enumerate(players)
    ]


def lineup_positions(lineup: Dict[str, str]) -> List[Position]:
    """Place every player of one team's lineup on the pitch."""
    groups: Dict[str, List[str]] = {}
    for player, role in lineup.items():
        if not isinstance(role, str) or not role.strip():
            raise ValueError(
                f"player {player!r} needs a role string, got {role!r}"
            )
        groups.setdefault(canonical_role(role), []).append(str(player))

    positions: List[Position] = []
    for role, players in groups.items():
        positions.extend(role_positions(role, players))
    return positions


def formation_name(lineup: Dict[str, str]) -> str:
    """The lineup's shape as a ``"4-3-3"`` label, one number per line.

    The lines are defenders, holding midfielders (CDM alone), the rest of the
    midfield and the forwards; a line nobody plays in is left out, so a 4-1-4-1
    reads ``"4-1-4-1"`` and a 4-3-3 without a CDM reads ``"4-3-3"``.
    """
    roles = [canonical_role(role) for role in lineup.values()]
    counts = [sum(1 for role in roles if role in line) for line in LINES]
    return "-".join(str(count) for count in counts if count)


def _role_text(value) -> str:
    """Extract a role string from a plain value or an app config role entry."""
    if isinstance(value, dict):
        value = value.get("role")
    if isinstance(value, str):
        return value.strip()
    return ""


def load_lineups(path: Path) -> Dict[str, Dict[str, str]]:
    """The ``formation`` section: team id -> {player: role}, hints dropped."""
    section = load_section(path, "formation")
    lineups: Dict[str, Dict[str, str]] = {}
    for team_id, lineup in section.items():
        if str(team_id).startswith("_"):
            continue
        if isinstance(lineup, list) and not lineup:
            lineups[str(team_id).strip()] = {}
            continue
        if not isinstance(lineup, dict):
            raise ValueError(
                f"formation config: team {team_id!r} must map players to roles"
            )
        normalized: Dict[str, str] = {}
        for player, role in lineup.items():
            if str(player).startswith("_"):
                continue
            role_text = _role_text(role)
            if role_text:
                normalized[str(player)] = role_text
        lineups[str(team_id).strip()] = normalized
    return lineups


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Match workspace holding input/ and output/ (or set FOOTBALL_ROOT / templates/config.json).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Shared config file (default: <root>/input/config.json).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Folder for the figures (default: <root>/output/match_stats).",
    )
    parser.add_argument(
        "--team",
        action="append",
        default=None,
        help="Team id to draw; repeatable (default: every configured team).",
    )
    parser.add_argument(
        "--facing",
        choices=("auto", "right", "left"),
        default="auto",
        help="Direction a team attacks in pitch space: auto attacks upward "
        "in the portrait layout (team 1 right / team 2 left with "
        "--horizontal); right/left force one direction for every team "
        "(default: auto).",
    )
    parser.add_argument(
        "--horizontal",
        action="store_true",
        help="Draw the old landscape pitch (team 1 right, team 2 left) "
        "instead of the portrait layout.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output resolution (default: 300).",
    )
    parser.add_argument(
        "--figsize",
        type=float,
        nargs=2,
        default=None,
        metavar=("WIDTH", "HEIGHT"),
        help="Figure size in inches (default: 7.6 11.4 portrait, "
        "11.4 7.6 with --horizontal).",
    )
    args = parser.parse_args()
    if args.root is not None:
        workspace.set_root(args.root)

    config_path = (
        args.config.expanduser().resolve()
        if args.config is not None
        else workspace.config_path()
    )
    out_dir = (
        args.out_dir.expanduser().resolve()
        if args.out_dir is not None
        else workspace.path("output", "match_stats")
    )
    vertical = not args.horizontal
    figsize = (
        tuple(args.figsize)
        if args.figsize is not None
        else ((7.6, 11.4) if vertical else (11.4, 7.6))
    )
    try:
        lineups = load_lineups(config_path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    if args.team:
        teams = [str(team_id) for team_id in args.team]
        missing = [team_id for team_id in teams if team_id not in lineups]
        if missing:
            raise SystemExit(
                f"No lineup configured for team(s) {', '.join(missing)} "
                f"in {config_path}."
            )
    else:
        focus = {str(team).strip() for team in report_focus_teams()}
        teams = [team_id for team_id in lineups if not focus or team_id in focus]
        if not teams:
            teams = list(lineups)

    drawn = 0
    for team_id in teams:
        lineup = lineups[team_id]
        if not lineup:
            print(f"{team_label(team_id)}: no lineup configured, skipped.")
            continue
        try:
            positions = lineup_positions(lineup)
            shape = formation_name(lineup)
        except ValueError as exc:
            raise SystemExit(
                f"formation config: team {team_id!r}: {exc}"
            ) from None
        path = out_dir / f"formation_{team_slug(team_id)}.png"
        if args.facing == "auto":
            # Portrait: every team attacks up. Landscape: the teams face
            # each other, team 1 right and team 2 left.
            facing = "right" if vertical or str(team_id) != "2" else "left"
        else:
            facing = args.facing
        draw_formation(
            positions,
            path,
            {
                "figsize": figsize,
                "dpi": args.dpi,
                "formation_dot_color": TEAM_COLORS.get(
                    str(team_id), DEFAULT_TEAM_COLOR
                ),
            },
            title=team_label(team_id),
            facing=facing,
            vertical=vertical,
        )
        drawn += 1
        orientation = "portrait" if vertical else "landscape"
        print(
            f"{team_label(team_id)}: {len(positions)} players, {shape}, "
            f"{orientation}, attacking {facing} -> {path}"
        )

    if drawn == 0:
        print(
            f"No lineup configured in {config_path}; nothing to draw. "
            'Fill the "formation" section, e.g. '
            '"1": {"1": "GK", "35": "LB", "11": "CB", "37": "RB", ...}.'
        )


if __name__ == "__main__":
    main()
