"""Extra match-analysis figures: shots, progression and player positions.

Examples (run from ``src/passing_network/``)::

    python match_analysis.py --root /path/to/match
    python match_analysis.py --root /path/to/match --csv /path/to/match/output/match-with-xg.csv
    python match_analysis.py --root /path/to/match --surface /tmp/xthreat_surface.csv

All coordinates are the adapter's attack-right frame (0-100 on both axes, both
teams attacking toward x = 100).  For every team the script draws:

* ``shots_<team>.png`` and ``goal_shots_<team>.png`` - non-goal and goal
  shot positions coloured blue (low xG) to red (high xG) with a right-hand
  colourbar, overlaid with each shot's attacking path (the last five
  preceding same-team passes/crosses as solid arrows and dribbles as dashed
  arrows, connected end-to-end and coloured per attack sequence, with any
  gap linked to the shot point; shots without a preceding path use a star
  marker for second-ball / follow-up attempts); the legend sits outside the
  pitch;
* ``progression_zones3_<team>.png`` - pass + dribble endpoints past halfway,
  in the three width-wise thirds (left / middle / right, split parallel to
  the long touchlines), with count and percentage and a bold attack-direction
  arrow above the pitch;
* ``progression_zones9_<team>.png`` - endpoints in the 3 x 3 grid, with
  percentages and the same bold attack-direction arrow;
* ``progression_linebreaks{4,3,2}_<team>.png`` - three independent horizontal
  white pitches for 4 / 3 / 2 lines: N dashed lines divide the pitch into
  N + 1 equal zones. Only forward actions (left to right) whose start and end
  lie in different zones count, credited to the endpoint's zone; the own-goal
  zone is excluded. Each figure shows pass counts (upper box) and dribble
  counts (lower box) and a prominent attack-direction arrow;
* ``progression_all_<team>.png`` - every pass (light blue to dark blue for
  low to high xT) and dribble (orange to red) as an arrow, with opacity by xT
  gain and position;
* ``progression_high_xt_starts_<team>.png`` - Gaussian start-point heatmap of
  passes and dribbles whose positive xT gain is in the team's top 25% (75th
  percentile or above; white pitch with a softened rainbow wash, white start
  dots with dark edge, larger dark-red dots for the top 10% high-xT starts,
  one shared colour scale across both teams);
* ``player_importance_<team>.png`` - outgoing passers placed at their average
  pass origin, sized and shaded by eigenvector centrality, no edges;
* ``player_xt_<team>.png`` - players with positive xT out, placed at the
  average of their average pass origin and average dribble start, sized and
  shaded by xT out relative to the team's top accumulator.

All match-analysis figures use white pitches with dark markings; the shot and
progression figures have no in-figure titles. The xT surface figure
(``xT_<team>.png``) is drawn by ``build_xthreat.py`` on the same white pitch.

The match-level figures go to ``--out-dir`` (default
``<root>/output/match_stats``).  Player figures read the per-team
``eigenvector_importance_pass_<team>.csv`` and ``xt_accumulation_<team>.csv``
from ``--artifacts`` (default ``<root>/output/passing_network``), computing
them directly when those files are absent.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import workspace  # noqa: E402 - shared workspace resolver

workspace.set_root_from_argv()

import numpy as np  # noqa: E402

from build_xthreat import fit_surface  # noqa: E402
from config import EPOCHS, PitchMeta, report_focus_teams, team_label, team_slug  # noqa: E402
from csv_adapter import (  # noqa: E402
    _event_name,
    _half,
    _normalize,
    _player_from,
    _player_to,
    _raw_coordinate,
    _team,
    _time,
    _to_float,
    _valid_player_id,
    find_event_csv,
    infer_attack_directions,
    load_event_data,
    load_xthreat_events,
    read_event_rows,
)
from data_type import PlayerCoordinate  # noqa: E402
from i18n import tr  # noqa: E402
from visualization import (  # noqa: E402
    DEFAULT_NODE_COLORS,
    PITCH_LENGTH,
    PITCH_WIDTH,
    _draw_pitch_background,
    _draw_pitch_markings,
    _normalized_to_metres,
    draw_pass_heatmap,
    pass_density_peak,
)
from xthreat import get_tile_id  # noqa: E402

Point = Tuple[float, float]

WHITE_PITCH = ("#ffffff", "#ffffff")
WHITE_PITCH_LINE = "#4b5563"
PASS_COLOR = "#1f5fa8"
PASS_LOW = "#9ecae1"
PASS_HIGH = "#0044ff"
DRIBBLE_COLOR = "#e07b00"
DRIBBLE_LOW = "#fdae61"
DRIBBLE_HIGH = "#ff1a1a"
SHOT_CMAP_STOPS = ("#0000ff", "#ff0000")
SHOT_SEQUENCE_COLORS = (
    "#1f77b4",
    "#d95f02",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#bcbd22",
    "#393b79",
    "#637939",
    "#8c6d31",
    "#843c39",
    "#7b4173",
    "#3182bd",
    "#e6550d",
    "#31a354",
    "#756bb1",
    "#636363",
    "#ad494a",
)
ZONE_CMAP_STOPS = ("#2166ac", "#f7f7f7", "#b2182b")
SHOT_MARKER_SIZE = 90.0
PENALTY_RIGHT_X = 100.0 - 16.5 / 105.0 * 100.0
PENALTY_LOW_Y = (34.0 - 40.32 / 2.0) / 68.0 * 100.0
PENALTY_HIGH_Y = 100.0 - PENALTY_LOW_Y
ATTACK_THIRD_X = 200.0 / 3.0
ASSIST_MAX_DISTANCE = 8.0
ATTACK_PATH_MAX_EVENTS = 5
SHOT_PATH_JOIN_TOLERANCE = 0.5
HEATMAP_SIGMA = 4.0
HEATMAP_XT_QUANTILE = 0.75
HEATMAP_HIGHLIGHT_QUANTILE = 0.90
HEATMAP_NODE_SIZE = 46.0
HEATMAP_HIGHLIGHT_NODE_SIZE = 64.0
HEATMAP_HIGHLIGHT_COLOR = "#7f1d1d"


@dataclass
class Action:
    kind: str  # "pass" or "dribble"
    team: str
    half: str
    time: float
    player: str
    start: Point  # normalized, attack-right
    end: Point
    raw_end: Tuple[float, float]


@dataclass
class Shot:
    team: str
    half: str
    time: float
    player: str
    pos: Point
    raw_pos: Tuple[float, float]
    xg: float
    scored: bool = False
    assist: Optional[Action] = None
    path: List[Action] = field(default_factory=list)


@dataclass
class AnalysisData:
    teams: List[str]
    actions: List[Action]
    shots: List[Shot]


def _parse_events(csv_path: Path) -> AnalysisData:
    rows = list(read_event_rows(csv_path))
    directions = infer_attack_directions(rows)
    teams_seen: List[str] = []
    actions: List[Action] = []
    shots: List[Shot] = []
    chain_actions: List[Action] = []
    chain_team: Optional[str] = None
    chain_half: Optional[str] = None

    for row in rows:
        event = _event_name(row)
        if event not in ("pass", "dribble", "cross", "shot"):
            if event == "substitution":
                continue
            other_team = _team(row)
            if other_team and chain_team and other_team != chain_team:
                chain_actions = []
                chain_team = None
                chain_half = None
            continue
        half, team = _half(row), _team(row)
        player = _player_from(row)
        origin = _raw_coordinate(row, "from_x", "from_y")
        time = _time(row)
        if (
            not half
            or not team
            or not _valid_player_id(player)
            or origin is None
            or time is None
        ):
            chain_actions = []
            chain_team = None
            chain_half = None
            continue
        if team not in teams_seen:
            teams_seen.append(team)
        direction = directions.get((half, team), "right")
        origin_norm = _normalize(origin, direction)

        if event == "shot":
            xg = _to_float(row.get("xg"))
            score_flag = _to_float(row.get("score"))
            shot = Shot(
                team=team,
                half=half,
                time=time,
                player=player,
                pos=origin_norm,
                raw_pos=origin,
                xg=max(0.0, xg) if xg is not None else 0.0,
                scored=score_flag is not None and score_flag > 0.5,
            )
            if chain_actions and chain_team == team and chain_half == half:
                shot.path = list(chain_actions[-ATTACK_PATH_MAX_EVENTS:])
                last_action = chain_actions[-1]
                if (
                    math.hypot(
                        last_action.raw_end[0] - origin[0],
                        last_action.raw_end[1] - origin[1],
                    )
                    <= ASSIST_MAX_DISTANCE
                ):
                    shot.assist = last_action
            shots.append(shot)
            chain_actions = []
            chain_team = None
            chain_half = None
            continue

        destination = _raw_coordinate(row, "to_x", "to_y")
        if destination is None:
            if team != chain_team or half != chain_half:
                chain_actions = []
                chain_team = None
                chain_half = None
            continue
        destination_norm = _normalize(destination, direction)
        action = Action(
            kind="pass" if event == "cross" else event,
            team=team,
            half=half,
            time=time,
            player=player,
            start=origin_norm,
            end=destination_norm,
            raw_end=destination,
        )
        if event == "dribble" or event == "cross" or (
            event == "pass" and _valid_player_id(_player_to(row))
        ):
            actions.append(action)
        if team != chain_team or half != chain_half:
            chain_actions = []
            chain_team = team
            chain_half = half
        chain_actions.append(action)

    # Keep the configured team order when the adapter knows it, appending any
    # extra raw teams afterwards.
    try:
        adapter_teams = list(load_event_data(csv_path).team_ids)
    except Exception:
        adapter_teams = []
    teams = [team for team in adapter_teams if team in teams_seen]
    teams.extend(team for team in teams_seen if team not in teams)
    return AnalysisData(teams=teams, actions=actions, shots=shots)


_PARSE_CACHE: Dict[Tuple[str, int, int], AnalysisData] = {}


def _cached_parse_events(csv_path: Path) -> AnalysisData:
    path = Path(csv_path)
    try:
        stat = path.stat()
        key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return _parse_events(path)
    cached = _PARSE_CACHE.get(key)
    if cached is None:
        cached = _parse_events(path)
        _PARSE_CACHE.clear()
        _PARSE_CACHE[key] = cached
    return cached


def shot_area_stats(
    csv_path: Path, scored: Optional[bool] = None
) -> Dict[str, Dict[str, float]]:
    """Shots inside / outside the penalty area per team, with percentages."""
    data = _cached_parse_events(csv_path)
    stats: Dict[str, Dict[str, float]] = {}
    for team in data.teams:
        team_shots = [
            shot
            for shot in data.shots
            if shot.team == team and (scored is None or shot.scored == scored)
        ]
        inside = 0
        for shot in team_shots:
            x, y = shot.pos
            if (
                x >= PENALTY_RIGHT_X
                and PENALTY_LOW_Y <= y <= PENALTY_HIGH_Y
            ):
                inside += 1
        total = len(team_shots)
        outside = total - inside
        stats[team] = {
            "total": total,
            "inside": inside,
            "outside": outside,
            "inside_pct": (inside / total * 100.0) if total else 0.0,
            "outside_pct": (outside / total * 100.0) if total else 0.0,
        }
    return stats


def _setup_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        from matplotlib.lines import Line2D
        from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "matplotlib is required for match_analysis.py"
        ) from exc
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False
    return plt, Normalize, LinearSegmentedColormap, Line2D, FancyArrowPatch, Arc, Circle, Rectangle


def _pitch_figure(
    plt,
    Arc,
    Circle,
    Rectangle,
    vertical: bool,
    figsize,
):
    fig, ax = plt.subplots(figsize=figsize)
    _draw_pitch_background(ax, Rectangle, colors=WHITE_PITCH, vertical=vertical)
    _draw_pitch_markings(
        ax,
        Rectangle,
        Circle,
        Arc,
        zorder=2.0,
        color=WHITE_PITCH_LINE,
        vertical=vertical,
    )
    if vertical:
        ax.set_xlim(-5.0, PITCH_WIDTH + 5.0)
        ax.set_ylim(PITCH_LENGTH + 9.0, -5.0)
    else:
        ax.set_xlim(-4.5, PITCH_LENGTH + 4.5)
        ax.set_ylim(PITCH_WIDTH + 4.5, -4.5)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def _attack_caption(
    ax, vertical: bool, fontsize: float = 12.0, dark: bool = False
) -> None:
    text = tr("进攻 ↑", "Attack ↑") if vertical else tr("进攻 →", "Attack →")
    color = "#111827" if dark else "white"
    if vertical:
        ax.text(
            PITCH_WIDTH - 2.5,
            PITCH_LENGTH - 2.5,
            text,
            ha="right",
            va="bottom",
            color=color,
            fontsize=fontsize,
            fontweight="bold",
            zorder=10,
        )
    else:
        ax.text(
            2.5,
            PITCH_WIDTH - 2.5,
            text,
            ha="left",
            va="bottom",
            color=color,
            fontsize=fontsize,
            fontweight="bold",
            zorder=10,
        )


def _attack_arrow(
    ax,
    FancyArrowPatch,
    fontsize: float = 11.0,
    mutation_scale: float = 16.0,
    linewidth: float = 2.8,
) -> None:
    """Bold left-to-right attack-direction arrow above a landscape pitch."""
    arrow_y = -2.7
    ax.add_patch(
        FancyArrowPatch(
            (PITCH_LENGTH * 0.32, arrow_y),
            (PITCH_LENGTH * 0.54, arrow_y),
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            color="#111827",
            clip_on=False,
            zorder=10,
        )
    )
    ax.text(
        PITCH_LENGTH * 0.56,
        arrow_y,
        tr("进攻方向", "Attack direction"),
        ha="left",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color="#111827",
        clip_on=False,
        zorder=10,
    )


def _attack_arrow_vertical(
    ax,
    FancyArrowPatch,
    fontsize: float = 12.0,
    mutation_scale: float = 18.0,
    linewidth: float = 3.0,
) -> None:
    """Bold bottom-to-top attack-direction arrow beside a portrait pitch."""
    arrow_x = -1.8
    ax.add_patch(
        FancyArrowPatch(
            (arrow_x, PITCH_LENGTH * 0.78),
            (arrow_x, PITCH_LENGTH * 0.42),
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            color="#111827",
            clip_on=False,
            zorder=10,
        )
    )
    ax.text(
        -3.9,
        PITCH_LENGTH * 0.60,
        tr("进攻方向", "Attack direction"),
        ha="center",
        va="center",
        rotation=90,
        fontsize=fontsize,
        fontweight="bold",
        color="#111827",
        clip_on=False,
        zorder=10,
    )


def _save(fig, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.clf()


def _norm_to_pitch(point: Point) -> Point:
    return _normalized_to_metres(point)


def _mix_hex(first: str, second: str, t: float) -> str:
    """Linear blend of two ``#rrggbb`` colours; ``t=0`` gives ``first``."""
    t = min(1.0, max(0.0, t))
    a = [int(first[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(second[i : i + 2], 16) for i in (1, 3, 5)]
    mixed = [round(x + (y - x) * t) for x, y in zip(a, b)]
    return "#" + "".join(f"{value:02x}" for value in mixed)



# ---------------------------------------------------------------------------
# Shot distribution and assists
# ---------------------------------------------------------------------------


def _shot_actions(shot: Shot) -> List[Action]:
    actions = list(shot.path)
    if not actions and shot.assist is not None:
        actions = [shot.assist]
    return actions


def draw_shot_figure(
    team: str,
    shots: Sequence[Shot],
    path: Path,
    dpi: int,
    max_xg: Optional[float] = None,
) -> None:
    plt, Normalize, LinearSegmentedColormap, Line2D, FancyArrowPatch, Arc, Circle, Rectangle = _setup_matplotlib()
    fig, ax = _pitch_figure(
        plt, Arc, Circle, Rectangle, False, (6.8, 4.9))
    cmap = LinearSegmentedColormap.from_list("shot_xg", list(SHOT_CMAP_STOPS))
    scale_max = (
        max_xg
        if max_xg is not None
        else max((shot.xg for shot in shots), default=0.0)
    )
    norm = Normalize(vmin=0.0, vmax=scale_max if scale_max > 0 else 1.0)
    action_sets = [_shot_actions(shot) for shot in shots]

    def add_arrow(start, end, style, color):
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=7.0,
                linewidth=1.3,
                linestyle=style,
                color=color,
                alpha=0.9,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=5,
            )
        )

    for index, (shot, actions) in enumerate(zip(shots, action_sets)):
        if not actions:
            continue
        color = SHOT_SEQUENCE_COLORS[index % len(SHOT_SEQUENCE_COLORS)]
        current = _norm_to_pitch(actions[0].start)
        first_start = current
        for action in actions:
            end = _norm_to_pitch(action.end)
            style = (0, (4, 3)) if action.kind == "dribble" else "-"
            add_arrow(current, end, style, color)
            current = end
        shot_point = _norm_to_pitch(shot.pos)
        if (
            math.hypot(
                current[0] - shot_point[0],
                current[1] - shot_point[1],
            )
            > SHOT_PATH_JOIN_TOLERANCE
        ):
            style = (0, (4, 3)) if actions[-1].kind == "dribble" else "-"
            add_arrow(current, shot_point, style, color)
        ax.scatter(
            [first_start[0]],
            [first_start[1]],
            s=26.0,
            color=[color],
            alpha=0.95,
            edgecolors="white",
            linewidths=0.6,
            zorder=6,
        )

    regular_open = [
        shot
        for shot, actions in zip(shots, action_sets)
        if actions and not shot.scored
    ]
    regular_goals = [
        shot
        for shot, actions in zip(shots, action_sets)
        if actions and shot.scored
    ]
    follow_ups = [
        shot for shot, actions in zip(shots, action_sets) if not actions
    ]

    def scatter_shots(items, marker, size, zorder, linewidth):
        if not items:
            return
        points = [_norm_to_pitch(shot.pos) for shot in items]
        ax.scatter(
            [point[0] for point in points],
            [point[1] for point in points],
            c=[shot.xg for shot in items],
            cmap=cmap,
            norm=norm,
            marker=marker,
            s=size,
            edgecolors="white",
            linewidths=linewidth,
            zorder=zorder,
        )

    if shots:
        scatter_shots(regular_open, "o", SHOT_MARKER_SIZE, 7, 0.7)
        scatter_shots(regular_goals, "X", SHOT_MARKER_SIZE * 1.8, 8, 1.0)
        scatter_shots(follow_ups, "*", SHOT_MARKER_SIZE * 2.0, 9, 0.8)
        scatter = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        scatter.set_array([shot.xg for shot in shots])
        colorbar = fig.colorbar(
            scatter,
            ax=ax,
            orientation="vertical",
            fraction=0.032,
            pad=0.015,
            shrink=0.65,
        )
        from matplotlib.ticker import FormatStrFormatter

        colorbar.set_label("xG", fontsize=11)
        colorbar.ax.tick_params(labelsize=9.5)
        colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    handles = [
        Line2D(
            [0], [0], color="#374151", lw=1.3, ls="-", marker="o", markersize=5.5,
            markerfacecolor="#374151", markeredgecolor="white", markeredgewidth=0.7,
            label=tr("传球路径", "Pass path"),
        ),
        Line2D(
            [0], [0], color="#374151", lw=1.3, ls=(0, (4, 3)), marker="o", markersize=5.5,
            markerfacecolor="#374151", markeredgecolor="white", markeredgewidth=0.7,
            label=tr("盘带路径", "Dribble path"),
        ),
    ]
    if regular_open:
        handles.append(
            Line2D(
                [0], [0], color="none", ls="none", marker="o", markersize=7.5,
                markerfacecolor="#374151", markeredgecolor="white", markeredgewidth=0.7,
                label=tr("非进球射门", "Unscored shot"),
            )
        )
    if regular_goals:
        handles.append(
            Line2D(
                [0], [0], color="none", ls="none", marker="X", markersize=8.5,
                markerfacecolor="#374151", markeredgecolor="white", markeredgewidth=0.7,
                label=tr("进球射门", "Goal shot"),
            )
        )
    if follow_ups:
        handles.append(
            Line2D(
                [0], [0], color="none", ls="none", marker="*", markersize=10.0,
                markerfacecolor="#374151", markeredgecolor="white", markeredgewidth=0.7,
                label=tr("第二落点/抢点射门", "Second ball / follow-up"),
            )
        )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=len(handles),
        fontsize=9.0,
        frameon=True,
        framealpha=0.92,
        edgecolor="#d1d5db",
    )
    _attack_caption(ax, False, fontsize=10.5, dark=True)
    _save(fig, path, dpi)


# ---------------------------------------------------------------------------
# Progression figures
# ---------------------------------------------------------------------------


def _endpoints(actions: Iterable[Action], kind: Optional[str] = None) -> List[Point]:
    return [
        action.end
        for action in actions
        if kind is None or action.kind == kind
    ]


def draw_zones3_figure(
    team: str, actions: Sequence[Action], path: Path, dpi: int
) -> None:
    plt, Normalize, LinearSegmentedColormap, _, FancyArrowPatch, Arc, Circle, Rectangle = _setup_matplotlib()
    fig, ax = _pitch_figure(
        plt, Arc, Circle, Rectangle, False, (9.8, 6.6))
    # Only endpoints past the halfway line count, so hopeful own-half
    # possession does not dilute the attacking-third progression picture.
    endpoints = [point for point in _endpoints(actions) if point[0] > 50.0]
    total = len(endpoints)
    counts = [0, 0, 0]
    for _x, y in endpoints:
        index = min(2, max(0, int(y / (100.0 / 3.0))))
        counts[index] += 1
    pcts = [count / total * 100.0 if total else 0.0 for count in counts]
    cmap = LinearSegmentedColormap.from_list("zone_share", list(ZONE_CMAP_STOPS))
    low, high = min(pcts), max(pcts)
    norm = Normalize(vmin=low, vmax=high if high > low else low + 1.0)
    labels = [
        tr("左", "Left"),
        tr("中", "Middle"),
        tr("右", "Right"),
    ]
    for j in range(3):
        y0 = j * PITCH_WIDTH / 3.0
        # The own half stays unshaded: only the attacking half carries colour.
        ax.add_patch(
            Rectangle(
                (PITCH_LENGTH / 2.0, y0),
                PITCH_LENGTH / 2.0,
                PITCH_WIDTH / 3.0,
                facecolor=cmap(norm(pcts[j])),
                edgecolor="none",
                alpha=0.55,
                zorder=0.6,
            )
        )
        if j > 0:
            ax.plot(
                [0, PITCH_LENGTH],
                [y0, y0],
                color=WHITE_PITCH_LINE,
                linewidth=2.0,
                linestyle="--",
                alpha=0.9,
                zorder=3,
            )
        cy = (j + 0.5) * PITCH_WIDTH / 3.0
        ax.text(
            PITCH_LENGTH * 0.72,
            cy,
            f"{labels[j]}\n{counts[j]}{tr(' 次', '')} ({pcts[j]:.1f}%)",
            ha="center",
            va="center",
            fontsize=20,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#d1d5db", linewidth=0.9, alpha=0.92),
            zorder=6,
        )
    # Bold attack-direction arrow above the pitch; the small in-pitch label
    # is replaced by this clearer indicator.
    _attack_arrow(
        ax, FancyArrowPatch, fontsize=14.0, mutation_scale=20.0, linewidth=3.2
    )
    _save(fig, path, dpi)


def draw_zones9_figure(
    team: str, actions: Sequence[Action], path: Path, dpi: int
) -> None:
    plt, Normalize, LinearSegmentedColormap, _, FancyArrowPatch, Arc, Circle, Rectangle = _setup_matplotlib()
    fig, ax = _pitch_figure(
        plt, Arc, Circle, Rectangle, False, (9.8, 6.6))
    endpoints = _endpoints(actions)
    total = len(endpoints)
    counts = [[0, 0, 0] for _ in range(3)]  # [x third][y third]
    for x, y in endpoints:
        xi = min(2, max(0, int(x / (100.0 / 3.0))))
        yi = min(2, max(0, int(y / (100.0 / 3.0))))
        counts[xi][yi] += 1
    pcts = [
        [counts[i][j] / total * 100.0 if total else 0.0 for j in range(3)]
        for i in range(3)
    ]
    cmap = LinearSegmentedColormap.from_list("zone_share", list(ZONE_CMAP_STOPS))
    flat = [value for row in pcts for value in row]
    low, high = min(flat), max(flat)
    norm = Normalize(vmin=low, vmax=high if high > low else low + 1.0)
    cell_w, cell_h = PITCH_LENGTH / 3.0, PITCH_WIDTH / 3.0
    for i in range(3):
        for j in range(3):
            ax.add_patch(
                Rectangle(
                    (i * cell_w, j * cell_h),
                    cell_w,
                    cell_h,
                    facecolor=cmap(norm(pcts[i][j])),
                    edgecolor="none",
                    alpha=0.65,
                    zorder=0.6,
                )
            )
    for i in (1, 2):
        x0 = i * PITCH_LENGTH / 3.0
        ax.plot([x0, x0], [0, PITCH_WIDTH], color=WHITE_PITCH_LINE, linewidth=1.8, linestyle="--", alpha=0.85, zorder=3)
    for j in (1, 2):
        y0 = j * PITCH_WIDTH / 3.0
        ax.plot([0, PITCH_LENGTH], [y0, y0], color=WHITE_PITCH_LINE, linewidth=1.8, linestyle="--", alpha=0.85, zorder=3)
    for i in range(3):
        for j in range(3):
            cx = (i + 0.5) * PITCH_LENGTH / 3.0
            cy = (j + 0.5) * PITCH_WIDTH / 3.0
            ax.text(
                cx,
                cy,
                f"{pcts[i][j]:.1f}%",
                ha="center",
                va="center",
                fontsize=18,
                fontweight="bold",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#d1d5db", linewidth=0.9, alpha=0.92),
                zorder=6,
            )
    _attack_arrow(
        ax, FancyArrowPatch, fontsize=14.0, mutation_scale=20.0, linewidth=3.2
    )
    _save(fig, path, dpi)


def draw_linebreak_figure(
    team: str,
    actions: Sequence[Action],
    units: int,
    path: Path,
    dpi: int,
) -> None:
    """One line-break figure for ``units`` lines (``units + 1`` equal zones)."""
    plt, _, _, Line2D, FancyArrowPatch, Arc, Circle, Rectangle = _setup_matplotlib()
    from matplotlib.patches import Patch

    fig, ax = _pitch_figure(
        plt, Arc, Circle, Rectangle, False, (4.6, 3.25))
    zone_width = PITCH_LENGTH / (units + 1)
    # Shade the own-goal zone, which is never counted.
    ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            zone_width,
            PITCH_WIDTH,
            facecolor="#e5e7eb",
            edgecolor="none",
            alpha=0.65,
            zorder=0.5,
        )
    )
    for k in range(1, units + 1):
        x0 = k * zone_width
        ax.plot(
            [x0, x0],
            [0, PITCH_WIDTH],
            color=WHITE_PITCH_LINE,
            linewidth=1.7,
            linestyle=(0, (4, 3)),
            alpha=0.95,
            zorder=3,
        )

    pass_counts = [0] * (units + 1)
    dribble_counts = [0] * (units + 1)

    def zone_index(x_norm: float) -> int:
        return min(units, max(0, int(x_norm / (100.0 / (units + 1)))))

    for action in actions:
        if action.kind not in ("pass", "dribble"):
            continue
        # Only a forward action that crosses a line: start and end in
        # different zones, with the end further toward the attacking goal
        # (left to right). It is counted in the endpoint's zone, so the
        # own-goal-most zone can never receive a count.
        if action.end[0] <= action.start[0]:
            continue
        start_zone = zone_index(action.start[0])
        end_zone = zone_index(action.end[0])
        if start_zone == end_zone or end_zone == 0:
            continue
        if action.kind == "pass":
            pass_counts[end_zone] += 1
        else:
            dribble_counts[end_zone] += 1

    ax.text(
        zone_width / 2.0,
        PITCH_WIDTH / 2.0,
        tr("不计入", "not counted"),
        ha="center",
        va="center",
        fontsize=6.5,
        color="#6b7280",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.75),
        zorder=5,
    )
    for zone in range(1, units + 1):
        cx = (zone + 0.5) * zone_width
        ax.text(
            cx,
            29.0,
            str(pass_counts[zone]),
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.36", facecolor=PASS_COLOR, edgecolor="white", linewidth=0.8),
            zorder=6,
        )
        ax.text(
            cx,
            51.0,
            str(dribble_counts[zone]),
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.36", facecolor=DRIBBLE_COLOR, edgecolor="white", linewidth=0.8),
            zorder=6,
        )

    # Prominent left-to-right attacking-direction arrow above the pitch.
    arrow_y = -2.7
    ax.add_patch(
        FancyArrowPatch(
            (PITCH_LENGTH * 0.34, arrow_y),
            (PITCH_LENGTH * 0.56, arrow_y),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=2.6,
            color="#111827",
            clip_on=False,
            zorder=10,
        )
    )
    ax.text(
        PITCH_LENGTH * 0.58,
        arrow_y,
        tr("进攻方向", "Attack direction"),
        ha="left",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#111827",
        clip_on=False,
        zorder=10,
    )

    handles = [
        Patch(facecolor=PASS_COLOR, label=tr("传球", "Pass")),
        Patch(facecolor=DRIBBLE_COLOR, label=tr("盘带", "Dribble")),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        fontsize=8.5,
        frameon=True,
        framealpha=0.92,
        edgecolor="#d1d5db",
        handlelength=1.0,
        borderpad=0.35,
    )
    _attack_caption(ax, False, fontsize=8.5, dark=True)
    _save(fig, path, dpi)


def _tile_value(surface: np.ndarray, point: Point) -> float:
    return float(surface[get_tile_id(PlayerCoordinate(*point))])


def _action_gain(surface: np.ndarray, action: Action) -> float:
    """Positive xT gain of one action: endpoint value minus start value."""
    return max(
        0.0,
        _tile_value(surface, action.end) - _tile_value(surface, action.start),
    )


def _medium_high_xt_starts(
    actions: Sequence[Action], surface: np.ndarray
) -> List[Tuple[Point, bool]]:
    """Start points (and high-xT flags) with top-quartile positive xT gain."""
    pairs = [(action, _action_gain(surface, action)) for action in actions]
    positive = [gain for _action, gain in pairs if gain > 0.0]
    if not positive:
        return []
    threshold = float(np.percentile(positive, HEATMAP_XT_QUANTILE * 100.0))
    highlight = float(
        np.percentile(positive, HEATMAP_HIGHLIGHT_QUANTILE * 100.0)
    )
    return [
        (action.start, gain >= highlight)
        for action, gain in pairs
        if gain > 0.0 and gain >= threshold
    ]


def draw_high_xt_starts_figure(
    entries: Sequence[Tuple[Point, bool]],
    path: Path,
    dpi: int,
    vmax: Optional[float] = None,
) -> bool:
    """Appendix-style heatmap of medium-high-xT pass/dribble start points.

    Start nodes are enlarged; the top-10% high-xT starts are dark red with a
    white edge and slightly larger still so they stand out from the wash.
    """
    if not entries:
        return False
    points = [point for point, _high in entries]
    point_colors = [
        HEATMAP_HIGHLIGHT_COLOR if high else "white" for _point, high in entries
    ]
    point_sizes = [
        HEATMAP_HIGHLIGHT_NODE_SIZE if high else HEATMAP_NODE_SIZE
        for _point, high in entries
    ]
    point_edges = ["white" if high else "#1f2933" for _point, high in entries]
    viz = {
        "dpi": dpi,
        "pass_heatmap_sigma": HEATMAP_SIGMA,
        "pass_heatmap_vertical": False,
        "pass_heatmap_figsize": (9.8, 6.6),
    }
    return draw_pass_heatmap(
        points,
        path,
        viz,
        title="",
        vmax=vmax,
        point_colors=point_colors,
        point_sizes=point_sizes,
        point_edgecolors=point_edges,
    )


def draw_all_actions_figure(
    team: str,
    actions: Sequence[Action],
    surface: np.ndarray,
    path: Path,
    dpi: int,
) -> None:
    plt, _, _, Line2D, FancyArrowPatch, Arc, Circle, Rectangle = _setup_matplotlib()
    fig, ax = _pitch_figure(
        plt, Arc, Circle, Rectangle, False, (9.8, 6.6))

    gains = {
        id(action): max(
            0.0, _tile_value(surface, action.end) - _tile_value(surface, action.start)
        )
        for action in actions
    }
    positive_gains = [gain for gain in gains.values() if gain > 0.0]
    gain_scale = (
        float(np.percentile(positive_gains, 90)) if positive_gains else 0.0
    )

    for action in actions:
        gain = gains.get(id(action), 0.0)
        if action.end[0] >= ATTACK_THIRD_X and gain > 0.0:
            alpha = 0.7 + 0.3 * (
                gain / max(positive_gains)
                if positive_gains and max(positive_gains) > 0
                else 0.0
            )
        elif action.start[0] < 50.0 and action.end[0] < 50.0:
            alpha = 0.25
        else:
            alpha = 0.5
        start = _norm_to_pitch(action.start)
        end = _norm_to_pitch(action.end)
        if math.hypot(end[0] - start[0], end[1] - start[1]) < 0.2:
            continue
        strength = (
            min(1.0, gain / gain_scale) if gain_scale > 0.0 and gain > 0.0 else 0.0
        )
        if action.kind == "pass":
            color = _mix_hex(PASS_LOW, PASS_HIGH, strength)
        else:
            color = _mix_hex(DRIBBLE_LOW, DRIBBLE_HIGH, strength)
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=6.5,
                linewidth=1.1,
                color=color,
                alpha=alpha,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=4 if action.kind == "pass" else 5,
            )
        )

    handles = [
        Line2D([0], [0], color=PASS_LOW, lw=2.0, label=tr("传球·低预期威胁", "Pass · low xT")),
        Line2D([0], [0], color=PASS_HIGH, lw=2.0, label=tr("传球·高预期威胁", "Pass · high xT")),
        Line2D([0], [0], color=DRIBBLE_LOW, lw=2.0, label=tr("盘带·低预期威胁", "Dribble · low xT")),
        Line2D([0], [0], color=DRIBBLE_HIGH, lw=2.0, label=tr("盘带·高预期威胁", "Dribble · high xT")),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        ncol=2,
        fontsize=10.5,
        frameon=True,
        framealpha=0.92,
        edgecolor="#d1d5db",
    )
    _attack_caption(ax, False, fontsize=13, dark=True)
    _save(fig, path, dpi)


# ---------------------------------------------------------------------------
# Player position figures
# ---------------------------------------------------------------------------


def _mean(points: Sequence[Point]) -> Optional[Point]:
    if not points:
        return None
    return (
        sum(p[0] for p in points) / len(points),
        sum(p[1] for p in points) / len(points),
    )


def _read_csv_by_player(path: Path, player_field: str = "player") -> Dict[str, Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        return {
            row[player_field]: row
            for row in csv.DictReader(file)
            if row.get(player_field)
        }


def _importance_rows(
    team: str, actions: Sequence[Action], artifacts_dir: Path, csv_path: Path
) -> List[Tuple[str, float]]:
    path = artifacts_dir / f"eigenvector_importance_pass_{team_slug(team)}.csv"
    if path.is_file():
        rows = _read_csv_by_player(path)
        return [
            (player, float(data.get("eigenvector") or 0.0))
            for player, data in rows.items()
            if float(data.get("passed") or 0) > 0
            and float(data.get("eigenvector") or 0.0) > 0.0
        ]
    # Fallback: recompute from the event CSV.
    from eigenvector_importance import team_importance
    from passing_model import TeamPassingNetwork

    events = load_event_data(csv_path)
    network = TeamPassingNetwork(events, team)
    entries = team_importance(network)
    return [
        (player, float(score))
        for player, _passed, _received, score in entries
        if score > 0.0
    ]


def _resolve_node_overlaps(ax, nodes, padding_px: float = 3.0):
    """Move smaller nodes away from larger ones until their discs do not overlap.

    Nodes are dicts with ``x``, ``y`` in data coordinates and ``size`` in
    scatter points squared. Larger nodes stay put; smaller ones are pushed
    along the line away from every fixed node until clear.
    """
    if len(nodes) < 2:
        return nodes
    fig = ax.figure
    fig.canvas.draw()
    trans = ax.transData
    coords = trans.transform([[node["x"], node["y"]] for node in nodes])
    radii = [
        math.sqrt(node["size"]) * 0.5 * fig.dpi / 72.0 for node in nodes
    ]
    order = sorted(
        range(len(nodes)), key=lambda i: nodes[i]["size"], reverse=True
    )
    for rank, index in enumerate(order):
        for _ in range(60):
            moved = False
            for other in order[:rank]:
                dx = coords[index][0] - coords[other][0]
                dy = coords[index][1] - coords[other][1]
                distance = math.hypot(dx, dy)
                needed = radii[index] + radii[other] + padding_px
                if distance >= needed:
                    continue
                if distance < 1e-6:
                    angle = (index + 1) * 2.399963229728653
                    ux, uy = math.cos(angle), math.sin(angle)
                else:
                    ux, uy = dx / distance, dy / distance
                shift = needed - distance + 0.5
                coords[index][0] += ux * shift
                coords[index][1] += uy * shift
                moved = True
            if not moved:
                break
    data = trans.inverted().transform(coords)
    for index, node in enumerate(nodes):
        node["x"] = float(data[index][0])
        node["y"] = float(data[index][1])
    return nodes


def draw_importance_figure(
    team: str,
    actions: Sequence[Action],
    importance: Sequence[Tuple[str, float]],
    path: Path,
    dpi: int,
) -> bool:
    if not importance:
        return False
    plt, _, _, _, FancyArrowPatch, Arc, Circle, Rectangle = _setup_matplotlib()
    fig, ax = _pitch_figure(plt, Arc, Circle, Rectangle, True, (6.6, 9.9))
    pass_origins: Dict[str, List[Point]] = {}
    for action in actions:
        if action.kind == "pass":
            pass_origins.setdefault(action.player, []).append(action.start)

    color = DEFAULT_NODE_COLORS.get(str(team), DEFAULT_NODE_COLORS["1"])
    max_value = max(value for _, value in importance)
    nodes = []
    for player, value in importance:
        position = _mean(pass_origins.get(player, []))
        if position is None:
            continue
        x_m, y_m = _norm_to_pitch(position)
        ratio = value / max_value if max_value > 0 else 0.0
        nodes.append(
            {
                "x": y_m,
                "y": PITCH_LENGTH - x_m,
                "size": 420 + 1900 * ratio,
                "alpha": 0.30 + 0.70 * ratio,
                "label": str(player),
            }
        )
    nodes = _resolve_node_overlaps(ax, nodes)
    for node in nodes:
        ax.scatter(
            [node["x"]],
            [node["y"]],
            s=[node["size"]],
            color=[color],
            alpha=node["alpha"],
            edgecolors="white",
            linewidths=1.2,
            zorder=6,
            clip_on=False,
        )
        ax.text(
            node["x"],
            node["y"],
            node["label"],
            ha="center",
            va="center",
            color="white" if node["alpha"] >= 0.82 else "#111827",
            fontsize=13,
            fontweight="bold",
            zorder=7,
            clip_on=False,
        )
    _attack_arrow_vertical(
        ax, FancyArrowPatch, fontsize=12.5, mutation_scale=19.0, linewidth=3.2
    )
    _save(fig, path, dpi)
    return True


def draw_player_xt_figure(
    team: str,
    actions: Sequence[Action],
    xt_values: Dict[str, float],
    path: Path,
    dpi: int,
    vectors: Optional[Dict[str, Tuple[float, float]]] = None,
) -> bool:
    players = [
        (player, value)
        for player, value in xt_values.items()
        if value > 0.0
    ]
    if not players:
        return False
    plt, _, _, _, FancyArrowPatch, Arc, Circle, Rectangle = _setup_matplotlib()
    fig, ax = _pitch_figure(plt, Arc, Circle, Rectangle, False, (9.8, 6.6))

    pass_origins: Dict[str, List[Point]] = {}
    dribble_starts: Dict[str, List[Point]] = {}
    for action in actions:
        if action.kind == "pass":
            pass_origins.setdefault(action.player, []).append(action.start)
        elif action.kind == "dribble":
            dribble_starts.setdefault(action.player, []).append(action.start)

    color = DEFAULT_NODE_COLORS.get(str(team), DEFAULT_NODE_COLORS["1"])
    max_value = max(value for _, value in players)
    nodes = []
    for player, value in players:
        pass_avg = _mean(pass_origins.get(player, []))
        dribble_avg = _mean(dribble_starts.get(player, []))
        available = [p for p in (pass_avg, dribble_avg) if p is not None]
        if not available:
            continue
        position = (
            sum(p[0] for p in available) / len(available),
            sum(p[1] for p in available) / len(available),
        )
        x_m, y_m = _norm_to_pitch(position)
        ratio = value / max_value if max_value > 0 else 0.0
        nodes.append(
            {
                "x": x_m,
                "y": y_m,
                "size": 360 + 1900 * ratio,
                "alpha": 0.30 + 0.70 * ratio,
                "label": str(player),
            }
        )
    nodes = _resolve_node_overlaps(ax, nodes)
    for node in nodes:
        ax.scatter(
            [node["x"]],
            [node["y"]],
            s=[node["size"]],
            color=color,
            alpha=node["alpha"],
            edgecolors="white",
            linewidths=1.2,
            zorder=6,
            clip_on=False,
        )
        ax.text(
            node["x"],
            node["y"],
            node["label"],
            ha="center",
            va="center",
            color="white" if node["alpha"] >= 0.82 else "#111827",
            fontsize=13.5,
            fontweight="bold",
            zorder=7,
            clip_on=False,
        )
    for node in nodes:
        dx, dy = (vectors or {}).get(node["label"], (0.0, 0.0))
        if math.hypot(dx, dy) < 0.05:
            continue
        ax.add_patch(
            FancyArrowPatch(
                (node["x"], node["y"]),
                (node["x"] + dx, node["y"] + dy),
                arrowstyle="-|>",
                mutation_scale=14.0,
                linewidth=2.2,
                color=color,
                alpha=0.9,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=5,
                clip_on=False,
            )
        )
    _attack_arrow(
        ax, FancyArrowPatch, fontsize=13.0, mutation_scale=18.0, linewidth=3.0
    )
    _save(fig, path, dpi)
    return True


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--surface", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--artifacts", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()
    if args.root is not None:
        workspace.set_root(args.root)

    csv_path = (
        args.csv.expanduser().resolve()
        if args.csv is not None
        else find_event_csv(workspace.path("input", "events"))
    )
    out_dir = (
        args.out_dir.expanduser().resolve()
        if args.out_dir is not None
        else workspace.path("output", "match_stats")
    )
    artifacts_dir = (
        args.artifacts.expanduser().resolve()
        if args.artifacts is not None
        else workspace.path("output", "passing_network")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.surface is not None:
        surface_path = args.surface.expanduser().resolve()
        surface = np.atleast_1d(np.loadtxt(surface_path, delimiter=",")).astype(float)
        print(f"xT surface: {surface_path}")
    else:
        surface = fit_surface(
            load_xthreat_events(csv_path),
            args.epochs,
            include_dribbles=True,
            verbose=False,
        )[1]
        print(f"xT surface: fitted from CSV ({args.epochs} epochs)")

    data = _cached_parse_events(csv_path)
    print(f"CSV: {csv_path}")
    print(f"Teams: {', '.join(team_label(team) for team in data.teams)}")
    print(
        f"Actions: {sum(a.kind == 'pass' for a in data.actions)} passes, "
        f"{sum(a.kind == 'dribble' for a in data.actions)} dribbles, "
        f"{len(data.shots)} shots"
    )

    focus = {str(team).strip() for team in report_focus_teams()}
    draw_teams = [
        team for team in data.teams if not focus or team in focus
    ] or list(data.teams)

    # Select each team's medium-high-xT action starts and share one density
    # scale across both team heatmaps, like the appendix player heatmaps.
    heatmap_starts: Dict[str, List[Tuple[Point, bool]]] = {}
    for team in draw_teams:
        team_actions = [action for action in data.actions if action.team == team]
        heatmap_starts[team] = _medium_high_xt_starts(team_actions, surface)
    peaks = [
        pass_density_peak([point for point, _high in entries], sigma=HEATMAP_SIGMA)
        for entries in heatmap_starts.values()
        if entries
    ]
    heatmap_vmax = max(peaks) if peaks else None

    xt_fallback = None
    for team in draw_teams:
        team_actions = [action for action in data.actions if action.team == team]
        team_shots = [shot for shot in data.shots if shot.team == team]
        print(f"\n{team_label(team)}: {len(team_actions)} actions, {len(team_shots)} shots")
        heatmap_entries = heatmap_starts.get(team, [])
        print(
            f"Medium-high xT starts: {len(heatmap_entries)} "
            f"(highlighted: {sum(high for _point, high in heatmap_entries)})"
        )

        max_xg = max((shot.xg for shot in team_shots), default=0.0)
        for group, filename in (
            ([shot for shot in team_shots if not shot.scored], f"shots_{team_slug(team)}.png"),
            ([shot for shot in team_shots if shot.scored], f"goal_shots_{team_slug(team)}.png"),
        ):
            target = out_dir / filename
            if group:
                draw_shot_figure(team, group, target, args.dpi, max_xg=max_xg)
            elif target.exists():
                target.unlink()
        draw_zones3_figure(team, team_actions, out_dir / f"progression_zones3_{team_slug(team)}.png", args.dpi)
        draw_zones9_figure(team, team_actions, out_dir / f"progression_zones9_{team_slug(team)}.png", args.dpi)
        for units in (4, 3, 2):
            draw_linebreak_figure(
                team,
                team_actions,
                units,
                out_dir / f"progression_linebreaks{units}_{team_slug(team)}.png",
                args.dpi,
            )
        draw_all_actions_figure(
            team,
            team_actions,
            surface,
            out_dir / f"progression_all_{team_slug(team)}.png",
            args.dpi,
        )
        draw_high_xt_starts_figure(
            heatmap_entries,
            out_dir / f"progression_high_xt_starts_{team_slug(team)}.png",
            args.dpi,
            vmax=heatmap_vmax,
        )

        importance = _importance_rows(team, team_actions, artifacts_dir, csv_path)
        draw_importance_figure(
            team,
            team_actions,
            importance,
            out_dir / f"player_importance_{team_slug(team)}.png",
            args.dpi,
        )

        xt_csv = artifacts_dir / f"xt_accumulation_{team_slug(team)}.csv"
        vectors: Dict[str, Tuple[float, float]] = {}
        if xt_csv.is_file():
            csv_rows = _read_csv_by_player(xt_csv)
            xt_values = {
                player: float(row.get("xt_out_total") or 0.0)
                for player, row in csv_rows.items()
            }
            vectors = {
                player: (
                    float(row.get("prog_dx") or 0.0),
                    float(row.get("prog_dy") or 0.0),
                )
                for player, row in csv_rows.items()
            }
        else:
            if xt_fallback is None:
                from xt_accumulation import accumulate

                events = load_event_data(csv_path)
                xt_fallback = accumulate(events, surface)
            team_entries = [
                entry for entry in xt_fallback if entry.team_id == team
            ]
            xt_values = {entry.player: entry.out_total for entry in team_entries}
            vectors = {
                entry.player: (entry.prog_dx, entry.prog_dy)
                for entry in team_entries
            }
        draw_player_xt_figure(
            team,
            team_actions,
            xt_values,
            out_dir / f"player_xt_{team_slug(team)}.png",
            args.dpi,
            vectors=vectors,
        )

    print(f"\nSaved analysis figures to {out_dir}")


if __name__ == "__main__":
    main()
