"""Render a period passing network or an xThreat surface on a football pitch."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from config import PitchMeta, team_label
from i18n import tr
from passing_model import PeriodNetwork, edge_label

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

PENALTY_DEPTH = 16.5
PENALTY_WIDTH = 40.32
GOAL_AREA_DEPTH = 5.5
GOAL_AREA_WIDTH = 18.32
CENTER_CIRCLE_RADIUS = 9.15
PENALTY_SPOT_X = 11.0
CORNER_RADIUS = 1.0

# Node-position modes: "out" places nodes at the player's average pass origin
# and sizes them by what they gave; "in" places them where the player received
# passes and sizes them by what they received.
NODE_POSITIONS = ("out", "in")
# Display names used in the network figure titles.
NODE_POSITION_LABELS = {
    "out": tr("出球", "Outgoing"),
    "in": tr("接球", "Incoming"),
}
NODE_POSITION_ALIASES = {
    "outgoing": "out",
    "origin": "out",
    "given": "out",
    "incoming": "in",
    "receive": "in",
    "received": "in",
}

# Fixed drawing style of the period network: the config only sets figsize, dpi
# and show_labels. Team 1 is blue, team 2 red; unlisted teams use the blue.
DEFAULT_NODE_COLOR = "#2f6db3"
DEFAULT_NODE_COLORS = {"1": "#2f6db3", "2": "#b2182b"}
DEFAULT_EDGE_COLOR = "#333333"

# Edges are graded within the team's own network (passes or xT): the top
# quarter by value is strong, the bottom 45% is weak, the rest is mid, and the
# opacity steps down with the class. Line width, by contrast, is proportional
# to the edge's own value between these bounds.
STRONG_EDGE_PERCENTILE = 75.0
WEAK_EDGE_PERCENTILE = 45.0
STRONG_EDGE_ALPHA = 1.0
MID_EDGE_ALPHA = 0.6
WEAK_EDGE_ALPHA = 0.3
EDGE_WIDTH_MIN = 1.0
EDGE_WIDTH_MAX = 6.0


def _setup_matplotlib() -> Any:
    try:
        import matplotlib
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for visualization; install it with "
            "`pip install matplotlib` (or add it to requirements.txt)."
        ) from exc
    matplotlib.use("Agg")
    return matplotlib


def _configure_matplotlib_fonts(
    matplotlib: Any,
    *,
    family: Optional[Sequence[str]] = None,
    unicode_minus: bool = True,
) -> None:
    if family is None:
        matplotlib.rcParams["font.sans-serif"] = [
            "Microsoft YaHei",
            "SimHei",
            "DejaVu Sans",
        ]
    else:
        matplotlib.rcParams["font.family"] = list(family)
    if unicode_minus:
        matplotlib.rcParams["axes.unicode_minus"] = False


def _normalized_to_metres(
    position: Tuple[float, float]
) -> Tuple[float, float]:
    """Convert the model's 0-100 coordinates to a 105 x 68 pitch."""
    x, y = position
    return (x / 100.0 * PITCH_LENGTH, y / 100.0 * PITCH_WIDTH)


# White pitch surface used by every pitch figure; dark grey markings keep the
# lines readable on the white background.
PITCH_BACKGROUND = ("#ffffff", "#ffffff")
PITCH_MARKING_COLOR = "#4b5563"
PASS_HEATMAP_PITCH = PITCH_BACKGROUND


def _pitch_point(
    point: Tuple[float, float], vertical: bool
) -> Tuple[float, float]:
    """Map a pitch point to the drawn axes.

    In the vertical layout the pitch is rotated 90 degrees so the attacking
    goal (x = 105) is at the top and the own goal (x = 0) at the bottom:
    play reads upward, which suits a portrait page.
    """
    x, y = point
    if vertical:
        return (y, PITCH_LENGTH - x)
    return (x, y)


def _pitch_rect(
    ax: Any,
    Rectangle: Any,
    x: float,
    y: float,
    width: float,
    height: float,
    vertical: bool,
    **kwargs: Any,
) -> None:
    """Add a pitch-aligned rectangle, rotated with the rest of the pitch."""
    if vertical:
        # (x, y) is the lower-left corner in pitch space; the quarter turn
        # swaps the sides and runs the vertical axis against x.
        x, y, width, height = y, PITCH_LENGTH - x - width, height, width
    ax.add_patch(Rectangle((x, y), width, height, **kwargs))


def _pitch_circle(
    ax: Any,
    Circle: Any,
    center: Tuple[float, float],
    radius: float,
    vertical: bool,
    **kwargs: Any,
) -> None:
    ax.add_patch(Circle(_pitch_point(center, vertical), radius, **kwargs))


def _pitch_arc(
    ax: Any,
    Arc: Any,
    center: Tuple[float, float],
    width: float,
    height: float,
    theta1: float,
    theta2: float,
    vertical: bool,
    **kwargs: Any,
) -> None:
    """Add an arc; the quarter turn shifts its sweep by -90 degrees."""
    cx, cy = _pitch_point(center, vertical)
    if vertical:
        theta1, theta2 = theta1 - 90.0, theta2 - 90.0
    ax.add_patch(
        Arc((cx, cy), width, height, theta1=theta1, theta2=theta2, **kwargs)
    )


def _draw_pitch_background(
    ax: Any,
    Rectangle: Any,
    colors: Sequence[str] = PITCH_BACKGROUND,
    vertical: bool = False,
) -> None:
    """Fill the axes with a white pitch surface, 105 x 68 metres."""
    stripe_count = 10
    stripe_width = PITCH_LENGTH / stripe_count
    for index in range(stripe_count):
        _pitch_rect(
            ax,
            Rectangle,
            index * stripe_width,
            0.0,
            stripe_width,
            PITCH_WIDTH,
            vertical,
            facecolor=colors[index % 2],
            edgecolor="none",
            zorder=0,
        )


def _draw_pitch_markings(
    ax: Any,
    Rectangle: Any,
    Circle: Any,
    Arc: Any,
    zorder: float = 1.0,
    color: str = PITCH_MARKING_COLOR,
    vertical: bool = False,
) -> None:
    """Draw the pitch lines on top of the background."""
    line = {
        "color": color,
        "linewidth": 1.2,
        "zorder": zorder,
    }
    spot_zorder = max(2.0, zorder + 0.5)

    # Outer boundary and halfway line.
    _pitch_rect(
        ax, Rectangle, 0.0, 0.0, PITCH_LENGTH, PITCH_WIDTH, vertical,
        fill=False,
        edgecolor=line["color"],
        linewidth=line["linewidth"],
        zorder=line["zorder"],
    )
    start = _pitch_point((PITCH_LENGTH / 2.0, 0.0), vertical)
    end = _pitch_point((PITCH_LENGTH / 2.0, PITCH_WIDTH), vertical)
    ax.plot(
        [start[0], end[0]],
        [start[1], end[1]],
        color=line["color"],
        linewidth=line["linewidth"],
        zorder=line["zorder"],
    )

    # Centre circle and spot.
    center = (PITCH_LENGTH / 2.0, PITCH_WIDTH / 2.0)
    _pitch_circle(
        ax, Circle, center, CENTER_CIRCLE_RADIUS, vertical,
        fill=False,
        edgecolor=line["color"],
        linewidth=line["linewidth"],
        zorder=line["zorder"],
    )
    _pitch_circle(
        ax, Circle, center, 0.3, vertical,
        facecolor=color,
        edgecolor="none",
        zorder=spot_zorder,
    )

    # Penalty and goal areas.
    penalty_y = (PITCH_WIDTH - PENALTY_WIDTH) / 2.0
    goal_area_y = (PITCH_WIDTH - GOAL_AREA_WIDTH) / 2.0
    for left in (0.0, PITCH_LENGTH - PENALTY_DEPTH):
        _pitch_rect(
            ax, Rectangle, left, penalty_y, PENALTY_DEPTH, PENALTY_WIDTH,
            vertical,
            fill=False,
            edgecolor=line["color"],
            linewidth=line["linewidth"],
            zorder=line["zorder"],
        )
    for left in (0.0, PITCH_LENGTH - GOAL_AREA_DEPTH):
        _pitch_rect(
            ax, Rectangle, left, goal_area_y, GOAL_AREA_DEPTH, GOAL_AREA_WIDTH,
            vertical,
            fill=False,
            edgecolor=line["color"],
            linewidth=line["linewidth"],
            zorder=line["zorder"],
        )

    # Penalty spots and arcs.
    for spot_x in (PENALTY_SPOT_X, PITCH_LENGTH - PENALTY_SPOT_X):
        _pitch_circle(
            ax, Circle, (spot_x, PITCH_WIDTH / 2.0), 0.3, vertical,
            facecolor=color,
            edgecolor="none",
            zorder=spot_zorder,
        )

    arc_angle = 53.13
    _pitch_arc(
        ax, Arc, (PENALTY_SPOT_X, PITCH_WIDTH / 2.0),
        2 * CENTER_CIRCLE_RADIUS, 2 * CENTER_CIRCLE_RADIUS,
        -arc_angle, arc_angle, vertical,
        edgecolor=line["color"],
        linewidth=line["linewidth"],
        zorder=line["zorder"],
    )
    _pitch_arc(
        ax, Arc, (PITCH_LENGTH - PENALTY_SPOT_X, PITCH_WIDTH / 2.0),
        2 * CENTER_CIRCLE_RADIUS, 2 * CENTER_CIRCLE_RADIUS,
        180.0 - arc_angle, 180.0 + arc_angle, vertical,
        edgecolor=line["color"],
        linewidth=line["linewidth"],
        zorder=line["zorder"],
    )

    # Corner arcs.
    corners = (
        (0.0, 0.0, 0.0, 90.0),
        (PITCH_LENGTH, 0.0, 90.0, 180.0),
        (0.0, PITCH_WIDTH, 270.0, 360.0),
        (PITCH_LENGTH, PITCH_WIDTH, 180.0, 270.0),
    )
    for corner_x, corner_y, theta1, theta2 in corners:
        _pitch_arc(
            ax, Arc, (corner_x, corner_y),
            2 * CORNER_RADIUS, 2 * CORNER_RADIUS,
            theta1, theta2, vertical,
            edgecolor=line["color"],
            linewidth=line["linewidth"],
            zorder=line["zorder"],
        )


def _draw_pitch(ax: Any, Rectangle: Any, Circle: Any, Arc: Any) -> None:
    """Draw a white pitch with standard markings, 105 x 68 metres."""
    _draw_pitch_background(ax, Rectangle)
    _draw_pitch_markings(ax, Rectangle, Circle, Arc)


def _soften_colormap(matplotlib: Any, cmap_name: str, strength: float) -> Any:
    """Blend a colormap toward white to soften the heatmap colour intensity."""
    from matplotlib.colors import ListedColormap

    strength = max(0.0, min(1.0, float(strength)))
    base = matplotlib.colormaps[cmap_name]
    count = 256
    colors = []
    for index in range(count):
        red, green, blue, alpha = base(index / (count - 1))
        colors.append(
            (
                red + (1.0 - red) * (1.0 - strength),
                green + (1.0 - green) * (1.0 - strength),
                blue + (1.0 - blue) * (1.0 - strength),
                alpha,
            )
        )
    return ListedColormap(colors, name=f"{cmap_name}_soft")


def draw_xthreat_surfaces(
    surfaces: Dict[str, "np.ndarray"],
    path: Path,
    viz: Dict[str, Any],
    shots: Optional[Dict[str, Dict[str, Sequence[Tuple[float, float]]]]] = None,
) -> bool:
    """Draw one xThreat heatmap panel per surface on football-pitch panels.

    ``surfaces`` maps a panel label (the team's display name) to one value per
    tile (``PitchMeta.x * PitchMeta.y``). The label is the panel title. Tiles
    are drawn on a 105 x 68 pitch, all
    panels share one 0..max colour scale and one ``xThreat`` colour bar so they
    can be compared side by side.

    ``shots`` optionally maps the same panel labels to
    ``{"goals": [(x, y), ...], "misses": [(x, y), ...]}`` in the model's
    attack-right 0-100 coordinates: scored shots are drawn as ``O`` and shots
    without a goal as ``X`` on top of the heatmap.

    Returns ``False`` when there is nothing to draw.
    """
    if not surfaces:
        return False

    try:
        matplotlib = _setup_matplotlib()
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        from matplotlib.patches import Arc, Circle, Rectangle
        from matplotlib.ticker import FormatStrFormatter
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "matplotlib is required for visualization; install it with "
            "`pip install matplotlib` (or add it to requirements.txt)."
        ) from exc

    _configure_matplotlib_fonts(matplotlib)

    grids = {
        label: np.asarray(surface, dtype=float).reshape(PitchMeta.y, PitchMeta.x)
        for label, surface in surfaces.items()
    }
    cmap_name = str(viz.get("xthreat_cmap", "coolwarm"))
    cmap = matplotlib.colormaps[cmap_name]
    alpha = float(viz.get("xthreat_alpha", 0.9))
    panel_width = float(viz.get("xthreat_panel_width", 5.6))
    panel_height = float(viz.get("xthreat_panel_height", 4.2))
    shot_size = float(viz.get("xthreat_shot_size", 80.0))
    shot_linewidth = float(viz.get("xthreat_shot_linewidth", 1.8))
    shot_halo = float(viz.get("xthreat_shot_halo", 0.8))
    goal_color = str(viz.get("xthreat_goal_color", "#e41a1c"))
    miss_color = str(viz.get("xthreat_miss_color", "#ffd400"))

    values = [float(grid.max()) for grid in grids.values() if grid.size]
    vmax = float(viz.get("xthreat_vmax") or (max(values) if values else 1.0))
    vmax = vmax if vmax > 0.0 else 1.0

    fig, axes = plt.subplots(
        ncols=len(grids),
        figsize=(panel_width * len(grids) + 1.2, panel_height),
        squeeze=False,
    )
    axes = axes[0]

    x_edges = np.linspace(0.0, PITCH_LENGTH, PitchMeta.x + 1)
    y_edges = np.linspace(0.0, PITCH_WIDTH, PitchMeta.y + 1)
    mesh = None
    legend_handles = []
    for ax, (label, grid) in zip(axes, grids.items()):
        _draw_pitch_background(ax, Rectangle, colors=("#2f8f3f", "#389c4b"))
        mesh = ax.pcolormesh(
            x_edges,
            y_edges,
            grid,
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
            shading="flat",
            alpha=alpha,
            zorder=1.5,
        )
        _draw_pitch_markings(ax, Rectangle, Circle, Arc, zorder=3.0, color="white")

        panel_shots = (shots or {}).get(label, {})
        for key, marker, legend_label in (
            ("goals", "o", tr("进球", "Goals")),
            ("misses", "x", tr("未进球", "No goal")),
        ):
            coordinates = panel_shots.get(key) or []
            if not coordinates:
                continue
            xs, ys = zip(*(_normalized_to_metres(coord) for coord in coordinates))
            if marker == "o":
                style = {"facecolors": "none", "edgecolors": goal_color}
                halo_style = {"facecolors": "none", "edgecolors": "white"}
            else:
                style = {"c": miss_color}
                halo_style = {"c": "white"}
            # A slightly thicker white copy underneath gives each marker a
            # white outline, so it stays readable on any tile colour.
            ax.scatter(
                xs,
                ys,
                s=shot_size,
                marker=marker,
                linewidths=shot_linewidth + 2.0 * shot_halo,
                zorder=4.4,
                **halo_style,
            )
            ax.scatter(
                xs,
                ys,
                s=shot_size,
                marker=marker,
                linewidths=shot_linewidth,
                zorder=4.5,
                label=legend_label,
                **style,
            )
        handles, labels = ax.get_legend_handles_labels()
        if handles and not legend_handles:
            legend_handles = handles

        ax.set_xlim(-2.0, PITCH_LENGTH + 2.0)
        ax.set_ylim(PITCH_WIDTH + 2.0, -2.0)
        ax.set_aspect("equal")
        ax.axis("off")

    if legend_handles:
        axes[0].legend(
            handles=legend_handles,
            loc="lower left",
            fontsize=8,
            framealpha=0.9,
            facecolor="white",
            edgecolor="#d1d5db",
            labelcolor="#111827",
        )

    if mesh is not None:
        colorbar = fig.colorbar(
            mesh,
            ax=list(axes) if len(axes) > 1 else axes[0],
            orientation="vertical",
            fraction=0.032,
            pad=0.015,
            shrink=0.65,
            norm=Normalize(0.0, vmax),
        )
        colorbar.set_label(tr("预期威胁", "xThreat"), fontsize=11)
        colorbar.ax.tick_params(labelsize=9.5)
        colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(viz.get("dpi", 150)), bbox_inches="tight")
    plt.close(fig)
    return True


def _pass_density(
    points: Sequence[Tuple[float, float]], sigma: float, cell: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Summed Gaussian density on the 105 x 68 grid and metric coordinates."""
    coordinates = np.asarray(
        [_normalized_to_metres(point) for point in points], dtype=float
    )
    grid_x = np.linspace(0.0, PITCH_LENGTH, int(round(PITCH_LENGTH / cell)) + 1)
    grid_y = np.linspace(0.0, PITCH_WIDTH, int(round(PITCH_WIDTH / cell)) + 1)
    mesh_x, mesh_y = np.meshgrid(grid_x, grid_y)
    density = np.zeros_like(mesh_x)
    two_sigma_sq = 2.0 * sigma * sigma
    for x, y in coordinates:
        density += np.exp(
            -((mesh_x - x) ** 2 + (mesh_y - y) ** 2) / two_sigma_sq
        )
    return density, coordinates


def pass_density_peak(
    points: Sequence[Tuple[float, float]],
    sigma: float = 4.0,
    cell: float = 0.25,
) -> float:
    """Peak of the summed unit-Gaussian density for these pass points.

    Each pass contributes one unit-height Gaussian, so the peak is the number
    of passes effectively stacked at the densest spot (1.0 for an isolated
    pass). Callers collect the maximum across a family of figures to share
    one colour scale.
    """
    if not points:
        return 0.0
    if sigma <= 0.0 or cell <= 0.0:
        raise ValueError("sigma and cell must be > 0.")
    density, _ = _pass_density(points, sigma, cell)
    return float(density.max())


def _heatmap_rgba(
    points: Sequence[Tuple[float, float]],
    viz: Dict[str, Any],
    vmax: Optional[float],
    peak_alpha: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """RGBA wash of the summed Gaussian pass density and the plotted points."""
    _setup_matplotlib()
    import matplotlib.pyplot as plt

    sigma = float(viz.get("pass_heatmap_sigma", 4.0))
    cell = float(viz.get("pass_heatmap_cell", 0.25))
    cmap_name = str(viz.get("pass_heatmap_cmap", "jet"))
    gamma = float(viz.get("pass_heatmap_gamma", 0.55))
    if peak_alpha is None:
        peak_alpha = float(viz.get("pass_heatmap_alpha", 0.55))
    if sigma <= 0.0 or cell <= 0.0:
        raise ValueError("pass_heatmap_sigma and pass_heatmap_cell must be > 0.")
    density, coordinates = _pass_density(points, sigma, cell)
    peak = float(density.max())
    if peak <= 0.0:
        return None, None
    scale = float(vmax) if vmax is not None else peak
    if scale <= 0.0:
        raise ValueError("vmax must be > 0.")
    raw = np.clip(density / scale, 0.0, 1.0)
    normalised = np.minimum(raw ** gamma, 0.88)
    rgba = plt.get_cmap(cmap_name)(normalised)
    rgba[..., 3] = peak_alpha * np.clip(raw / 0.06, 0.0, 1.0) ** 0.6
    return rgba, coordinates


def _draw_heatmap_layer(ax: Any, rgba: np.ndarray, vertical: bool) -> None:
    """Place the heatmap wash under the markings on a pitch axes."""
    if vertical:
        image = rgba.transpose(1, 0, 2)[::-1]
        extent = (0.0, PITCH_WIDTH, PITCH_LENGTH, 0.0)
    else:
        image = rgba
        extent = (0.0, PITCH_LENGTH, PITCH_WIDTH, 0.0)
    ax.imshow(
        image,
        extent=extent,
        origin="upper",
        interpolation="bilinear",
        zorder=1.0,
    )


def draw_pass_heatmap(
    points: Sequence[Tuple[float, float]],
    path: Path,
    viz: Dict[str, Any],
    title: str = "",
    vmax: Optional[float] = None,
    point_colors: Optional[Sequence[str]] = None,
    point_sizes: Optional[Sequence[float]] = None,
    point_edgecolors: Optional[Sequence[str]] = None,
) -> bool:
    """Draw a Gaussian pass-density heatmap for one player's pass points.

    ``points`` are the model's attack-right 0-100 coordinates: pass origins
    for passes made (``out``), pass destinations for passes received (``in``).
    Each point is smeared with an independent isotropic Gaussian of
    ``pass_heatmap_sigma`` metres (default 4.0) and the densities are summed.

    The density is drawn as a rainbow wash (``pass_heatmap_cmap``, ``jet`` by
    default: dark blue -> cyan -> green -> yellow -> orange -> red) on a white
    105 x 68 pitch with dark grey markings. A gamma curve
    (``pass_heatmap_gamma``, 0.55) lifts low and mid densities so each Gaussian
    paints a broad wash; the opacity ramps from the white background at zero
    density to a softened peak (``pass_heatmap_alpha``, 0.55) at meaningful
    density, so the Gaussian tails fade smoothly into the pitch instead of
    ending on a hard mask.

    ``vmax`` is the density value mapped to full colour. Pass one shared value
    over a whole family of figures (computed with ``pass_density_peak``) so
    every figure shares one scale and the same pass density always shades the
    same way; when omitted the figure is normalised to its own peak. Each raw
    pass point is marked with a white dot: the origins for ``out``, the
    destinations for ``in``. Set ``pass_heatmap_show_points`` to ``False`` to
    hide them.

    The figure is portrait by default (``pass_heatmap_vertical``, ``True``):
    the pitch is turned 90 degrees so the attacking goal is at the top and
    play reads upward, which suits a report column. Set it to ``False`` for
    the landscape pitch. Returns ``False`` when there is nothing to draw.
    """
    if not points:
        return False

    try:
        matplotlib = _setup_matplotlib()
        import matplotlib.pyplot as plt
        from matplotlib.patches import Arc, Circle, Rectangle
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "matplotlib is required for visualization; install it with "
            "`pip install matplotlib` (or add it to requirements.txt)."
        ) from exc

    _configure_matplotlib_fonts(matplotlib)

    show_points = bool(viz.get("pass_heatmap_show_points", True))
    # Portrait, attacking goal at the top, is the default so the figure drops
    # into a report column without shrinking the pitch.
    vertical = bool(viz.get("pass_heatmap_vertical", True))
    default_figsize = [5.0, 7.6] if vertical else [7.6, 5.0]
    figsize = tuple(viz.get("pass_heatmap_figsize", default_figsize))
    dpi = int(viz.get("dpi", 150))
    rgba, coordinates = _heatmap_rgba(points, viz, vmax)
    if rgba is None:
        return False

    if vertical:
        plot_x = coordinates[:, 1]
        plot_y = PITCH_LENGTH - coordinates[:, 0]
        xlim = (0.0, PITCH_WIDTH)
        ylim = (PITCH_LENGTH, 0.0)
    else:
        plot_x = coordinates[:, 0]
        plot_y = coordinates[:, 1]
        xlim = (0.0, PITCH_LENGTH)
        ylim = (PITCH_WIDTH, 0.0)

    fig, ax = plt.subplots(figsize=figsize)
    _draw_pitch_background(
        ax, Rectangle, colors=PASS_HEATMAP_PITCH, vertical=vertical
    )
    _draw_heatmap_layer(ax, rgba, vertical)
    _draw_pitch_markings(
        ax, Rectangle, Circle, Arc, zorder=2.0, vertical=vertical
    )
    if show_points:
        point_count = len(plot_x)
        sizes = (
            list(point_sizes)
            if point_sizes is not None
            else [float(viz.get("pass_heatmap_point_size", 15.0))] * point_count
        )
        colors = (
            list(point_colors)
            if point_colors is not None
            else ["white"] * point_count
        )
        edges = (
            list(point_edgecolors)
            if point_edgecolors is not None
            else ["#1f2933"] * point_count
        )
        if not (len(sizes) == len(colors) == len(edges) == point_count):
            raise ValueError("point style sequences must match points length.")
        ax.scatter(
            plot_x,
            plot_y,
            s=sizes,
            c=colors,
            edgecolors=edges,
            linewidths=float(viz.get("pass_heatmap_point_linewidth", 0.7)),
            zorder=3.0,
        )

    # Crop to the pitch so the figure reads as a full-bleed pitch panel.
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")

    if title:
        ax.set_title(title, fontsize=13, color="#1f2933", pad=10)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return True


def draw_pass_matrix(
    matrix: np.ndarray,
    players: Sequence[str],
    path: Path,
    viz: Dict[str, Any],
    color: str = "#1a73e8",
    title: Optional[str] = None,
) -> bool:
    """Draw a pass-count matrix as a table-style PNG.

    Rows are the passing player and columns the receiving player, so cell
    ``(i, j)`` counts the passes player ``i`` made to player ``j``. The first
    column (row labels), the header row and the diagonal (self-passes) are
    filled with ``color``; every other cell shows its count, with zeros in a
    faint grey. ``color`` is normally the team's node colour, so the matrix
    matches that team's network figure.

    Returns ``False`` when there are no players (nothing is drawn).
    """
    values = np.asarray(matrix, dtype=float)
    labels = [str(player) for player in players]
    if not labels:
        return False
    if values.shape != (len(labels), len(labels)):
        raise ValueError(
            "matrix must be square and match the player list: "
            f"{values.shape} vs {len(labels)} players."
        )

    try:
        matplotlib = _setup_matplotlib()
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "matplotlib is required for visualization; install it with "
            "`pip install matplotlib` (or add it to requirements.txt)."
        ) from exc

    _configure_matplotlib_fonts(matplotlib, unicode_minus=False)

    name_width = float(viz.get("matrix_name_width", 2.0))
    cell_width = float(viz.get("matrix_cell_width", 1.15))
    row_height = 1.0
    header_height = 1.25
    scale = float(viz.get("matrix_scale", 0.42))
    font_size = float(viz.get("matrix_font_size", 9.0))
    title_size = float(viz.get("matrix_title_font_size", 13.0))

    header_bg = str(color)
    cell_bg = "#ffffff"
    stripe_bg = "#fbfcfe"
    cell_color = "#22303c"
    zero_color = "#d3dae3"
    grid_color = "#e6ecf3"

    count = len(labels)
    total_width = name_width + cell_width * count
    total_height = header_height + row_height * count
    title_height = 0.9 if title else 0.0

    fig = plt.figure(
        figsize=(total_width * scale, (total_height + title_height) * scale)
    )
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, total_width)
    ax.set_ylim(0.0, total_height + title_height)
    ax.axis("off")

    header_bottom = total_height - header_height

    # Corner cell above the coloured player column.
    ax.add_patch(
        Rectangle(
            (0.0, header_bottom),
            name_width,
            header_height,
            facecolor=header_bg,
            edgecolor="none",
            zorder=1,
        )
    )
    ax.text(
        0.12,
        header_bottom + header_height / 2.0,
        tr("↓ 出球方\n→ 接球方", "↓ Passes from\n→ Passes to"),
        ha="left",
        va="center",
        color="white",
        fontsize=font_size * 0.9,
        fontweight="bold",
        linespacing=1.25,
        zorder=3,
    )
    for column, label in enumerate(labels):
        x = name_width + column * cell_width
        ax.add_patch(
            Rectangle(
                (x, header_bottom),
                cell_width,
                header_height,
                facecolor=header_bg,
                edgecolor="white",
                linewidth=0.7,
                zorder=1,
            )
        )
        ax.text(
            x + cell_width / 2.0,
            header_bottom + header_height / 2.0,
            label,
            ha="center",
            va="center",
            color="white",
            fontsize=font_size,
            fontweight="bold",
            zorder=3,
        )

    for row, label in enumerate(labels):
        y = header_bottom - (row + 1) * row_height
        band = stripe_bg if row % 2 else cell_bg
        ax.add_patch(
            Rectangle(
                (0.0, y),
                name_width,
                row_height,
                facecolor=header_bg,
                edgecolor="none",
                zorder=1,
            )
        )
        ax.text(
            name_width - 0.14,
            y + row_height / 2.0,
            label,
            ha="right",
            va="center",
            color="white",
            fontsize=font_size,
            fontweight="bold",
            zorder=3,
        )
        for column in range(count):
            x = name_width + column * cell_width
            if row == column:
                ax.add_patch(
                    Rectangle(
                        (x, y),
                        cell_width,
                        row_height,
                        facecolor=header_bg,
                        edgecolor="white",
                        linewidth=0.7,
                        zorder=2,
                    )
                )
                continue
            ax.add_patch(
                Rectangle(
                    (x, y),
                    cell_width,
                    row_height,
                    facecolor=band,
                    edgecolor="none",
                    zorder=1,
                )
            )
            value = values[row, column]
            rounded = round(float(value))
            text = (
                str(int(rounded))
                if abs(value - rounded) < 1e-9
                else f"{value:.3g}"
            )
            ax.text(
                x + cell_width / 2.0,
                y + row_height / 2.0,
                text,
                ha="center",
                va="center",
                color=cell_color if value else zero_color,
                fontsize=font_size,
                zorder=3,
            )

    # Faint grid over the count cells; the coloured label column stays solid.
    for row in range(count + 1):
        y = header_bottom - row * row_height
        ax.plot(
            [name_width, total_width],
            [y, y],
            color=grid_color,
            linewidth=0.5,
            zorder=2.5,
        )
    for column in range(count + 1):
        x = name_width + column * cell_width
        ax.plot(
            [x, x],
            [0.0, header_bottom],
            color=grid_color,
            linewidth=0.5,
            zorder=2.5,
        )

    if title:
        ax.text(
            total_width / 2.0,
            total_height + title_height / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color="#1f2933",
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path, dpi=int(viz.get("dpi", 150)), facecolor="white", bbox_inches="tight"
    )
    plt.close(fig)
    return True


def _boxes_overlap(a: Tuple[float, float, float, float],
                   b: Tuple[float, float, float, float]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _add_point_label(ax, halo, text, x, y, default, fontsize,
                     weight="normal", color="#1f2933"):
    """Create one offset point label; returns ``(text_artist, default_offset)``."""
    label = ax.annotate(
        text,
        xy=(float(x), float(y)),
        xytext=default,
        textcoords="offset points",
        fontsize=fontsize,
        fontweight=weight,
        color=color,
        ha="center",
        va="center",
        zorder=4,
    )
    label.set_path_effects(halo)
    return label, default


def _make_label_placer(fig, ax, xs, ys, marker_size, dpi, obstacle_points=None):
    """Return ``place(labels, candidates)`` for a scatter's point labels.

    Each label takes the first offset that clears every marker and every
    label placed before it, so crowded clusters stay readable without a
    legend. ``labels`` is a list of ``(text_artist, default_offset)``.
    ``obstacle_points`` is an optional sequence of ``(x, y)`` data points
    (for example samples of a drawn line) that labels must clear too.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    radius_px = np.sqrt(marker_size) / 2.0 * dpi / 72.0
    occupied = []
    for x, y in zip(xs, ys):
        px, py = ax.transData.transform((x, y))
        occupied.append(
            (px - radius_px - 1.0, py - radius_px - 1.0,
             px + radius_px + 1.0, py + radius_px + 1.0)
        )
    if obstacle_points:
        for x, y in obstacle_points:
            px, py = ax.transData.transform((x, y))
            occupied.append((px - 4.0, py - 4.0, px + 4.0, py + 4.0))

    def place(labels, candidates):
        for label, default in labels:
            box = None
            for dx, dy in candidates:
                label.set_position((dx, dy))
                extent = label.get_window_extent(renderer)
                candidate_box = (extent.x0 - 1.0, extent.y0 - 1.0,
                                 extent.x1 + 1.0, extent.y1 + 1.0)
                if not any(_boxes_overlap(candidate_box, other)
                           for other in occupied):
                    box = candidate_box
                    break
            if box is None:  # crowded: keep the default and allow the overlap
                label.set_position(default)
                extent = label.get_window_extent(renderer)
                box = (extent.x0 - 1.0, extent.y0 - 1.0,
                       extent.x1 + 1.0, extent.y1 + 1.0)
            occupied.append(box)

    return place


def draw_xg_xt_scatter(
    points: Sequence[Tuple[str, float, float, float]],
    path: Path,
    viz: Dict[str, Any],
    color: str = "#2f6db3",
    title: Optional[str] = None,
    x_label: str = tr("累计预期进球", "Cumulative xG"),
    y_label: str = tr("累计预期威胁", "Cumulative xThreat"),
) -> bool:
    """Scatter players by accumulated xG (x) against accumulated xT (y).

    ``points`` holds ``(player_id, xg, xt, penalty_xg)`` per player. The
    filled marker sits at the player's total xG. A player with penalty xG gets
    three extra cues: a muted ``pen <value>`` note by the filled marker, a
    second hollow marker with a dashed outline at the same xT but with the
    penalty xG removed (its open-play xG), a dashed connector between the two,
    and a muted ``open play`` note by the hollow marker. Labels are placed
    greedily in the first offset direction that does not collide with a marker
    or an earlier label, so no point needs a separate legend. ``color`` is
    normally the team's node colour, so the figure matches that team's network.

    Returns ``False`` when ``points`` is empty (nothing is drawn).
    """
    if not points:
        return False

    try:
        matplotlib = _setup_matplotlib()
        import matplotlib.patheffects as path_effects
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "matplotlib is required for visualization; install it with "
            "`pip install matplotlib` (or add it to requirements.txt)."
        ) from exc

    _configure_matplotlib_fonts(matplotlib)

    dpi = int(viz.get("dpi", 150))
    marker_size = float(viz.get("xg_xt_marker_size", 150.0))
    label_size = float(viz.get("xg_xt_label_size", 10.0))
    ink = "#1f2933"
    muted = "#5b6773"

    xs = np.array([point[1] for point in points], dtype=float)
    ys = np.array([point[2] for point in points], dtype=float)

    fig, ax = plt.subplots(
        figsize=viz.get("xg_xt_figsize", (9.6, 7.2)), dpi=dpi
    )
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.grid(True, color="#e6ecf3", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c8d1dc")
    ax.tick_params(colors=muted, labelsize=11)

    ax.scatter(
        xs,
        ys,
        s=marker_size,
        color=color,
        edgecolor="white",
        linewidth=1.5,
        zorder=3,
    )

    # Players with a penalty: a second, hollow dashed marker at the same xT
    # but with the penalty xG removed, joined to the filled total-xG marker.
    penalty_targets = [
        (total_xg, xt, total_xg - penalty_xg)
        for _player, total_xg, xt, penalty_xg in points
        if penalty_xg > 0.0
    ]
    for total_xg, xt, open_xg in penalty_targets:
        ax.plot(
            [open_xg, total_xg],
            [xt, xt],
            color="#9aa7b4",
            linestyle=(0, (3, 3)),
            linewidth=1.1,
            zorder=2,
        )
        ax.scatter(
            [open_xg],
            [xt],
            s=marker_size,
            facecolor="white",
            edgecolor=color,
            linewidth=1.6,
            linestyle="--",
            zorder=3,
        )

    ax.set_xlabel(x_label, fontsize=13, color=ink)
    ax.set_ylabel(y_label, fontsize=13, color=ink)
    if title:
        ax.set_title(title, fontsize=15, fontweight="bold", color=ink, pad=14)

    x_max = float(xs.max()) if float(xs.max()) > 0.0 else 1.0
    y_max = float(ys.max()) if float(ys.max()) > 0.0 else 1.0
    ax.set_xlim(-x_max * 0.06, x_max * 1.12)
    ax.set_ylim(-y_max * 0.06, y_max * 1.12)

    halo = [path_effects.withStroke(linewidth=3.0, foreground="white")]

    number_labels = [
        _add_point_label(ax, halo, str(player), xg, xt, (9.0, 8.0),
                         label_size, "bold")
        for player, xg, xt, _penalty_xg in points
    ]
    penalty_labels = [
        _add_point_label(ax, halo,
                         tr(f"点球 {penalty_xg:.2f}", f"pen {penalty_xg:.2f}"),
                         xg, xt, (0.0, -18.0), label_size - 1.5, "normal", muted)
        for _player, xg, xt, penalty_xg in points
        if penalty_xg > 0.0
    ]
    open_play_labels = [
        _add_point_label(ax, halo, tr("运动战", "open play"), open_xg, xt, (0.0, -17.0),
                         label_size - 1.5, "normal", muted)
        for _total_xg, xt, open_xg in penalty_targets
    ]

    marker_xs = np.concatenate(
        [xs, np.array([target[2] for target in penalty_targets], dtype=float)]
    )
    marker_ys = np.concatenate(
        [ys, np.array([target[1] for target in penalty_targets], dtype=float)]
    )
    place = _make_label_placer(fig, ax, marker_xs, marker_ys, marker_size, dpi)
    place(
        number_labels,
        [
            (9.0, 8.0), (9.0, -9.0), (-9.0, 8.0), (-9.0, -9.0),
            (9.0, 0.0), (-9.0, 0.0), (0.0, 13.0), (0.0, -13.0),
            (16.0, 16.0), (-16.0, 16.0), (16.0, -16.0), (-16.0, -16.0),
        ],
    )
    place(
        penalty_labels,
        [
            (0.0, -18.0), (0.0, 18.0), (22.0, -15.0), (-22.0, -15.0),
            (22.0, 15.0), (-22.0, 15.0), (34.0, 0.0), (-34.0, 0.0),
            (0.0, -29.0), (0.0, 29.0),
        ],
    )
    place(
        open_play_labels,
        [
            (0.0, -17.0), (0.0, 17.0), (0.0, -28.0), (0.0, 28.0),
            (26.0, -12.0), (-26.0, -12.0), (26.0, 12.0), (-26.0, 12.0),
            (38.0, 0.0), (-38.0, 0.0),
        ],
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return True


def draw_xt_in_out_scatter(
    points: Sequence[Tuple[str, float, float]],
    path: Path,
    viz: Dict[str, Any],
    color: str = "#2f6db3",
    title: Optional[str] = None,
) -> bool:
    """Scatter players by xT out (x) against xT in (y).

    ``points`` holds ``(player_id, xt_in, xt_out)`` per player. A faint dashed
    diagonal marks ``xT out == xT in`` (unlabelled, no legend): a player above
    it received more threat from teammates' passes than he created himself,
    one below created more than he received. Both axes share one range so the comparison
    is direct. Every point is labelled with the player number, placed greedily
    so labels do not collide with markers or each other. ``color`` is normally
    the team's node colour.

    Returns ``False`` when ``points`` is empty (nothing is drawn).
    """
    if not points:
        return False

    try:
        matplotlib = _setup_matplotlib()
        import matplotlib.patheffects as path_effects
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "matplotlib is required for visualization; install it with "
            "`pip install matplotlib` (or add it to requirements.txt)."
        ) from exc

    _configure_matplotlib_fonts(matplotlib)

    dpi = int(viz.get("dpi", 150))
    marker_size = float(viz.get("xg_xt_marker_size", 150.0))
    label_size = float(viz.get("xg_xt_label_size", 10.0))
    ink = "#1f2933"
    muted = "#5b6773"

    xs = np.array([point[2] for point in points], dtype=float)
    ys = np.array([point[1] for point in points], dtype=float)

    fig, ax = plt.subplots(
        figsize=viz.get("xg_xt_figsize", (9.6, 7.2)), dpi=dpi
    )
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.grid(True, color="#e6ecf3", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c8d1dc")
    ax.tick_params(colors=muted, labelsize=11)

    span = max(float(xs.max()), float(ys.max()), 1e-9)
    low, high = -span * 0.06, span * 1.12
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    # Equality reference: xT out == xT in. No label and no legend entry.
    # (x is xT out, y is xT in; below the line xT in > xT out.)
    ax.plot(
        [low, high],
        [low, high],
        linestyle=(0, (5, 4)),
        linewidth=1.2,
        color="#9aa7b4",
        zorder=1,
    )

    ax.scatter(
        xs,
        ys,
        s=marker_size,
        color=color,
        edgecolor="white",
        linewidth=1.5,
        zorder=3,
    )

    ax.set_xlabel(tr("累计出球预期威胁（传球 + 带球）",
                     "Cumulative xT out (passes + dribbles)"),
                  fontsize=13, color=ink)
    ax.set_ylabel(tr("累计接球预期威胁（队友传球）",
                     "Cumulative xT in (teammate passes)"),
                  fontsize=13, color=ink)
    if title:
        ax.set_title(title, fontsize=15, fontweight="bold", color=ink, pad=14)

    halo = [path_effects.withStroke(linewidth=3.0, foreground="white")]
    labels = [
        _add_point_label(ax, halo, str(player), xt_out, xt_in, (9.0, 8.0),
                         label_size, "bold")
        for player, xt_in, xt_out in points
    ]
    place = _make_label_placer(fig, ax, xs, ys, marker_size, dpi)
    place(
        labels,
        [
            (9.0, 8.0), (9.0, -9.0), (-9.0, 8.0), (-9.0, -9.0),
            (9.0, 0.0), (-9.0, 0.0), (0.0, 13.0), (0.0, -13.0),
            (16.0, 16.0), (-16.0, 16.0), (16.0, -16.0), (-16.0, -16.0),
        ],
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return True


def _goal_clock(minute: float) -> str:
    """Match clock ``MM.SS`` as ``MM:SS`` (``28.45`` -> ``28:45``)."""
    minutes = int(minute)
    seconds = int(round((minute - minutes) * 100.0))
    if seconds >= 60:
        minutes += 1
        seconds -= 60
    return f"{minutes:02d}:{seconds:02d}"


def draw_xg_race(
    curves: Dict[str, Sequence[Tuple[float, float]]],
    goals: Sequence[Tuple[float, float, str, bool]],
    path: Path,
    viz: Dict[str, Any],
    title: Optional[str] = None,
    color_map: Optional[Dict[str, str]] = None,
    halftime: Optional[float] = None,
    match_end: Optional[float] = None,
    split_at: Optional[float] = None,
) -> bool:
    """Draw each team's cumulative xG against the match clock (a race chart).

    ``curves`` maps a team id to its time-ordered ``(minute, cumulative xG)``
    points and is drawn as a step line, because the total only moves at a
    shot. ``goals`` holds ``(minute, cumulative xG, team, is_penalty)`` for
    every goal: a yellow circle (the goal colour, not the team colour), or a
    yellow square when the goal was a penalty, so the fixed 0.75 xG a penalty
    adds is never read as open play. Each goal also drops a dashed line to the
    x axis, and its match clock (``MM:SS``) is written next to the mark, placed
    so it clears both step lines. Each line is direct-labelled at its end with
    the final total and listed in the legend.
    A dashed vertical line marks half-time when ``halftime`` is given; the
    clock runs to ``match_end``. Both axes start at zero; the y axis is never
    a second scale.

    Returns ``False`` when ``curves`` is empty (nothing is drawn).
    """
    if not curves:
        return False

    try:
        matplotlib = _setup_matplotlib()
        import matplotlib.patheffects as path_effects
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "matplotlib is required for visualization; install it with "
            "`pip install matplotlib` (or add it to requirements.txt)."
        ) from exc

    _configure_matplotlib_fonts(matplotlib)

    dpi = int(viz.get("dpi", 300))
    ink = "#1f2933"
    muted = "#5b6773"
    grid = "#e6ecf3"
    spine = "#c8d1dc"
    penalty_fill = "#f2b705"
    penalty_edge = "#6b4a00"

    palette = dict(DEFAULT_NODE_COLORS)
    if color_map:
        palette.update(color_map)

    def team_color(team: str) -> str:
        return palette.get(str(team), DEFAULT_NODE_COLOR)

    sorted_teams = sorted(curves)
    x_max = (
        float(match_end)
        if match_end
        else max(
            (point[0] for points in curves.values() for point in points),
            default=0.0,
        )
    )
    x_max = max(x_max, 1.0)
    split_active = split_at is not None and 0.0 < split_at < x_max
    y_max = max(
        (point[1] for points in curves.values() for point in points),
        default=0.0,
    )
    y_max = max(y_max, 1.0)

    fig, ax = plt.subplots(
        figsize=viz.get("xg_race_figsize", (13.0, 7.0)), dpi=dpi
    )
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Room to the right for the end labels, and above for the penalty notes.
    ax.set_xlim(0.0, x_max + max(3.0, x_max * 0.10))
    ax.set_ylim(0.0, y_max * 1.16)
    if split_active:
        first_ticks = np.arange(0.0, split_at + 1e-9, 15.0)
        second_ticks = np.arange(0.0, x_max - split_at + 1e-9, 15.0)
        tick_positions = [*first_ticks, *(split_at + second_ticks)]
        tick_labels = [
            f"{int(round(value)):02d}:00"
            for value in [*first_ticks, *second_ticks]
        ]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels)
    else:
        ax.set_xticks(np.arange(0.0, x_max + 1.0, 15.0))

    ax.grid(True, axis="both", color=grid, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(spine)
    ax.tick_params(colors=muted, labelsize=11)

    if halftime is not None and 0.0 < halftime < x_max:
        ax.axvline(
            halftime,
            color=spine,
            linewidth=1.0,
            linestyle=(0, (4, 4)),
            zorder=1,
        )
        ax.text(
            halftime + x_max * 0.006,
            y_max * 1.14,
            tr(f"中场 {_goal_clock(halftime)}", f"HT {_goal_clock(halftime)}"),
            color=muted,
            fontsize=9.5,
            ha="left",
            va="top",
        )

    if split_active:
        ax.axvline(
            split_at,
            color="#374151",
            linewidth=1.4,
            linestyle=(0, (6, 4)),
            zorder=2,
        )
        ax.text(
            split_at - x_max * 0.008,
            y_max * 1.14,
            tr("第一场", "Match 1"),
            color=ink,
            fontsize=10.5,
            fontweight="bold",
            ha="right",
            va="top",
        )
        ax.text(
            split_at + x_max * 0.008,
            y_max * 1.14,
            tr("第二场（00:00 开始）", "Match 2 (from 00:00)"),
            color=ink,
            fontsize=10.5,
            fontweight="bold",
            ha="left",
            va="top",
        )

    for team in sorted_teams:
        points = curves[team]
        ax.step(
            [point[0] for point in points],
            [point[1] for point in points],
            where="post",
            color=team_color(team),
            linewidth=2.4,
            solid_joinstyle="round",
            zorder=3,
        )

    ordered_goals = sorted(goals, key=lambda goal: goal[0])
    for minute, value, team, is_penalty in ordered_goals:
        # Every goal drops a dashed line to the clock so the time can be read
        # off the x axis.
        ax.vlines(
            minute,
            0.0,
            value,
            color="#9aa7b4",
            linewidth=1.0,
            linestyle=(0, (4, 3)),
            zorder=2,
        )
        if is_penalty:
            # Penalties are squares; the legend names the shape. No note is
            # drawn beside the mark.
            ax.scatter(
                [minute],
                [value],
                s=110,
                marker="s",
                color=penalty_fill,
                edgecolor=penalty_edge,
                linewidth=1.2,
                zorder=6,
            )
        else:
            # Open-play goals are circles in the goal colour (not the team
            # colour), so they read on both the line and the surface.
            ax.scatter(
                [minute],
                [value],
                s=85,
                marker="o",
                color=penalty_fill,
                edgecolor=penalty_edge,
                linewidth=1.2,
                zorder=5,
            )

    # Goal times sit next to their marks; the placer keeps the labels off the
    # markers, off each other and off both step lines.
    if ordered_goals:
        halo = [path_effects.withStroke(linewidth=3.0, foreground="white")]
        goal_labels = [
            _add_point_label(
                ax,
                halo,
                _goal_clock(
                    minute - split_at
                    if split_active and minute >= split_at
                    else minute
                ),
                minute,
                value,
                (10.0, 8.0),
                9.0,
                "bold",
                color=ink,
            )
            for minute, value, _team, _penalty in ordered_goals
        ]
        # Sample every drawn line (the flat runs and the vertical jumps) so a
        # label can never land on the curve it is annotating.
        line_points = []
        grid = np.arange(0.0, x_max + 1e-9, max(0.1, x_max / 1000.0))
        for points in curves.values():
            times = np.array([point[0] for point in points], dtype=float)
            values = np.array([point[1] for point in points], dtype=float)
            index = np.clip(
                np.searchsorted(times, grid, side="right") - 1,
                0,
                len(times) - 1,
            )
            line_points.extend(zip(grid, values[index]))
            for (start_t, start_v), (end_t, end_v) in zip(points, points[1:]):
                if start_v == end_v:
                    continue
                count = max(2, int(abs(end_v - start_v) / 0.02) + 1)
                line_points.extend(
                    (end_t, start_v + (end_v - start_v) * fraction)
                    for fraction in np.linspace(0.0, 1.0, count)
                )
        place = _make_label_placer(
            fig,
            ax,
            [goal[0] for goal in ordered_goals],
            [goal[1] for goal in ordered_goals],
            110.0,
            dpi,
            obstacle_points=line_points,
        )
        place(
            goal_labels,
            [
                (10.0, 8.0), (10.0, -10.0), (-10.0, 8.0), (-10.0, -10.0),
                (14.0, 0.0), (-14.0, 0.0), (0.0, 12.0), (0.0, -14.0),
                (18.0, 14.0), (-18.0, 14.0), (18.0, -14.0), (-18.0, -14.0),
            ],
        )

    # Direct labels at the line ends: a colour swatch then the ink text, so
    # identity never rests on colour alone.
    label_x = x_max + 1.0
    for team in sorted_teams:
        final = float(curves[team][-1][1])
        ax.plot(
            [x_max, label_x - 0.3],
            [final, final],
            color=team_color(team),
            linewidth=2.4,
            solid_capstyle="round",
            zorder=3,
        )
        ax.text(
            label_x,
            final,
            tr(f"{team_label(team)}  {final:.2f} 预期进球",
               f"{team_label(team)}  {final:.2f} xG"),
            color=ink,
            fontsize=11,
            fontweight="bold",
            ha="left",
            va="center",
        )

    handles = [
        Line2D(
            [],
            [],
            color=team_color(team),
            linewidth=2.4,
            label=tr(
                f"{team_label(team)}（{curves[team][-1][1]:.2f} 预期进球）",
                f"{team_label(team)} ({curves[team][-1][1]:.2f} xG)",
            ),
        )
        for team in sorted_teams
    ]
    handles.append(
        Line2D(
            [], [], linestyle="None", marker="o", markersize=8.5,
            markerfacecolor=penalty_fill, markeredgecolor=penalty_edge,
            markeredgewidth=1.0, label=tr("进球（运动战）", "Goals (open play)"),
        )
    )
    handles.append(
        Line2D(
            [], [], linestyle="None", marker="s", markersize=9.5,
            markerfacecolor=penalty_fill, markeredgecolor=penalty_edge,
            markeredgewidth=1.0, label=tr("点球进球", "Penalty goals"),
        )
    )
    legend = ax.legend(
        handles=handles,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#dfe6ee",
        framealpha=0.95,
        fontsize=10.5,
        borderpad=0.9,
        labelspacing=0.6,
    )
    for text in legend.get_texts():
        text.set_color(ink)

    ax.set_xlabel(
        tr("比赛时间（分:秒）", "Match time (MM:SS)")
        if split_active
        else tr("比赛时间（分钟）", "Match time (minutes)"),
        fontsize=13,
        color=ink,
    )
    ax.set_ylabel(
        tr("累计预期进球（两场）", "Cumulative xG (both matches)")
        if split_active
        else tr("累计预期进球", "Cumulative xG"),
        fontsize=13,
        color=ink,
    )
    if title:
        ax.set_title(title, fontsize=17, fontweight="bold", color=ink, pad=16)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return True


def _resolve_network_node_overlaps(ax, nodes, padding_px: float = 4.0):
    """Move smaller network nodes away from larger ones until discs clear.

    Mirrors the player-figure overlap resolver in match_analysis.py: nodes are
    dicts with ``x``/``y`` in data coordinates and ``size`` in scatter points
    squared. Larger nodes stay put; smaller ones are pushed along the line
    away from every already-placed node.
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
        for _ in range(80):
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


def draw_period_network(
    network: PeriodNetwork,
    path: Path,
    viz: Dict[str, Any],
) -> bool:
    """Draw ``network`` on a football pitch and save it to ``path``.

    Node position comes from the ``node_position`` viz option: ``"out"``
    (default) is the player's average pass start point in the window, ``"in"``
    is the average point where they received a pass. Node size grows with the
    total edge weight the player accumulated — passes made or xT added for
    ``out`` nodes, passes received or xT received for ``in`` nodes — relative
    to the team's largest accumulator. Edges are graded by weight against the
    team's other edges: the top quarter (``STRONG_EDGE_PERCENTILE``) are
    strong, the bottom 45% (``WEAK_EDGE_PERCENTILE``) are weak, and the rest
    are mid, with the opacity stepping down from strong to weak (1.0 / 0.6 /
    0.3). Line width is instead proportional to the edge's own value between
    ``EDGE_WIDTH_MIN`` and ``EDGE_WIDTH_MAX``, so the strongest connections
    stand out. Node sizes, edge widths, arrow/font sizes and the team colours
    are fixed here; ``viz`` only sets ``figsize``, ``dpi``, ``show_labels``
    and ``node_position``.

    Returns ``False`` when the window contains no players (nothing is drawn).
    """
    if not network.players:
        return False

    try:
        matplotlib = _setup_matplotlib()
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgba
        from matplotlib.patches import Arc, Circle, Rectangle
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "matplotlib is required for visualization; install it with "
            "`pip install matplotlib` (or add it to requirements.txt)."
        ) from exc

    _configure_matplotlib_fonts(matplotlib)

    figsize = tuple(viz.get("figsize", [20.0, 13.2]))
    dpi = int(viz.get("dpi", 300))
    node_size_base = 700.0
    node_size_scale = 250.0
    font_size = 15.0
    show_labels = bool(viz.get("show_labels", True))
    node_position = str(viz.get("node_position", "out")).strip().lower()
    node_position = NODE_POSITION_ALIASES.get(node_position, node_position)
    if node_position not in NODE_POSITIONS:
        raise ValueError(
            "node_position must be 'out' (average pass start point) or 'in' "
            f"(average point of received passes), got {node_position!r}."
        )
    # Team colour; DEFAULT_NODE_COLOR is the fallback for unlisted teams.
    node_color = str(
        DEFAULT_NODE_COLORS.get(str(network.team_id), DEFAULT_NODE_COLOR)
    )
    edge_color = DEFAULT_EDGE_COLOR

    fig, ax = plt.subplots(figsize=figsize)
    # Section 2 pitches use a white background with dark markings, and no
    # in-figure title: the report sub-subsection heading names the team and
    # period already.
    _draw_pitch_background(ax, Rectangle, colors=("#ffffff", "#ffffff"))
    _draw_pitch_markings(ax, Rectangle, Circle, Arc, zorder=2.0, color="#4b5563")

    source_positions = (
        network.receive_positions
        if node_position == "in"
        else network.positions
    )
    positions = {
        player: _normalized_to_metres(position)
        for player, position in source_positions.items()
    }
    # Node size encodes what the player accumulated under the configured edge
    # attribute: passes made / xT added for origin nodes, passes received / xT
    # received for receive nodes. Values are made relative to the team's
    # largest accumulator and share the pass-count size range, so both
    # attributes render at a comparable scale.
    if node_position == "in":
        accumulated = network.in_weights
        size_range = max(network.in_pass_counts.values(), default=0)
    else:
        accumulated = network.out_weights
        size_range = max(network.out_pass_counts.values(), default=0)
    max_accumulated = max(accumulated.values(), default=0.0)
    node_sizes = [
        node_size_base
        + node_size_scale
        * (
            (accumulated[player] / max_accumulated * size_range)
            if max_accumulated > 0.0
            else 0.0
        )
        for player in network.players
    ]

    edges = list(network.graph.edges(data=True))
    weights = [float(data["weight"]) for _, _, data in edges]

    # Grade each edge against the team's other edges in this network: top
    # quarter strong, bottom 45% weak, the rest mid. Ties at the strong cut
    # stay strong; only values strictly below the weak cut are weak.
    if weights:
        strong_cut = float(np.percentile(weights, STRONG_EDGE_PERCENTILE))
        weak_cut = float(np.percentile(weights, WEAK_EDGE_PERCENTILE))
    else:
        strong_cut = weak_cut = 0.0

    def _alpha(weight: float) -> float:
        if weight >= strong_cut:
            return STRONG_EDGE_ALPHA
        if weight < weak_cut:
            return WEAK_EDGE_ALPHA
        return MID_EDGE_ALPHA

    # Width is proportional to the edge's own value, so a link twice as strong
    # renders twice as thick (down to EDGE_WIDTH_MIN for the weakest link).
    max_weight = max(weights) if weights else 0.0
    if max_weight > 0.0:
        edge_widths = [
            EDGE_WIDTH_MIN
            + (EDGE_WIDTH_MAX - EDGE_WIDTH_MIN) * (weight / max_weight)
            for weight in weights
        ]
    else:
        edge_widths = [EDGE_WIDTH_MIN] * len(weights)
    base_rgba = to_rgba(edge_color)
    edge_colors = [(*base_rgba[:3], _alpha(weight)) for weight in weights]
    # Keep each arrow head proportional to its own line: "-|>" heads are
    # 0.2 x mutation_scale wide, so a thick edge still ends in a visible head.
    arrow_sizes = [6.0 + 5.0 * width for width in edge_widths]

    # Keep player discs clear of each other before drawing edges and nodes;
    # the same large-first push used by the section 3 player figures.
    ax.set_xlim(-2.0, PITCH_LENGTH + 2.0)
    ax.set_ylim(PITCH_WIDTH + 2.0, -2.0)
    ax.set_aspect("equal")
    ax.axis("off")
    network_nodes = [
        {
            "player": player,
            "x": float(positions[player][0]),
            "y": float(positions[player][1]),
            "size": float(size),
        }
        for player, size in zip(network.players, node_sizes)
        if player in positions
    ]
    _resolve_network_node_overlaps(ax, network_nodes)
    positions.update(
        {
            node["player"]: (node["x"], node["y"])
            for node in network_nodes
        }
    )

    import networkx as nx

    if edges:
        nx.draw_networkx_edges(
            network.graph,
            positions,
            ax=ax,
            width=edge_widths,
            edge_color=edge_colors,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=arrow_sizes,
            connectionstyle="arc3,rad=0.05",
            node_size=node_sizes,
        )

    nx.draw_networkx_nodes(
        network.graph,
        positions,
        ax=ax,
        node_size=node_sizes,
        node_color=node_color,
        edgecolors="white",
        linewidths=0.8,
        alpha=0.95,
    )
    if show_labels:
        nx.draw_networkx_labels(
            network.graph,
            positions,
            ax=ax,
            font_size=font_size,
            font_color="white",
            font_weight="bold",
        )

    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return True


def draw_player_pass_map(
    passes: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
    path: Path,
    viz: Dict[str, Any],
    color: str = DEFAULT_NODE_COLOR,
    title: str = "",
    dot_at_tail: bool = True,
    values: Optional[Sequence[float]] = None,
    value_vmax: Optional[float] = None,
    heatmap_points: Optional[Sequence[Tuple[float, float]]] = None,
    heatmap_vmax: Optional[float] = None,
    end_markers: bool = False,
) -> bool:
    """Draw one player's passes as individual arrows on a 105 x 68 pitch.

    ``passes`` holds one ``(origin, destination)`` pair per pass, in the
    model's attack-right 0-100 coordinates. Each pair becomes its own arrow in
    ``color`` from the real start point to the real end point of that pass,
    with no aggregation and no nodes, so repeated links between the same two
    players show as stacked arrows.

    ``values`` optionally gives each pass's accumulated xThreat gain, the
    value the pass contributes to the player's total. When present, every
    arrow is coloured by that value on a fixed scale (``0`` to
    ``value_vmax``, or the largest value when it is omitted): dark arrows for
    no gain, amber for mid-range gains and red for the largest ones. One scale
    is shared by every figure of a run, so a red arrow means the same thing in
    every player's map; values above ``value_vmax`` clamp to the top colour.
    ``viz`` sets the colour stops (``pass_map_value_colors``, dark -> amber ->
    red) and the opacity of coloured arrows (``pass_map_value_alpha``, 0.9).

    The player's own end of every arrow is marked with a dot: the tail (the
    pass origin) when ``dot_at_tail`` is true, for a figure of the passes they
    gave out; the head (the pass destination) when it is false, for a figure
    of the passes they received. The arrows keep the passer -> receiver
    direction in both figures. In the received view the arrow ends inside the
    dot's edge instead of its centre, so the head meets the marker that marks
    the player's end of the pass without a gap or being swallowed by it.

    The figure is portrait by default (``pass_map_vertical``, ``True``) on the
    same white pitch as the pass heatmaps: the pitch is turned 90 degrees so
    the attacking goal is at the top and play reads upward. Set it to
    ``False`` for the landscape pitch.

    ``viz`` sets ``figsize`` (``pass_map_figsize``, default 5 x 7.6 in
    portrait, 10 x 6.9 in landscape), ``dpi`` (default 150), the arrow opacity
    (``pass_map_arrow_alpha``, 0.6), line width (``pass_map_arrow_width``,
    1.8 pt) and head size (``pass_map_arrow_size``, 13.0). Returns ``False``
    when there is nothing to draw.
    """
    if not passes:
        return False

    try:
        matplotlib = _setup_matplotlib()
        import matplotlib.pyplot as plt
        from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "matplotlib is required for visualization; install it with "
            "`pip install matplotlib` (or add it to requirements.txt)."
        ) from exc

    _configure_matplotlib_fonts(matplotlib)

    # Portrait, attacking goal at the top, matches the pass heatmaps so both
    # per-player figures stack in a report column.
    vertical = bool(viz.get("pass_map_vertical", True))
    default_figsize = [5.0, 7.6] if vertical else [10.0, 6.9]
    figsize = tuple(viz.get("pass_map_figsize", default_figsize))
    dpi = int(viz.get("dpi", 150))
    arrow_alpha = float(viz.get("pass_map_arrow_alpha", 0.6))
    arrow_size = float(viz.get("pass_map_arrow_size", 13.0))
    arrow_width = float(viz.get("pass_map_arrow_width", 1.8))

    colour_map = None
    normalize = None
    if values is not None:
        if len(values) != len(passes):
            raise ValueError("values must have one entry per pass")
        from matplotlib.colors import LinearSegmentedColormap, Normalize

        stops = viz.get(
            "pass_map_value_colors", ("#1f2933", "#9a3412", "#dc2626")
        )
        colour_map = LinearSegmentedColormap.from_list(
            "pass_map_value", [str(stop) for stop in stops]
        )
        scale_max = (
            float(value_vmax)
            if value_vmax
            else float(max((float(value) for value in values), default=0.0))
        )
        normalize = Normalize(vmin=0.0, vmax=max(scale_max, 1e-9), clip=True)
        # Coloured arrows stand out more clearly on the white pitch, so the
        # value scale defaults to a higher opacity than the plain black ones.
        arrow_alpha = float(viz.get("pass_map_value_alpha", 0.9))

    fig, ax = plt.subplots(figsize=figsize)
    _draw_pitch_background(
        ax, Rectangle, colors=PASS_HEATMAP_PITCH, vertical=vertical
    )
    if heatmap_points:
        rgba, _ = _heatmap_rgba(
            heatmap_points,
            viz,
            heatmap_vmax,
            peak_alpha=float(viz.get("pass_map_heatmap_alpha", 0.35)),
        )
        if rgba is not None:
            _draw_heatmap_layer(ax, rgba, vertical)
    _draw_pitch_markings(
        ax, Rectangle, Circle, Arc, zorder=2.0, vertical=vertical
    )

    dot_size = 70.0
    # Marker radius in points. The arrow ends well inside the dot, which is
    # drawn over it: the head is cut by the dot's edge while still wide, so it
    # visibly meets the marker instead of tapering into a gap above it.
    dot_radius = float(np.sqrt(dot_size / np.pi))
    head_shrink = max(dot_radius - 2.2, 0.0)

    player_points: List[Tuple[float, float]] = []
    end_points: List[Tuple[float, float]] = []
    for index, (origin, destination) in enumerate(passes):
        origin_m = _pitch_point(
            _normalized_to_metres(origin), vertical
        )
        destination_m = _pitch_point(
            _normalized_to_metres(destination), vertical
        )
        arrow_color = (
            colour_map(normalize(float(values[index])))
            if colour_map is not None
            else color
        )
        # Overlapping passes compound, so a link played several times reads
        # darker without needing a width scale.
        ax.add_patch(
            FancyArrowPatch(
                origin_m,
                destination_m,
                arrowstyle="-|>",
                mutation_scale=arrow_size,
                shrinkA=0.0,
                shrinkB=0.0 if dot_at_tail and not end_markers else head_shrink,
                linewidth=arrow_width,
                color=arrow_color,
                alpha=arrow_alpha,
                zorder=3.0,
            )
        )
        player_points.append(origin_m if dot_at_tail else destination_m)
        end_points.append(destination_m)

    ax.scatter(
        [point[0] for point in player_points],
        [point[1] for point in player_points],
        s=dot_size,
        facecolors="white",
        edgecolors="#1f2933",
        linewidths=1.1,
        zorder=4.0,
    )
    if end_markers:
        ax.scatter(
            [point[0] for point in end_points],
            [point[1] for point in end_points],
            s=dot_size * 0.55,
            marker="s",
            facecolors="#1f2933",
            edgecolors="white",
            linewidths=0.8,
            zorder=4.5,
        )
        from matplotlib.lines import Line2D

        ax.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="none",
                    markerfacecolor="white",
                    markeredgecolor="#1f2933",
                    markersize=7,
                    label=tr("起点", "Start"),
                ),
                Line2D(
                    [],
                    [],
                    marker="s",
                    linestyle="none",
                    markerfacecolor="#1f2933",
                    markeredgecolor="white",
                    markersize=6,
                    label=tr("终点", "End"),
                ),
            ],
            loc="lower right",
            fontsize=8,
            framealpha=0.9,
            facecolor="white",
            edgecolor="#d1d5db",
            labelcolor="#111827",
        )

    if title:
        ax.set_title(title, fontsize=13, color="#1f2933", pad=10)
    if vertical:
        ax.set_xlim(0.0, PITCH_WIDTH)
        ax.set_ylim(PITCH_LENGTH, 0.0)
    else:
        ax.set_xlim(-2.0, PITCH_LENGTH + 2.0)
        ax.set_ylim(PITCH_WIDTH + 2.0, -2.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return True


# Formation figure style: a white pitch with dark markings, one circle per
# player with their number inside it - blue for outfield players, orange for
# the goalkeeper - plus a bordered white rounded box with the team name and an
# "ATTACK" arrow.
FORMATION_PITCH = PITCH_BACKGROUND
FORMATION_DOT_COLOR = "#2664ed"
FORMATION_GOALKEEPER_COLOR = "#f49e0d"
FORMATION_DOT_EDGE_COLOR = "white"
FORMATION_DOT_SIZE = 1400.0
FORMATION_NUMBER_COLOR = "white"
FORMATION_GOAL_WIDTH = 7.32
FORMATION_GOAL_DEPTH = 1.8


def draw_formation(
    players: Sequence[Tuple[str, float, float, str]],
    path: Path,
    viz: Optional[Dict[str, Any]] = None,
    title: str = "",
    facing: str = "right",
    vertical: bool = False,
) -> bool:
    """Draw one team's formation on a white pitch.

    ``players`` holds one ``(number, x, y, role)`` per player, in metres on
    the 105 x 68 pitch, attacking to the right, with ``y = 0`` on the top
    touchline (the team's left flank). The role -> position mapping is the
    caller's business; this function only draws. A player whose role is
    ``GK`` gets the orange goalkeeper circle, everyone else the blue one.

    The figure uses a white pitch with dark grey markings and light grey goals,
    one filled circle per player with their number inside in white, ``title``
    (the team name) in a bordered white rounded box at the top left, and a dark
    ``ATTACK ->`` caption on the bottom touchline. The formation shape
    (``"4-3-3"``) is deliberately not drawn.

    ``vertical=True`` turns the whole picture 90 degrees into the portrait
    layout used in the report: the attacking goal is at the top, both teams
    read as attacking upward, the title box stays in the top-left corner and
    the caption reads ``ATTACK ^`` at the bottom right. ``facing="left"``
    then rotates the team 180 degrees in pitch space, so it attacks downward
    and the caption moves to the top right.

    Without ``vertical``, ``facing="left"`` draws the other team of the same
    match: the whole picture is rotated 180 degrees (the goal moves to the
    right, the left back to the bottom touchline), so the two teams' figures
    show them facing each other as they do in the first half. The text stays
    upright: the box moves to the top right and the caption reads
    ``<- ATTACK`` on the bottom right.

    ``viz`` may set ``figsize`` (default 11.4 x 7.6 in, or 7.6 x 11.4 in
    when vertical), ``dpi`` (default 300), ``formation_pitch`` (the two
    stripe colours), ``formation_dot_color``/``formation_goalkeeper_color``,
    ``formation_dot_size`` (marker area in points squared),
    ``formation_number_size`` (default 27 pt),
    ``formation_label_size`` (the team-name box, default 15 pt) and
    ``formation_attack_label_size`` (default 12 pt). Returns ``False`` when
    there is nobody to draw.
    """
    if not players:
        return False
    facing = facing.strip().lower()
    if facing not in ("right", "left"):
        raise ValueError(f"facing must be 'right' or 'left', got {facing!r}")
    flip = facing == "left"
    placed = [
        (
            number,
            PITCH_LENGTH - x if flip else x,
            PITCH_WIDTH - y if flip else y,
            role,
        )
        for number, x, y, role in players
    ]

    try:
        matplotlib = _setup_matplotlib()
        import matplotlib.pyplot as plt
        from matplotlib.patches import Arc, Circle, Rectangle
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "matplotlib is required for visualization; install it with "
            "`pip install matplotlib` (or add it to requirements.txt)."
        ) from exc

    # font.family, not font.sans-serif: matplotlib falls back to the next
    # family per glyph only across the font.family list, so the numbers stay
    # in Arial while a Chinese team name uses the CJK font.
    _configure_matplotlib_fonts(
        matplotlib,
        family=["Arial", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
    )

    viz = viz or {}
    figsize = tuple(
        viz.get("figsize", (7.6, 11.4) if vertical else (11.4, 7.6))
    )
    dpi = int(viz.get("dpi", 300))
    pitch_colors = tuple(viz.get("formation_pitch", FORMATION_PITCH))
    dot_color = str(viz.get("formation_dot_color", FORMATION_DOT_COLOR))
    goalkeeper_color = str(
        viz.get("formation_goalkeeper_color", FORMATION_GOALKEEPER_COLOR)
    )
    dot_size = float(viz.get("formation_dot_size", FORMATION_DOT_SIZE))
    number_size = float(
        viz.get("formation_number_size", 0.62 * float(np.sqrt(dot_size)))
    )
    label_size = float(viz.get("formation_label_size", 15.0))
    attack_size = float(viz.get("formation_attack_label_size", 12.0))

    fig, ax = plt.subplots(figsize=figsize)
    _draw_pitch_background(
        ax, Rectangle, colors=pitch_colors, vertical=vertical
    )

    # Goals behind the goal lines, as light grey bars on the white pitch.
    goal_y = (PITCH_WIDTH - FORMATION_GOAL_WIDTH) / 2.0
    for left in (-FORMATION_GOAL_DEPTH, PITCH_LENGTH):
        _pitch_rect(
            ax,
            Rectangle,
            left,
            goal_y,
            FORMATION_GOAL_DEPTH,
            FORMATION_GOAL_WIDTH,
            vertical,
            facecolor="#d1d5db",
            edgecolor="#6b7280",
            linewidth=0.8,
            zorder=1.5,
        )

    _draw_pitch_markings(
        ax, Rectangle, Circle, Arc, zorder=2.0, vertical=vertical
    )

    points = [_pitch_point((x, y), vertical) for _, x, y, _ in placed]
    ax.scatter(
        [px for px, _ in points],
        [py for _, py in points],
        s=dot_size,
        facecolors=[
            goalkeeper_color if role == "GK" else dot_color
            for _, _, _, role in placed
        ],
        edgecolors=FORMATION_DOT_EDGE_COLOR,
        linewidths=2.2,
        zorder=3.0,
    )
    for (number, _x, _y, _), (px, py) in zip(placed, points):
        ax.text(
            px,
            py,
            str(number),
            ha="center",
            va="center",
            fontsize=number_size,
            fontweight="bold",
            color=FORMATION_NUMBER_COLOR,
            zorder=4.0,
        )

    if title:
        if vertical:
            title_x, title_y = 3.0, 3.0
            title_ha = "left"
        else:
            title_x = PITCH_LENGTH - 3.0 if flip else 3.0
            title_y = 3.0
            title_ha = "right" if flip else "left"
        ax.text(
            title_x,
            title_y,
            title,
            ha=title_ha,
            va="top",
            multialignment=title_ha,
            linespacing=1.25,
            fontsize=label_size,
            color="#1f2933",
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "edgecolor": "#d1d5db",
                "linewidth": 0.9,
            },
            zorder=4.0,
        )
    # Bottom corner: clear of the halfway line and the penalty area, so no
    # pitch line strikes through the caption. The arrow head points the way
    # the team attacks, so it is mirrored for a left-facing team.
    if vertical:
        if flip:
            caption_x, caption_y = PITCH_WIDTH - 2.5, 2.5
            caption_ha, caption_va = "right", "top"
            caption = tr("进攻 ↓", "Attack ↓")
        else:
            caption_x, caption_y = PITCH_WIDTH - 2.5, PITCH_LENGTH - 2.5
            caption_ha, caption_va = "right", "bottom"
            caption = tr("进攻 ↑", "Attack ↑")
    else:
        caption_x = PITCH_LENGTH - 2.5 if flip else 2.5
        caption_y = PITCH_WIDTH - 2.5
        caption_ha, caption_va = ("right" if flip else "left"), "bottom"
        caption = (
            tr("← 进攻", "← Attack") if flip else tr("进攻 →", "Attack →")
        )
    ax.text(
        caption_x,
        caption_y,
        caption,
        ha=caption_ha,
        va=caption_va,
        fontsize=attack_size,
        color="#111827",
        zorder=4.0,
    )

    # A small margin keeps a circle on the goal line or touchline whole.
    if vertical:
        ax.set_xlim(-3.0, PITCH_WIDTH + 3.0)
        ax.set_ylim(PITCH_LENGTH + 3.0, -3.0)
    else:
        ax.set_xlim(-3.0, PITCH_LENGTH + 3.0)
        ax.set_ylim(PITCH_WIDTH + 3.0, -3.0)
    ax.set_aspect("equal")
    ax.axis("off")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return True

