"""Build xThreat surfaces from the match event CSV and draw them.

Examples (run from ``src/passing_network/``):

    python build_xthreat.py --root /path/to/match
    python build_xthreat.py --root /path/to/match --csv /path/to/match/output/match-with-xg.csv --quiet
    python build_xthreat.py --root /path/to/match --no-dribbles

The tile grid and the default epoch count come from the ``xthreat`` section of
``<root>/input/config.json`` (``pitch_tiles`` and ``epochs``), where ``root`` is
the match folder passed with ``--root``; ``--epochs`` overrides the configured
count.

With no ``--csv`` the single CSV in ``input/events`` is used. Every surface is
normalized so each team attacks toward x=100. Every shot earns its xG as the
goal reward, scored or not; without an ``xg`` column a scored shot falls back
to 1.0 and an un-scored shot to 0.0. Passes **and dribbles** are used as
ball-movement transitions, so a carry between tiles is a transition just like
a pass; ``--no-dribbles`` fits a pass-only surface instead.

One surface is fitted per team from that team's shots and ball movements, and
the run writes one heatmap PNG per team into ``<root>/output/match_stats``
(override with ``--out-dir``):

* ``xT_<team>.png`` - the surface heatmap for that team, ``<team>`` being the
  name configured in ``team_names`` (``xT_team<id>.png`` when it has none);

Both panels share one xThreat colour scale so the teams stay comparable. Only
the figures are written: no surface CSV (flat or 2-D) is saved.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import workspace  # noqa: E402 - shared workspace resolver

# Read --root (FOOTBALL_ROOT / templates/config.json) before config is imported, so
# the config file is loaded from the match workspace.
workspace.set_root_from_argv()

import numpy as np

from PitchData import pitch_graph
from config import CONFIG_PATH, EPOCHS, PitchMeta, report_focus_teams, team_label, team_slug
from csv_adapter import XThreatEvents, find_event_csv, load_xthreat_events
from visualization import draw_xthreat_surfaces
from xthreat import xThreat

# One surface per figure: a single large pitch panel with its own colour bar.
FIGURE_VIZ = {
    "xthreat_panel_width": 8.0,
    "xthreat_panel_height": 5.6,
}


def _moves(events: XThreatEvents, include_dribbles: bool) -> List[tuple]:
    return events.passes + events.dribbles if include_dribbles else events.passes


def fit_surface(
    events: XThreatEvents,
    epochs: int,
    include_dribbles: bool = True,
    verbose: bool = True,
) -> Tuple[xThreat, np.ndarray]:
    """Fit an xThreat surface from ``events`` (one team's, or both pooled).

    Dribbles are ball-movement transitions by default, exactly like passes;
    pass ``False`` for the old pass-only surface.
    """
    model = xThreat()
    surface = model.fit_weighted(
        shots=events.shots,
        goals=events.goal_weights,
        passes=_moves(events, include_dribbles),
        epochs=epochs,
        verbose=verbose,
    )
    return model, surface


def _shared_vmax(surfaces: Dict[str, np.ndarray]) -> float:
    """One colour scale across all per-team figures, so they stay comparable."""
    values = [float(np.asarray(surface).max()) for surface in surfaces.values()]
    return max(values) if values else 1.0


def _shot_markers(events: XThreatEvents) -> Dict[str, List[tuple]]:
    """Split a team's shots into scored (``O``) and not scored (``X``) points."""
    remaining_goals = Counter(events.on_target_shots)
    goals: List[tuple] = []
    misses: List[tuple] = []
    for coordinate in events.shots:
        if remaining_goals[coordinate] > 0:
            remaining_goals[coordinate] -= 1
            goals.append(coordinate)
        else:
            misses.append(coordinate)
    return {"goals": goals, "misses": misses}


def _print_top_tiles(surface: np.ndarray, count: int = 10) -> None:
    tile_ids = np.argsort(surface)[::-1][:count]
    print("  Top xThreat tiles:")
    for tile_id in tile_ids:
        center = pitch_graph.nodes[int(tile_id)]["pos_info"]
        print(
            f"    tile {tile_id:3d}  center=({center.center_x:5.1f}, "
            f"{center.center_y:5.1f})  xT={surface[tile_id]:.5f}"
        )


def _print_summary(events: XThreatEvents, csv_path: Path, moves: List[tuple]) -> None:
    goal_sum = sum(weight for _, weight in events.goal_weights)
    print(f"CSV: {csv_path}")
    print(
        "Attack directions: "
        + ", ".join(
            f"half {half} team {team} -> {direction}"
            for (half, team), direction in sorted(events.attack_directions.items())
        )
    )
    print(
        f"Shots: {len(events.shots)}; scored (score=1): "
        f"{len(events.on_target_shots)}; goal reward sum (xG): {goal_sum:.3f}"
    )
    print(
        "Shots/scored by team: "
        + ", ".join(
            f"team {team}: {events.shots_by_team.get(team, 0)} shots, "
            f"{events.on_target_by_team.get(team, 0)} scored"
            for team in sorted(events.shots_by_team)
        )
    )
    print(
        f"Moves: {len(events.passes)} passes + {len(events.dribbles)} dribbles "
        f"(using {len(moves)})"
    )
    print(
        f"Skipped: {events.skipped_shots} shots, {events.skipped_passes} passes, "
        f"{events.skipped_dribbles} dribbles, {events.skipped_penalties} penalties "
        f"({events.penalty_on_target} of them scored, excluded: no coordinates)"
    )
    if events.missing_goal_weight:
        print(
            f"Shots with neither a score flag nor xG: "
            f"{events.missing_goal_weight} (goal weight 0)"
        )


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
        "--csv",
        type=Path,
        default=None,
        help="Event CSV path (default: the single CSV in input/events).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Value-iteration epochs (default: from the xthreat section of "
        "input/config.json).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Folder for the per-team figures "
        "(default: <root>/output/match_stats).",
    )
    parser.add_argument(
        "--include-dribbles",
        action="store_true",
        default=True,
        help="Use dribbles as ball-movement transitions in the Markov chain "
        "(default: on).",
    )
    parser.add_argument(
        "--no-dribbles",
        action="store_false",
        dest="include_dribbles",
        help="Fit the surface from passes only.",
    )
    parser.add_argument("--quiet", action="store_true", help="Hide per-epoch loss.")
    args = parser.parse_args()
    if args.root is not None:
        workspace.set_root(args.root)

    print(
        f"Config: {CONFIG_PATH} | pitch {PitchMeta.x}x{PitchMeta.y} "
        f"({PitchMeta.x * PitchMeta.y} tiles), epochs {args.epochs}"
    )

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
    events = load_xthreat_events(csv_path)
    moves = _moves(events, args.include_dribbles)

    _print_summary(events, csv_path, moves)
    print(f"Dribbles: {'on' if args.include_dribbles else 'off'}")

    focus_teams = report_focus_teams()
    teams = [team for team in sorted(events.team_names) if team in focus_teams]
    if not events.team_names:
        raise SystemExit("The CSV contains no team rows.")
    if not teams:
        teams = sorted(events.team_names)
    print(
        f"\nBuilding {len(teams)} per-team surfaces: "
        f"{', '.join(team_label(team) for team in teams)}"
    )

    surfaces: Dict[str, np.ndarray] = {}
    models: Dict[str, xThreat] = {}
    for team in teams:
        team_events = load_xthreat_events(csv_path, team=team)
        team_moves = _moves(team_events, args.include_dribbles)
        if not team_events.shots and not team_moves:
            print(
                f"\n{team_label(team)}: no usable shots or moves, skipped."
            )
            continue
        model, surface = fit_surface(
            team_events, args.epochs, args.include_dribbles, verbose=not args.quiet
        )
        surfaces[team] = surface
        models[team] = model
        print(
            f"\n{team_label(team)}: {len(team_events.shots)} shots, "
            f"{len(team_moves)} moves"
        )
        _print_top_tiles(surface, count=3)

    if not surfaces:
        raise SystemExit("No team had usable shots or moves; nothing to draw.")

    shared_vmax = _shared_vmax(surfaces)
    print("")
    for team, surface in surfaces.items():
        label = team_label(team)
        if len(focus_teams) == 1 and team in focus_teams:
            vmax = _shared_vmax({team: surface})
        else:
            vmax = shared_vmax
        figure_viz = dict(FIGURE_VIZ, xthreat_vmax=vmax)
        fig_path = out_dir / f"xT_{team_slug(team)}.png"
        if draw_xthreat_surfaces({label: surface}, fig_path, figure_viz):
            print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
