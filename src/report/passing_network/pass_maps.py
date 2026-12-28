"""Draw one pass map per player, for passes given out and passes received.

Examples (run from ``src/passing_network/``):

    python pass_maps.py --root /path/to/match
    python pass_maps.py --root /path/to/match --csv /path/to/match/output/match-with-xg.csv
    python pass_maps.py --root /path/to/match --min-passes 3

For every team the whole-match passes are split by player and direction:

* **pass out** - every pass the player made, drawn as its own arrow from the
  real pass start point to the real pass end point, with a dot at the arrow
  tail (where the player passed from);
* **pass in** - every pass the player received, drawn the same way, with a dot
  at the arrow head (where the player received the ball).

Each arrow is coloured by the xThreat the pass accumulated for that player,
the same ``max(0, xT(destination tile) - xT(origin tile))`` value the 3.2
table sums into the passer's ``xt_pass`` and the receiver's ``xt_received``.
A pass that gains nothing is dark, mid-range gains are amber and the largest
are red. The colour scale is fixed for the whole run at the 90th percentile
of the match's positive pass gains, so red means the same thing in every
player's figure; values at or above it are fully red. The surface is the
pooled one used by ``xt_accumulation.py`` (passes + dribbles), read from
``--surface`` when ``generate_passing_network.py`` supplies it, otherwise
fitted here from the CSV.

There is no aggregation: a link played several times shows as stacked arrows,
and the arrows keep the passer -> receiver direction in both figures. Every
player with at least ``--min-passes`` passes in a direction (5 by default,
the same rule as the pass heatmaps) gets that direction's figure. Coordinates
are the model's attack-right frame, converted to the 105 x 68 pitch.

Figures are portrait, like the pass heatmaps: the pitch is turned so the
attacking goal is at the top and play reads upward, which fits a report
column. Draw the landscape pitch instead by calling
``draw_player_pass_map`` with ``pass_map_vertical: False`` in the ``viz``
options.

The figures are written to
``<out-dir>/<team>_passmap/player_<player>_pass_out.png`` and
``..._pass_in.png`` with the player's pass-density heatmap drawn underneath
(at ``pass_map_heatmap_alpha``, shared density scale), plus per-player
dribble maps (xT-coloured arrows with start/end markers) in
``<out-dir>/<team>_dribbles/player_<player>_dribbles.png``.
``--out-dir`` defaults to ``<root>/output/passing_network``.
``<team>`` is the name configured in the
``team_names`` section of ``input/config.json`` (``team<id>`` when it has
none).
"""

import argparse
import sys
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

from build_xthreat import fit_surface
from config import EPOCHS, report_focus_teams, team_label, team_slug
from csv_adapter import find_event_csv, load_event_data, load_xthreat_events
from data_type import PlayerCoordinate
from visualization import draw_player_pass_map, pass_density_peak
from xthreat import get_tile_id

Point = Tuple[float, float]
Segment = Tuple[Point, Point]
Entry = Tuple[Segment, float]


def _numeric_key(player: str) -> Tuple[int, int, str]:
    """Sort numeric player ids numerically, other ids after them."""
    if player.isdigit():
        return (0, int(player), player)
    return (1, 0, player)


def _tile_value(surface: np.ndarray, point: Point) -> float:
    """The surface value of the tile nearest ``point`` (percent coordinates)."""
    return float(surface[get_tile_id(PlayerCoordinate(*point))])


def _gain(surface: np.ndarray, origin: Point, destination: Point) -> float:
    """The xThreat a pass adds: ``max(0, xT(destination) - xT(origin))``."""
    return max(0.0, _tile_value(surface, destination) - _tile_value(surface, origin))


def _segments_by_player(
    passes, surface: np.ndarray, receiving: bool
) -> Dict[str, List[Entry]]:
    """Pass arrows per player with their xThreat gain: made, or received."""
    entries: Dict[str, List[Entry]] = {}
    for pass_event in passes:
        if receiving and not pass_event.destination_player:
            continue
        player = (
            pass_event.destination_player
            if receiving
            else pass_event.origin_player
        )
        segment = (
            (pass_event.origin_pos_x, pass_event.origin_pos_y),
            (pass_event.destination_pos_x, pass_event.destination_pos_y),
        )
        entries.setdefault(player, []).append(
            (segment, _gain(surface, *segment))
        )
    return entries


def _points_by_player(passes, receiving: bool) -> Dict[str, List[Point]]:
    """Pass origins (made) or destinations (received) per player."""
    points: Dict[str, List[Point]] = {}
    for pass_event in passes:
        if receiving:
            if not pass_event.destination_player:
                continue
            player = pass_event.destination_player
            point = (
                pass_event.destination_pos_x,
                pass_event.destination_pos_y,
            )
        else:
            player = pass_event.origin_player
            point = (pass_event.origin_pos_x, pass_event.origin_pos_y)
        points.setdefault(player, []).append(point)
    return points


def _dribbles_by_player(
    dribbles, surface: np.ndarray
) -> Dict[str, List[Entry]]:
    """Dribble arrows per player with their xThreat gain."""
    entries: Dict[str, List[Entry]] = {}
    for dribble in dribbles:
        segment = (
            (dribble.origin_pos_x, dribble.origin_pos_y),
            (dribble.destination_pos_x, dribble.destination_pos_y),
        )
        entries.setdefault(dribble.player, []).append(
            (segment, _gain(surface, *segment))
        )
    return entries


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
        "--out-dir",
        type=Path,
        default=None,
        help="Folder for the per-team image folders "
        "(default: <root>/output/passing_network).",
    )
    parser.add_argument(
        "--surface",
        type=Path,
        default=None,
        help="Pooled xT surface CSV written by generate_passing_network.py "
        "(default: fit the surface here from the event CSV).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Value-iteration epochs for a locally fitted surface "
        "(default: the xthreat section of input/config.json).",
    )
    parser.add_argument(
        "--min-passes",
        type=int,
        default=5,
        help="Minimum passes in a direction to draw that map (default: 5, "
        "the same rule as the heatmaps).",
    )
    parser.add_argument(
        "--min-dribbles",
        type=int,
        default=1,
        help="Minimum dribbles to draw a player's dribble map (default: 1).",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=4.0,
        help="Gaussian standard deviation in metres for the heatmap wash "
        "(default: 4).",
    )
    parser.add_argument(
        "--dpi", type=int, default=150, help="Output resolution (default: 150)."
    )
    args = parser.parse_args()
    if args.root is not None:
        workspace.set_root(args.root)

    csv_path = (
        args.csv.expanduser().resolve()
        if args.csv is not None
        else find_event_csv(workspace.path("input", "events"))
    )
    events = load_event_data(csv_path)
    if args.surface is not None:
        surface_path = args.surface.expanduser().resolve()
        surface = np.atleast_1d(
            np.loadtxt(surface_path, delimiter=",")
        ).astype(float)
    else:
        surface = fit_surface(
            load_xthreat_events(csv_path),
            args.epochs,
            include_dribbles=True,
            verbose=False,
        )[1]
    out_dir = (
        args.out_dir.expanduser().resolve()
        if args.out_dir is not None
        else workspace.path("output", "passing_network")
    )
    viz = {
        "dpi": args.dpi,
        "pass_heatmap_sigma": args.sigma,
    }

    print(f"CSV: {csv_path}")
    print(
        f"Passes: {len(events.passes)} used, "
        f"{events.skipped_passes} skipped by the adapter; "
        f"Dribbles: {len(events.dribbles)} used, "
        f"{events.skipped_dribbles} skipped"
    )
    if args.surface is not None:
        print(f"xT surface: {surface_path}")
    else:
        print(
            f"xT surface: fitted from the CSV, {args.epochs} epochs, "
            "passes + dribbles"
        )
    print(f"Minimum passes per map: {args.min_passes}")
    print(f"Minimum dribbles per map: {args.min_dribbles}")
    print(f"Output folder: {out_dir}")

    jobs = []
    dribble_jobs = []
    focus = {str(team).strip() for team in report_focus_teams()}
    draw_teams = [
        team_id for team_id in events.team_ids if not focus or team_id in focus
    ] or list(events.team_ids)
    for team_id in draw_teams:
        passes = [
            pass_event
            for pass_event in events.passes
            if pass_event.team_id == team_id
        ]
        dribbles = [
            dribble
            for dribble in events.dribbles
            if dribble.team_id == team_id
        ]
        print(
            f"\n{team_label(team_id)}: {len(passes)} passes, "
            f"{len(dribbles)} dribbles"
        )

        for direction, receiving in (("out", False), ("in", True)):
            groups = _segments_by_player(passes, surface, receiving=receiving)
            points = _points_by_player(passes, receiving=receiving)
            eligible = sorted(
                (
                    player
                    for player, entries in groups.items()
                    if len(entries) >= args.min_passes
                ),
                key=_numeric_key,
            )
            label = "passes made" if direction == "out" else "passes received"
            print(
                f"  {direction}: {len(eligible)} players with at least "
                f"{args.min_passes} {label}"
            )
            for player in eligible:
                jobs.append(
                    (
                        team_id,
                        direction,
                        player,
                        groups[player],
                        points.get(player, []),
                    )
                )

        dribble_groups = _dribbles_by_player(dribbles, surface)
        eligible_dribblers = sorted(
            (
                player
                for player, entries in dribble_groups.items()
                if len(entries) >= args.min_dribbles
            ),
            key=_numeric_key,
        )
        print(
            f"  dribbles: {len(eligible_dribblers)} players with at least "
            f"{args.min_dribbles} dribbles"
        )
        for player in eligible_dribblers:
            dribble_jobs.append((team_id, player, dribble_groups[player]))

    if not jobs and not dribble_jobs:
        raise SystemExit(
            f"No player has {args.min_passes} passes in a direction or "
            f"{args.min_dribbles} dribbles; nothing to draw."
        )

    # One colour scale for the whole run: fully red at the 90th percentile of
    # the match's positive pass and dribble gains, so large gains stand out in
    # every player's figure and a red arrow means the same thing everywhere.
    positive_gains = [
        gain
        for _, _, _, entries, _ in jobs
        for _, gain in entries
        if gain > 0.0
    ] + [
        gain
        for _, _, entries in dribble_jobs
        for _, gain in entries
        if gain > 0.0
    ]
    value_vmax = (
        float(np.percentile(positive_gains, 90))
        if positive_gains
        else None
    )
    if value_vmax:
        print(
            f"\nxT gain colour scale: 0 to {value_vmax:.5f} "
            "(90th percentile of positive gains; larger gains are red)"
        )

    # One shared density scale across the combined pass figures, the same
    # 75th-percentile-of-player-peaks rule the standalone heatmaps use.
    peaks = sorted(
        pass_density_peak(points, sigma=args.sigma)
        for *_, points in jobs
        if points
    )
    heat_scale = (
        peaks[int(round(0.75 * (len(peaks) - 1)))] if peaks else None
    )
    if heat_scale:
        print(
            f"Shared density scale: {heat_scale:.3f} "
            "(75th percentile of player peaks; denser maps clip at full red)"
        )

    saved = 0
    for team_id, direction, player, entries, points in jobs:
        figure_path = (
            out_dir
            / f"{team_slug(team_id)}_passmap"
            / f"player_{player}_pass_{direction}.png"
        )
        segments = [segment for segment, _ in entries]
        gains = [gain for _, gain in entries]
        drew = draw_player_pass_map(
            segments,
            figure_path,
            viz,
            color="black",
            dot_at_tail=(direction == "out"),
            values=gains,
            value_vmax=value_vmax,
            heatmap_points=points,
            heatmap_vmax=heat_scale,
        )
        if drew:
            saved += 1

    for team_id, player, entries in dribble_jobs:
        figure_path = (
            out_dir
            / f"{team_slug(team_id)}_dribbles"
            / f"player_{player}_dribbles.png"
        )
        segments = [segment for segment, _ in entries]
        gains = [gain for _, gain in entries]
        drew = draw_player_pass_map(
            segments,
            figure_path,
            viz,
            color="black",
            dot_at_tail=True,
            values=gains,
            value_vmax=value_vmax,
            end_markers=True,
        )
        if drew:
            saved += 1

    print(f"\nSaved {saved} pass and dribble maps under {out_dir}")


if __name__ == "__main__":
    main()
