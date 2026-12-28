"""Draw one Gaussian pass heatmap per player, for passes made and received.

Examples (run from ``src/passing_network/``):

    python pass_heatmaps.py --root /path/to/match
    python pass_heatmaps.py --root /path/to/match --csv /path/to/match/output/match-with-xg.csv
    python pass_heatmaps.py --root /path/to/match --min-passes 5 --sigma 4

For every team the whole-match passes are split by player and direction:

* **pass out** - the points from which the player made his passes;
* **pass in** - the points where the player received his passes.

Each point is smeared with its own unit-height isotropic Gaussian
(``--sigma`` metres, default 4, so the wash around each pass is clear but
does not bleed across the pitch) and the
densities are summed. Every figure in the batch shares one colour scale - the
75th percentile of the player peaks - with a gamma curve that lifts the low
and mid values, so the same number of passes shades the same way in every
player's figure and in both teams and even an isolated pass reads as an
obvious blob, while only the densest clusters clip at full colour. The wash
uses a softened rainbow ramp (dark blue -> cyan -> green -> yellow -> orange ->
red) on a white pitch with dark grey markings, each raw pass point is marked
with a white dot (origins for ``out``, destinations for ``in``), and the title
carries the team, player and direction (``pass out`` or ``pass in``). Only players with at
least ``--min-passes`` passes *in that direction* (5 by default) get the
corresponding figure: a player with 3 passes received but 12 made gets only
the ``out`` heatmap. Coordinates are the model's attack-right frame,
converted to the 105 x 68 pitch.

The figures are written to
``<out-dir>/<team>_heatmap/player_<player>_pass_out.png`` and
``..._pass_in.png``. ``--out-dir`` defaults to ``<root>/output/passing_network``.
``<team>`` is the name configured in the
``team_names`` section of ``input/config.json`` (``team<id>`` when it has
none).

Figures are portrait: the pitch is turned so the attacking goal is at the top
and play reads upward, which fits a report column. Draw the landscape pitch
instead by calling ``draw_pass_heatmap`` with
``pass_heatmap_vertical: False`` in the ``viz`` options.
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

from config import team_label, team_slug
from csv_adapter import find_event_csv, load_event_data
from i18n import tr
from visualization import draw_pass_heatmap, pass_density_peak

Point = Tuple[float, float]


def _numeric_key(player: str) -> Tuple[int, int, str]:
    """Sort numeric player ids numerically, other ids after them."""
    if player.isdigit():
        return (0, int(player), player)
    return (1, 0, player)


def _points_by_player(
    passes, receiving: bool
) -> Dict[str, List[Point]]:
    """Pass origins (made) or pass destinations (received) per player."""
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
        "--min-passes",
        type=int,
        default=5,
        help="Minimum passes in a direction to draw that heatmap (default: 5).",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=4.0,
        help="Gaussian standard deviation in metres (default: 4).",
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
    out_dir = (
        args.out_dir.expanduser().resolve()
        if args.out_dir is not None
        else workspace.path("output", "passing_network")
    )
    viz = {"dpi": args.dpi, "pass_heatmap_sigma": args.sigma}

    print(f"CSV: {csv_path}")
    print(
        f"Passes: {len(events.passes)} used, "
        f"{events.skipped_passes} skipped by the adapter"
    )
    print(f"Minimum passes per heatmap: {args.min_passes}")
    print(f"Output folder: {out_dir}")

    jobs = []
    for team_id in events.team_ids:
        passes = [
            pass_event
            for pass_event in events.passes
            if pass_event.team_id == team_id
        ]
        print(f"\n{team_label(team_id)}: {len(passes)} passes")

        for direction, receiving in (("out", False), ("in", True)):
            groups = _points_by_player(passes, receiving=receiving)
            eligible = sorted(
                (
                    player
                    for player, points in groups.items()
                    if len(points) >= args.min_passes
                ),
                key=_numeric_key,
            )
            label = "passes made" if direction == "out" else "passes received"
            print(
                f"  {direction}: {len(eligible)} players with at least "
                f"{args.min_passes} {label}"
            )
            for player in eligible:
                jobs.append((team_id, direction, player, groups[player]))

    if not jobs:
        raise SystemExit(
            f"No player has {args.min_passes} passes in a direction; "
            "nothing to draw."
        )

    # One shared colour scale for every figure. Each pass contributes its own
    # unit-height Gaussian, so a spot with the same number of passes shades
    # identically in every player's figure instead of being rescaled per image.
    # The scale tops out at the 75th percentile of the player peaks rather than
    # the single largest one: a hot cluster in one figure would otherwise
    # stretch the scale and leave typical players' washes almost invisible.
    peaks = sorted(
        pass_density_peak(job[3], sigma=args.sigma) for job in jobs
    )
    scale = peaks[int(round(0.75 * (len(peaks) - 1)))]
    print(
        f"\nShared density scale: {scale:.3f} "
        "(75th percentile of player peaks; denser maps clip at full red)"
    )

    saved = 0
    for team_id, direction, player, points in jobs:
        figure_path = (
            out_dir
            / f"{team_slug(team_id)}_heatmap"
            / f"player_{player}_pass_{direction}.png"
        )
        action = (
            tr("出球", "Outgoing")
            if direction == "out"
            else tr("接球", "Incoming")
        )
        drew = draw_pass_heatmap(
            points,
            figure_path,
            viz,
            title=(
                f"{team_label(team_id)} · {tr('球员', 'Player')} {player} · "
                f"{action}"
            ),
            vmax=scale,
        )
        if drew:
            saved += 1

    print(f"\nSaved {saved} heatmaps under {out_dir}")


if __name__ == "__main__":
    main()
