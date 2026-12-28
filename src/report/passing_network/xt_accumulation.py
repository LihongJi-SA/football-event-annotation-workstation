"""Accumulate each player's xT and xG, ranking the CSV by the xT they create.

Examples (run from ``src/passing_network/``):

    python xt_accumulation.py --root /path/to/match --csv /path/to/match/output/match-with-xg.csv
    python xt_accumulation.py --root /path/to/match --surface /path/to/seasonal_xThreat.csv
    python xt_accumulation.py --root /path/to/match --csv /path/to/match/output/match-with-xg.csv --no-dribbles
    python xt_accumulation.py --root /path/to/match --csv /path/to/match/output/match-with-xg.csv --figure-team 1

Two xT views are computed. The **xT in** view is the xT a player receives
from teammates and from his own dribbles:

* **pass received** - ``max(0, xT(destination tile) - xT(origin tile))`` of
  every pass played to the player, the same value the passing network uses for
  its xT edges - credited to the receiver, i.e. the threat a teammate's pass
  delivers to him;
* **dribble** - the same tile gain, from the player's own dribble start to its
  end (his own carry, no teammate involved).

The **xT out** view is the xT the player creates himself: ``xt_pass`` from his
passes plus ``xt_dribble`` from his carries. The CSV records this view only,
with the two components and their sum (``xt_out_total``). The xT-in value
stays available in the terminal printout and the figures.

Shots carry no xT in either view: a shot has no destination tile, so it would
have to be credited the tile's value (which over-credits the shooter and
double-counts when several players shoot from the same tile). A player's
accumulated xG - the sum of the xG of their shots, penalties included - is
listed next to the xT instead, and shots remain part of the surface itself
(their xG is the tile conversion). Penalties add xG only: they have no pitch
location, so they earn no xT.

``--figure-team 1`` also draws the accumulated xG (x axis) against the
accumulated xT (y axis) for that team, one labelled point per player, with a
``pen <xG>`` note beside any player who took a penalty. The y axis is the xT-in
total unless ``--figure-side out`` is given, which plots the xT the player
makes instead. Those figures are written to ``--figure-dir`` (default
``output/match_stats``) as ``xg_vs_xt_in_<team>.png`` /
``xg_vs_xt_out_<team>.png``. ``--figure-type in-out`` draws xT out (x) against
xT in (y) instead, one labelled point per player with an unlabelled dashed
diagonal where the two are equal, as ``xt_in_vs_xt_out_<team>.png``. Here and
in the file names, ``<team>`` is the name configured in the ``team_names``
section of ``input/config.json`` (``team<id>`` when it has none).

Every coordinate is in the model's attack-right 0-100 frame (the adapter
rotates each team so it attacks toward x=100). The surface is fitted from the
same CSV (both teams pooled) unless ``--surface`` points at a saved one;
passes and dribbles are both used as ball-movement transitions when fitting
(``--no-dribbles`` fits a pass-only surface).

One list per team is written next to ``--out`` as ``<stem>_<team>.csv``
(default ``output/passing_network/xt_accumulation_<team>.csv``), each sorted
by the xT the player creates (``xt_pass + xt_dribble``); the full table is
printed to the terminal with both xT views.
"""

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import workspace  # noqa: E402 - shared workspace resolver

# Read --root (FOOTBALL_ROOT / templates/config.json) before config is imported, so
# the config file is loaded from the match workspace.
workspace.set_root_from_argv()

import numpy as np

from PitchData import pitch_graph
from config import EPOCHS, report_focus_teams, team_label, team_slug
from csv_adapter import find_event_csv, load_event_data, load_xthreat_events
from data_type import PlayerCoordinate
from i18n import tr
from visualization import (
    DEFAULT_NODE_COLORS,
    draw_xg_xt_scatter,
    draw_xt_in_out_scatter,
)
from xthreat import get_tile_id, xThreat

# Same team colours as the passing-network figures.
TEAM_COLORS = DEFAULT_NODE_COLORS


@dataclass
class PlayerXT:
    """One player's accumulated xThreat, split by action type.

    ``xt_received`` is the pass xT credited to the receiver (xT in);
    ``xt_pass`` is the same pass xT credited to the passer (xT out from his
    passes). Both views can be printed and drawn side by side; the file ranks
    by ``out_total``, the xT the player creates.
    """

    team_id: str
    player: str
    received: int = 0
    passed: int = 0
    pass_success: int = 0
    pass_total: int = 0
    dribbles: int = 0
    dribble_success: int = 0
    dribble_total: int = 0
    shots: int = 0
    goals: int = 0
    penalties: int = 0
    xg: float = 0.0
    xg_penalty: float = 0.0
    xt_received: float = 0.0
    xt_pass: float = 0.0
    xt_dribble: float = 0.0

    @property
    def total(self) -> float:
        """xT in: what teammates' passes deliver plus the player's dribbles."""
        return self.xt_received + self.xt_dribble

    @property
    def out_total(self) -> float:
        """xT out: the threat the player created with his passes and dribbles."""
        return self.xt_pass + self.xt_dribble


def _tile_value(surface: np.ndarray, x: float, y: float) -> float:
    return float(surface[get_tile_id(PlayerCoordinate(float(x), float(y)))])


def _move_gain(
    surface: np.ndarray,
    origin_x: float,
    origin_y: float,
    destination_x: float,
    destination_y: float,
) -> float:
    """xT added by carrying the ball from one point to another (never negative)."""
    return max(
        0.0,
        _tile_value(surface, destination_x, destination_y)
        - _tile_value(surface, origin_x, origin_y),
    )


def accumulate(events, surface: np.ndarray) -> List[PlayerXT]:
    """Per-player xT in and xT out, plus the xG of the player's shots.

    Each pass's tile gain is recorded twice: credited to the receiver as xT in
    (``xt_received``) and to the passer as xT out (``xt_pass``). The file is
    ranked by ``out_total``, the xT the player creates; ``total`` is the xT-in
    view kept for the printout and figures. A dribble's gain stays with the
    dribbler in both totals, since he carries the ball himself.

    Shots and penalties earn no xT: neither has a destination tile, and
    crediting a shot the tile's value would over-credit the shooter. They do
    accumulate the xG of the shots (and penalties) the player took, and they
    create a row for a player whose only action is a shot or a penalty.
    """
    rows: Dict[tuple, PlayerXT] = {}

    def row(team_id: str, player: str) -> PlayerXT:
        key = (team_id, player)
        if key not in rows:
            rows[key] = PlayerXT(team_id=team_id, player=player)
        return rows[key]

    if events.action_attempts:
        for attempt in events.action_attempts:
            entry = row(attempt.team_id, attempt.player)
            if attempt.kind == "dribble":
                entry.dribble_total += 1
                if attempt.successful:
                    entry.dribble_success += 1
            else:
                entry.pass_total += 1
                if attempt.successful:
                    entry.pass_success += 1
    else:
        for pass_event in events.passes:
            entry = row(pass_event.team_id, pass_event.origin_player)
            entry.pass_total += 1
            if pass_event.successful:
                entry.pass_success += 1
        for dribble in events.dribbles:
            entry = row(dribble.team_id, dribble.player)
            entry.dribble_total += 1
            if dribble.successful:
                entry.dribble_success += 1

    for pass_event in events.passes:
        gain = _move_gain(
            surface,
            pass_event.origin_pos_x,
            pass_event.origin_pos_y,
            pass_event.destination_pos_x,
            pass_event.destination_pos_y,
        )
        if pass_event.destination_player:
            receiver = row(pass_event.team_id, pass_event.destination_player)
            receiver.received += 1
            receiver.xt_received += gain
        passer = row(pass_event.team_id, pass_event.origin_player)
        passer.passed += 1
        passer.xt_pass += gain

    for dribble in events.dribbles:
        entry = row(dribble.team_id, dribble.player)
        entry.dribbles += 1
        entry.xt_dribble += _move_gain(
            surface,
            dribble.origin_pos_x,
            dribble.origin_pos_y,
            dribble.destination_pos_x,
            dribble.destination_pos_y,
        )

    for shot in events.shots:
        entry = row(shot.team_id, shot.player)
        entry.shots += 1
        entry.xg += shot.xg
        if shot.scored:
            entry.goals += 1

    for penalty in events.penalties:
        entry = row(penalty.team_id, penalty.player)
        entry.penalties += 1
        entry.xg += penalty.xg
        entry.xg_penalty += penalty.xg
        if penalty.scored:
            entry.goals += 1

    # Ranked by the xT the player creates, which is what the CSV records.
    return sorted(
        rows.values(),
        key=lambda entry: (
            entry.team_id,
            -entry.out_total,
            -entry.xg,
            -(entry.passed + entry.dribbles),
            entry.player,
        ),
    )


def _fit_surface(
    csv_path: Path, epochs: int, include_dribbles: bool, verbose: bool
) -> np.ndarray:
    """Fit the pooled both-team surface from the event CSV itself."""
    xthreat_events = load_xthreat_events(csv_path)
    moves = (
        xthreat_events.passes + xthreat_events.dribbles
        if include_dribbles
        else xthreat_events.passes
    )
    model = xThreat()
    return model.fit_weighted(
        shots=xthreat_events.shots,
        goals=xthreat_events.goal_weights,
        passes=moves,
        epochs=epochs,
        verbose=verbose,
    )


def _load_surface(path: Path) -> np.ndarray:
    surface = np.genfromtxt(path, delimiter=",")
    tile_count = len(pitch_graph.nodes)
    if surface.ndim != 1 or surface.shape[0] != tile_count:
        raise SystemExit(
            f"Surface {path} must hold one value per tile "
            f"({tile_count}), got shape {surface.shape}."
        )
    return surface


def _save(rows: Sequence[PlayerXT], path: Path) -> List[Path]:
    """Write one CSV per team, named ``<stem>_<team><suffix>`` next to ``path``.

    Only the xT the player creates is recorded, split by action: his passes
    (``xt_pass``) and his own dribbles (``xt_dribble``), plus their sum
    (``xt_out_total``). The xT he receives (``xt_received``) stays computed
    for the printout and the xT-in figures but is not written to the files.
    Returns the written paths.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    by_team: Dict[str, List[PlayerXT]] = {}
    for entry in rows:
        by_team.setdefault(entry.team_id, []).append(entry)

    written: List[Path] = []
    for team_id, team_rows in by_team.items():
        team_path = path.with_name(
            f"{path.stem}_{team_slug(team_id)}{path.suffix}"
        )
        with open(team_path, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "team",
                    "player",
                    "received",
                    "passed",
                    "pass_success",
                    "pass_total",
                    "dribbles",
                    "dribble_success",
                    "dribble_total",
                    "shots",
                    "goals",
                    "xg",
                    "xt_pass",
                    "xt_dribble",
                    "xt_out_total",
                ]
            )
            for entry in team_rows:
                # Round the components first so the written total is exactly
                # their sum, not a separately rounded value.
                xt_pass = round(entry.xt_pass, 6)
                xt_dribble = round(entry.xt_dribble, 6)
                writer.writerow(
                    [
                        entry.team_id,
                        entry.player,
                        entry.received,
                        entry.passed,
                        entry.pass_success,
                        entry.pass_total,
                        entry.dribbles,
                        entry.dribble_success,
                        entry.dribble_total,
                        entry.shots,
                        entry.goals,
                        f"{entry.xg:.6f}",
                        f"{xt_pass:.6f}",
                        f"{xt_dribble:.6f}",
                        f"{xt_pass + xt_dribble:.6f}",
                    ]
                )
        written.append(team_path)
    return written


def _print_rows(rows: Sequence[PlayerXT]) -> None:
    header = (
        f"  {'player':>6}  {'recv':>4}  {'pass':>4}  {'drib':>4}  {'shot':>4}  "
        f"{'pen':>3}  {'xG':>7}  {'xT_recv':>8}  {'xT_pass':>8}  "
        f"{'xT_drib':>8}  {'xT_in':>8}  {'xT_out':>8}"
    )
    current_team: Optional[str] = None
    for entry in rows:
        if entry.team_id != current_team:
            current_team = entry.team_id
            print(f"\n{team_label(current_team)}")
            print(header)
        print(
            f"  {entry.player:>6}  {entry.received:>4}  {entry.passed:>4}  "
            f"{entry.dribbles:>4}  {entry.shots:>4}  {entry.penalties:>3}  "
            f"{entry.xg:>7.4f}  {entry.xt_received:>8.4f}  "
            f"{entry.xt_pass:>8.4f}  {entry.xt_dribble:>8.4f}  "
            f"{entry.total:>8.4f}  {entry.out_total:>8.4f}"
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
        "--surface",
        type=Path,
        default=None,
        help="Saved one-value-per-tile surface CSV. Default: fit from --csv.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Value-iteration epochs when fitting the surface.",
    )
    parser.add_argument(
        "--include-dribbles",
        action="store_true",
        default=True,
        help="Use dribbles as ball-movement transitions when fitting the "
        "surface (default: on; they always count in the accumulation).",
    )
    parser.add_argument(
        "--no-dribbles",
        action="store_false",
        dest="include_dribbles",
        help="Fit the surface from passes only.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV base name (default: "
        "<root>/output/passing_network/xt_accumulation.csv); one "
        "<stem>_<team>.csv is written per team.",
    )
    parser.add_argument(
        "--figure-team",
        action="append",
        default=None,
        help="Also draw accumulated xG vs xT for this team id (e.g. 1); "
        "repeatable. Written to --figure-dir as xg_vs_xt_<side>_<team>.png.",
    )
    parser.add_argument(
        "--figure-side",
        choices=("in", "out"),
        default="in",
        help="Which xT the xG figure plots: 'in' (received from teammates, the "
        "ranked list; default) or 'out' (the xT the player creates with his "
        "own passes and dribbles).",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=None,
        help="Folder for the --figure-team scatter (default: "
        "<root>/output/match_stats).",
    )
    parser.add_argument(
        "--figure-type",
        choices=("xg", "in-out", "all"),
        default="xg",
        help="Figure drawn for --figure-team: 'xg' (accumulated xG vs xT, "
        "default), 'in-out' (xT out on x, xT in on y, one point per "
        "player), or 'all' (both figures in one run).",
    )
    parser.add_argument("--quiet", action="store_true", help="Hide per-epoch loss.")
    args = parser.parse_args()
    if args.root is not None:
        workspace.set_root(args.root)

    csv_path = (
        args.csv.expanduser().resolve()
        if args.csv is not None
        else find_event_csv(workspace.path("input", "events"))
    )
    events = load_event_data(csv_path)

    print(f"CSV: {csv_path}")
    print(
        f"Actions: {len(events.passes)} passes, {len(events.dribbles)} dribbles, "
        f"{len(events.shots)} shots, {len(events.penalties)} penalties "
        f"({events.skipped_passes}/{events.skipped_dribbles}/"
        f"{events.skipped_shots}/{events.skipped_penalties} skipped)"
    )

    if args.surface is not None:
        surface = _load_surface(args.surface.expanduser().resolve())
        print(f"Surface: {args.surface}")
    else:
        print(
            f"Surface: fitted from the CSV "
            f"({args.epochs} epochs, dribbles "
            f"{'on' if args.include_dribbles else 'off'})"
        )
        surface = _fit_surface(
            csv_path,
            args.epochs,
            args.include_dribbles,
            verbose=not args.quiet,
        )

    rows = accumulate(events, surface)
    focus = {str(team).strip() for team in report_focus_teams()}
    filtered = [entry for entry in rows if entry.team_id in focus]
    if filtered:
        rows = filtered
    print(
        "\nAccumulated xT per player (CSV sorted by xT out, the xT the player "
        "creates; xT in shown for reference):"
    )
    _print_rows(rows)

    out_path = (
        args.out.expanduser().resolve()
        if args.out is not None
        else workspace.path("output", "passing_network", "xt_accumulation.csv")
    )
    written = _save(rows, out_path)
    for team_path in written:
        print(f"\nSaved list: {team_path}")

    if args.figure_team:
        figure_dir = (
            args.figure_dir.expanduser().resolve()
            if args.figure_dir is not None
            else workspace.path("output", "match_stats")
        )
        for raw_team in args.figure_team:
            team = str(raw_team).strip()
            team_rows = [entry for entry in rows if entry.team_id == team]
            if not team_rows:
                raise SystemExit(f"No rows for team {team!r} in the list.")
            color = TEAM_COLORS.get(team, "#2f6db3")
            if args.figure_type in ("in-out", "all"):
                figure_path = (
                    figure_dir / f"xt_in_vs_xt_out_{team_slug(team)}.png"
                )
                drew = draw_xt_in_out_scatter(
                    [
                        (entry.player, entry.total, entry.out_total)
                        for entry in team_rows
                        if entry.total > 1e-12 or entry.out_total > 1e-12
                    ],
                    figure_path,
                    {"dpi": 150},
                    color=color,
                    title="",
                )
                if drew:
                    print(f"Saved figure: {figure_path}")
            if args.figure_type in ("xg", "all"):
                side = args.figure_side
                y_value = (
                    (lambda entry: entry.total)
                    if side == "in"
                    else (lambda entry: entry.out_total)
                )
                y_label = (
                    tr("累计接球预期威胁（队友传球）",
                       "Cumulative xT in (teammate passes)")
                    if side == "in"
                    else tr("累计出球预期威胁（传球 + 带球）",
                            "Cumulative xT out (passes + dribbles)")
                )
                figure_path = (
                    figure_dir / f"xg_vs_xt_{side}_{team_slug(team)}.png"
                )
                drew = draw_xg_xt_scatter(
                    [
                        (entry.player, entry.xg, y_value(entry), entry.xg_penalty)
                        for entry in team_rows
                        if y_value(entry) > 1e-12
                    ],
                    figure_path,
                    {"dpi": 150},
                    color=color,
                    title="",
                    y_label=y_label,
                )
                if drew:
                    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    main()
