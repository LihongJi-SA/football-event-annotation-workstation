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

The §3.4 scatter figures aggregate all collected matches of the same team:
sibling match folders named ``第N轮-home-away`` under the match root's parent
that have a non-empty event CSV and include the team are accumulated with the
same pooled surface and summed per player; matches/opponents are matched by
the folder team tokens, and history CSVs are xG-scored from their own
``input/shots/shot.json`` (or a fresh existing scored CSV) when available.
The written tables and per-match printout stay limited to the current match.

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
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
from csv_adapter import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    find_event_csv,
    load_event_data,
    load_xthreat_events,
)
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
    prog_dx_sum: float = 0.0
    prog_dy_sum: float = 0.0
    prog_count: int = 0

    @property
    def prog_dx(self) -> float:
        """Mean x displacement of successful passes and dribbles, in metres."""
        return self.prog_dx_sum / self.prog_count if self.prog_count else 0.0

    @property
    def prog_dy(self) -> float:
        """Mean y displacement of successful passes and dribbles, in metres."""
        return self.prog_dy_sum / self.prog_count if self.prog_count else 0.0

    @property
    def prog_distance(self) -> float:
        """Magnitude of the mean progression vector, signed forward/backward."""
        magnitude = math.hypot(self.prog_dx, self.prog_dy)
        if magnitude <= 1e-12:
            return 0.0
        return magnitude if self.prog_dx >= 0.0 else -magnitude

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
        if pass_event.successful:
            passer.prog_dx_sum += (
                pass_event.destination_pos_x - pass_event.origin_pos_x
            ) / 100.0 * PITCH_LENGTH_M
            passer.prog_dy_sum += (
                pass_event.destination_pos_y - pass_event.origin_pos_y
            ) / 100.0 * PITCH_WIDTH_M
            passer.prog_count += 1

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
        if dribble.successful:
            entry.prog_dx_sum += (
                dribble.destination_pos_x - dribble.origin_pos_x
            ) / 100.0 * PITCH_LENGTH_M
            entry.prog_dy_sum += (
                dribble.destination_pos_y - dribble.origin_pos_y
            ) / 100.0 * PITCH_WIDTH_M
            entry.prog_count += 1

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


MATCH_FOLDER_PATTERN = re.compile(
    r"^第(?P<round>\d+)轮-(?P<team1>[^-=]+)-(?P<team2>[^-=]+?)(?:=(?P<suffix>[01]))?$"
)


@dataclass(frozen=True)
class HistoryMatch:
    """Another collected match of the same team in the match library."""

    root: Path
    team_id: str
    events_csv: Path


def _sanitize_name(name: str) -> str:
    invalid = set('<>:"/\\|?*')
    cleaned = "".join(
        "_" if ch in invalid or ord(ch) < 32 else ch for ch in name
    ).strip()
    cleaned = cleaned.rstrip(". ")
    return cleaned or "project"


def _folder_team_names(name: str) -> Dict[str, str]:
    match = MATCH_FOLDER_PATTERN.fullmatch(name)
    if match is None:
        return {}
    team1 = match.group("team1").strip()
    team2 = match.group("team2").strip()
    names: Dict[str, str] = {}
    if team1:
        names["1"] = team1
    if team2:
        names["2"] = team2
    return names


def _config_team_names(root: Path) -> Dict[str, str]:
    for parts in (("data", "config.json"), ("config.json",), ("input", "config.json")):
        path = root.joinpath(*parts)
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        section = data.get("team_names")
        if not isinstance(section, dict):
            return {}
        names: Dict[str, str] = {}
        for key, value in section.items():
            team_id = str(key).strip()
            if team_id and isinstance(value, str) and value.strip():
                names[team_id] = value.strip()
        return names
    return {}


def match_team_names(root: Path) -> Dict[str, str]:
    """Team id -> name for a match folder: folder tokens first, config fallback."""
    root = Path(root)
    names = _folder_team_names(root.name)
    if names:
        fallback = _config_team_names(root)
        for team_id in ("1", "2"):
            names.setdefault(team_id, fallback.get(team_id, ""))
        return {team_id: name for team_id, name in names.items() if name}
    return _config_team_names(root)


def _event_csv_for_root(root: Path) -> Optional[Path]:
    events_dir = root / "input" / "events"
    candidates: List[Path] = []
    if events_dir.is_dir():
        candidates = [
            path
            for path in events_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".csv"
        ]
    elif root.is_dir():
        candidates = [
            path
            for path in root.iterdir()
            if path.is_file() and path.suffix.lower() == ".csv"
        ]
    if not candidates:
        return None
    if len(candidates) == 1:
        chosen = candidates[0]
    else:
        canonical = [
            path
            for path in candidates
            if path.name == f"{_sanitize_name(root.name)}-event-data.csv"
        ]
        if canonical:
            chosen = canonical[0]
        else:
            chosen = max(
                candidates,
                key=lambda path: (path.stat().st_mtime_ns, path.name),
            )
    try:
        if chosen.stat().st_size == 0:
            return None
        with chosen.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                return None
            if not any(any(cell.strip() for cell in row) for row in reader):
                return None
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    return chosen.resolve()


def history_matches(root: Path, team_id: str) -> List[HistoryMatch]:
    """Collected match folders in the library (root's parent) for one team.

    Match folders follow the library naming convention (``第N轮-home-away``);
    folders without a collected event CSV are skipped, and the current root is
    excluded because its CSV is already the primary input.
    """
    root = Path(root).resolve()
    current_name = match_team_names(root).get(str(team_id))
    if not current_name:
        return []
    parent = root.parent
    if not parent.is_dir():
        return []
    try:
        entries = sorted(parent.iterdir(), key=lambda path: path.name)
    except OSError:
        return []
    found: Dict[str, HistoryMatch] = {}
    for entry in entries:
        if not entry.is_dir():
            continue
        try:
            if entry.resolve() == root:
                continue
        except OSError:
            continue
        if MATCH_FOLDER_PATTERN.fullmatch(entry.name) is None:
            continue
        names = match_team_names(entry)
        sibling_team = next(
            (tid for tid in ("1", "2") if names.get(tid) == current_name),
            None,
        )
        if sibling_team is None:
            continue
        csv_path = _event_csv_for_root(entry)
        if csv_path is None:
            continue
        found[entry.name] = HistoryMatch(entry.resolve(), sibling_team, csv_path)
    return [found[name] for name in sorted(found)]


def _run_xg_scoring(
    root: Path,
    shots_path: Path,
    events_path: Path,
    output_path: Path,
) -> bool:
    script = Path(__file__).resolve().parents[1] / "scripts" / "apply_xg_scores.py"
    if not script.is_file():
        return False
    environment = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
    }
    kwargs: Dict[str, object] = {}
    if os.name == "nt":
        kwargs["creationflags"] = int(
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
        ) | int(getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    try:
        completed = subprocess.run(
            [
                sys.executable,
                str(script),
                "--root",
                str(root),
                "--shots",
                str(shots_path),
                "--events",
                str(events_path),
                "--output",
                str(output_path),
            ],
            capture_output=True,
            env=environment,
            **kwargs,
        )
    except OSError:
        return False
    return completed.returncode == 0 and output_path.is_file()


def _history_scored_csv(
    match: HistoryMatch,
    temp_dir: Path,
    index: int,
) -> Path:
    events_path = match.events_csv
    shots_path = match.root / "input" / "shots" / "shot.json"
    existing = match.root / "output" / f"{events_path.stem}-with-xg.csv"
    newest_input = events_path.stat().st_mtime_ns
    if shots_path.is_file():
        newest_input = max(newest_input, shots_path.stat().st_mtime_ns)
    if existing.is_file() and existing.stat().st_mtime_ns >= newest_input:
        return existing
    if shots_path.is_file() and shots_path.stat().st_size > 0:
        target = temp_dir / (
            f"history_{index}_{_sanitize_name(match.root.name)}-with-xg.csv"
        )
        if _run_xg_scoring(match.root, shots_path, events_path, target):
            return target
    if existing.is_file():
        return existing
    return events_path


def _merge_rows(target: PlayerXT, source: PlayerXT) -> None:
    target.received += source.received
    target.passed += source.passed
    target.pass_success += source.pass_success
    target.pass_total += source.pass_total
    target.dribbles += source.dribbles
    target.dribble_success += source.dribble_success
    target.dribble_total += source.dribble_total
    target.shots += source.shots
    target.goals += source.goals
    target.penalties += source.penalties
    target.xg += source.xg
    target.xg_penalty += source.xg_penalty
    target.xt_received += source.xt_received
    target.xt_pass += source.xt_pass
    target.xt_dribble += source.xt_dribble
    target.prog_dx_sum += source.prog_dx_sum
    target.prog_dy_sum += source.prog_dy_sum
    target.prog_count += source.prog_count


def aggregate_history_rows(
    team_id: str,
    current_rows: Sequence[PlayerXT],
    matches: Sequence[HistoryMatch],
    surface: np.ndarray,
    temp_dir: Path,
) -> List[PlayerXT]:
    """Sum one team's per-player totals over the current and collected matches.

    Only the team's own rows from each history match are added; opponent rows
    are ignored, so the scatter figures compare the same squad across matches.
    """
    merged: Dict[str, PlayerXT] = {}

    def add(entry: PlayerXT) -> None:
        existing = merged.get(entry.player)
        if existing is None:
            existing = PlayerXT(team_id=team_id, player=entry.player)
            merged[entry.player] = existing
        _merge_rows(existing, entry)

    for entry in current_rows:
        if entry.team_id == team_id:
            add(entry)
    for index, match in enumerate(matches):
        scored_path = _history_scored_csv(match, temp_dir, index)
        try:
            events = load_event_data(scored_path)
        except (OSError, ValueError) as exc:
            print(f"  skipped history match {match.root.name}: {exc}")
            continue
        match_rows = accumulate(events, surface)
        team_rows = [
            entry for entry in match_rows if entry.team_id == match.team_id
        ]
        for entry in team_rows:
            add(entry)
        print(
            f"  history match {match.root.name}: team {match.team_id}, "
            f"{len(team_rows)} player row(s), CSV {scored_path}"
        )
    return sorted(
        merged.values(),
        key=lambda entry: (
            -entry.out_total,
            -entry.xg,
            -(entry.passed + entry.dribbles),
            entry.player,
        ),
    )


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
                    "prog_dx",
                    "prog_dy",
                    "prog_distance",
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
                        f"{entry.prog_dx:.6f}",
                        f"{entry.prog_dy:.6f}",
                        f"{entry.prog_distance:.6f}",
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
        with tempfile.TemporaryDirectory(prefix="xt_history_") as tmp:
            temp_dir = Path(tmp)
            for raw_team in args.figure_team:
                team = str(raw_team).strip()
                team_rows = [entry for entry in rows if entry.team_id == team]
                if not team_rows:
                    raise SystemExit(f"No rows for team {team!r} in the list.")
                history = history_matches(workspace.root(), team)
                figure_rows = team_rows
                if history:
                    names = ", ".join(match.root.name for match in history)
                    print(
                        f"\nSection 3.4 history for {team_label(team)}: "
                        f"aggregating {len(history)} other collected match(es): "
                        f"{names}"
                    )
                    figure_rows = aggregate_history_rows(
                        team, rows, history, surface, temp_dir
                    )
                color = TEAM_COLORS.get(team, "#2f6db3")
                if args.figure_type in ("in-out", "all"):
                    figure_path = (
                        figure_dir / f"xt_in_vs_xt_out_{team_slug(team)}.png"
                    )
                    drew = draw_xt_in_out_scatter(
                        [
                            (entry.player, entry.total, entry.out_total)
                            for entry in figure_rows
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
                            for entry in figure_rows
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
