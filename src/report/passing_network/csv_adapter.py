"""Adapt the match event CSV to the passing-network and expected-threat models.

Expected CSV columns (header whitespace is ignored):

    half, time, team, from, from_x, from_y, to, to_x, to_y, event, score, xg

``xg`` is optional. Two readers share the same parsing and the same coordinate
frame:

* :func:`load_event_data` -> ``EventData`` for the passing network;
* :func:`load_xthreat_events` -> ``XThreatEvents`` for the xThreat model.

The adapter does not retrieve match metadata from anywhere: the CSV is the
only input, its ``team`` column values (``"1"`` and ``"2"``) are the team ids,
and each team's display name comes from the ``team_names`` section of
``input/config.json`` (falling back to ``Team <id>``). Each team's attacking
direction is inferred per half from shot locations; the 105 x 68 metre
coordinates are normalized to
0-100 and rotated 180 degrees for a team attacking left, so every team attacks
toward x=100.

The source file has no lineup, substitution or pass-outcome columns, so no
lineup or substitution info is inferred and every pass is treated as
successful. ``cross`` rows are treated as passes: a cross with destination
coordinates enters the passing data even when its recipient player is blank.
"""

import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import workspace  # noqa: E402

from config import team_label
from data_type import (
    ActionAttempt,
    DribbleEvent,
    EventData,
    PassEvent,
    PenaltyEvent,
    ShotEvent,
)

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

def default_events_dir() -> Path:
    """The workspace's ``input/events`` folder."""
    return workspace.path("input", "events")

Coordinate = Tuple[float, float]
WeightedGoal = Tuple[Coordinate, float]
PassPair = Tuple[Coordinate, Coordinate]
DirectionKey = Tuple[str, str]


def read_event_rows(csv_path: Path) -> Iterable[Dict[str, str]]:
    """Yield rows with stripped keys and values."""
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            yield {
                str(key).strip(): (value.strip() if isinstance(value, str) else value)
                for key, value in row.items()
                if key is not None
            }


def _event_name(row: Dict[str, str]) -> str:
    return (row.get("event") or "").strip().lower()


def _team(row: Dict[str, str]) -> str:
    return (row.get("team") or "").strip()


def _half(row: Dict[str, str]) -> str:
    return (row.get("half") or "").strip()


def _player_from(row: Dict[str, str]) -> str:
    return (row.get("from") or "").strip()


def _player_to(row: Dict[str, str]) -> str:
    return (row.get("to") or "").strip()


def _valid_player_id(player_id: str) -> bool:
    """Player IDs in this file are numeric; reject malformed values like '88.5'."""
    return bool(player_id) and player_id.isdigit()


def _to_float(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _time(row: Dict[str, str]) -> Optional[float]:
    return _to_float(row.get("time"))


def _raw_coordinate(
    row: Dict[str, str], x_key: str, y_key: str
) -> Optional[Coordinate]:
    """Read a pitch coordinate and reject values outside 105 x 68."""
    x = _to_float(row.get(x_key))
    y = _to_float(row.get(y_key))
    if x is None or y is None:
        return None
    if not (0.0 <= x <= PITCH_LENGTH_M and 0.0 <= y <= PITCH_WIDTH_M):
        return None
    return x, y


def _normalize(coordinate: Coordinate, direction: str) -> Coordinate:
    x, y = coordinate
    x = x / PITCH_LENGTH_M * 100.0
    y = y / PITCH_WIDTH_M * 100.0
    if direction == "left":
        # Rotate the pitch 180 degrees so every team attacks toward x=100.
        x = 100.0 - x
        y = 100.0 - y
    return x, y


def infer_attack_directions(
    rows: Sequence[Dict[str, str]],
) -> Dict[DirectionKey, str]:
    """Infer each team's attacking direction in each half from shot locations."""
    shot_x_sum: Dict[DirectionKey, float] = {}
    shot_x_count: Dict[DirectionKey, int] = {}
    teams_by_half: Dict[str, set] = {}

    for row in rows:
        half, team = _half(row), _team(row)
        if not half or not team:
            continue
        teams_by_half.setdefault(half, set()).add(team)

        if _event_name(row) != "shot":
            continue
        coordinate = _raw_coordinate(row, "from_x", "from_y")
        if coordinate is None:
            continue
        key = (half, team)
        shot_x_sum[key] = shot_x_sum.get(key, 0.0) + coordinate[0]
        shot_x_count[key] = shot_x_count.get(key, 0) + 1

    directions: Dict[DirectionKey, str] = {}
    midpoint = PITCH_LENGTH_M / 2.0

    for half, teams in teams_by_half.items():
        ordered_teams = sorted(teams)
        try:
            even_half = int(half) % 2 == 0
        except ValueError:
            even_half = False

        for team in ordered_teams:
            key = (half, team)
            if shot_x_count.get(key):
                mean_x = shot_x_sum[key] / shot_x_count[key]
                directions[key] = "right" if mean_x >= midpoint else "left"
            else:
                base = "right" if team == ordered_teams[0] else "left"
                if even_half:
                    base = "left" if base == "right" else "right"
                directions[key] = base

    return directions


def find_event_csv(events_dir: Path) -> Path:
    """Return the single event CSV in ``events_dir``.

    The filename is not fixed: every ``*.csv`` in the folder is considered.
    Exactly one is expected, so a stale second file cannot be silently used.
    """
    events_dir = Path(events_dir)
    csv_files = sorted(events_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No event CSV found in {events_dir}")
    if len(csv_files) > 1:
        names = ", ".join(path.name for path in csv_files)
        raise ValueError(
            f"Expected exactly one event CSV in {events_dir}, found: {names}"
        )
    return csv_files[0]


def load_event_data(csv_path: Optional[Path] = None) -> EventData:
    """Parse the CSV into the in-memory input of the passing-network model.

    With no path, the single CSV in ``input/events`` is loaded.
    """
    if csv_path is None:
        csv_path = find_event_csv(default_events_dir())
    csv_path = Path(csv_path)
    rows = list(read_event_rows(csv_path))
    directions = infer_attack_directions(rows)

    teams = sorted({_team(row) for row in rows if _team(row)})
    if len(teams) < 2:
        raise ValueError("The event CSV must contain two teams.")

    # Team ids are the values of the team column; display names come from the
    # team_names config section.
    names = {team: team_label(team) for team in teams}

    passes: List[PassEvent] = []
    dribbles: List[DribbleEvent] = []
    shots: List[ShotEvent] = []
    penalties: List[PenaltyEvent] = []
    action_attempts: List[ActionAttempt] = []
    skipped_passes = 0
    skipped_dribbles = 0
    skipped_shots = 0
    skipped_penalties = 0

    for row in rows:
        event = _event_name(row)
        if event == "penalty":
            # Penalties have no pitch location, so they take no part in the
            # surface; the shooter still earns the penalty's xG.
            team = _team(row)
            player = _player_from(row)
            penalty_time = _time(row)
            if (
                not team
                or not _valid_player_id(player)
                or penalty_time is None
            ):
                skipped_penalties += 1
                continue
            xg = _to_float(row.get("xg"))
            penalties.append(
                PenaltyEvent(
                    player=player,
                    team_id=team,
                    time=penalty_time,
                    xg=max(0.0, xg) if xg is not None else 0.0,
                    scored=_score_flag(row) is True,
                )
            )
            continue

        if event not in ("pass", "cross", "dribble", "shot"):
            continue

        half, team = _half(row), _team(row)
        origin_player = _player_from(row)
        origin = _raw_coordinate(row, "from_x", "from_y")
        time = _time(row)

        if (
            not half
            or not team
            or not _valid_player_id(origin_player)
            or origin is None
            or time is None
        ):
            if event in ("pass", "cross"):
                skipped_passes += 1
            elif event == "dribble":
                skipped_dribbles += 1
            else:
                skipped_shots += 1
            continue

        direction = directions.get((half, team), "right")
        origin_norm = _normalize(origin, direction)

        if event == "shot":
            xg = _to_float(row.get("xg"))
            shots.append(
                ShotEvent(
                    player=origin_player,
                    team_id=team,
                    time=time,
                    pos_x=origin_norm[0],
                    pos_y=origin_norm[1],
                    xg=max(0.0, xg) if xg is not None else 0.0,
                    scored=_score_flag(row) is True,
                )
            )
            continue

        destination = _raw_coordinate(row, "to_x", "to_y")
        successful = _action_successful(row, destination is not None)
        action_attempts.append(
            ActionAttempt(
                team_id=team,
                player=origin_player,
                kind="dribble" if event == "dribble" else "pass",
                successful=successful,
            )
        )
        if event in ("pass", "cross"):
            destination_player = _player_to(row)
            if destination is None:
                skipped_passes += 1
                continue
            if not _valid_player_id(destination_player):
                if event == "pass":
                    skipped_passes += 1
                    continue
                destination_player = ""
            destination_norm = _normalize(destination, direction)
            passes.append(
                PassEvent(
                    origin_player=origin_player,
                    destination_player=destination_player,
                    team_id=team,
                    time=time,
                    origin_pos_x=origin_norm[0],
                    origin_pos_y=origin_norm[1],
                    destination_pos_x=destination_norm[0],
                    destination_pos_y=destination_norm[1],
                    successful=successful,
                )
            )
        else:  # dribble
            if destination is None:
                skipped_dribbles += 1
                continue
            destination_norm = _normalize(destination, direction)
            dribbles.append(
                DribbleEvent(
                    player=origin_player,
                    team_id=team,
                    time=time,
                    origin_pos_x=origin_norm[0],
                    origin_pos_y=origin_norm[1],
                    destination_pos_x=destination_norm[0],
                    destination_pos_y=destination_norm[1],
                    successful=successful,
                )
            )

    times = [value for row in rows if (value := _time(row)) is not None]
    match_end = max(times) if times else 0.0

    return EventData(
        match_id=csv_path.stem,
        match_end=match_end,
        team_ids=teams,
        team_names=names,
        passes=passes,
        dribbles=dribbles,
        shots=shots,
        penalties=penalties,
        action_attempts=action_attempts,
        attack_directions=directions,
        skipped_passes=skipped_passes,
        skipped_dribbles=skipped_dribbles,
        skipped_shots=skipped_shots,
        skipped_penalties=skipped_penalties,
    )


# --------------------------------------------------------------------------
# xThreat input
# --------------------------------------------------------------------------


@dataclass
class XThreatEvents:
    """Everything the xThreat model needs from one event CSV."""

    shots: List[Coordinate] = field(default_factory=list)
    goal_weights: List[WeightedGoal] = field(default_factory=list)
    passes: List[PassPair] = field(default_factory=list)
    dribbles: List[PassPair] = field(default_factory=list)
    on_target_shots: List[Coordinate] = field(default_factory=list)
    attack_directions: Dict[DirectionKey, str] = field(default_factory=dict)
    team_names: Dict[str, str] = field(default_factory=dict)
    match_end: float = 0.0
    skipped_shots: int = 0
    skipped_passes: int = 0
    skipped_dribbles: int = 0
    skipped_penalties: int = 0
    penalty_on_target: int = 0
    missing_goal_weight: int = 0
    shots_by_team: Dict[str, int] = field(default_factory=dict)
    on_target_by_team: Dict[str, int] = field(default_factory=dict)


def _score_flag(row: Dict[str, str]) -> Optional[bool]:
    """The per-event ``score`` flag: 1 marks a completed pass, successful
    dribble, received cross, or scored shot/penalty; 0 marks an unsuccessful
    one. Returns ``None`` when the cell is blank (legacy rows)."""
    value = _to_float(row.get("score"))
    if value is None:
        return None
    return value > 0.5


def _action_successful(row: Dict[str, str], located: bool) -> bool:
    """Outcome of a pass/cross or dribble row.

    Uses the ``score`` flag when present; a legacy row without one is treated
    as successful when it records destination coordinates, as before.
    """
    scored = _score_flag(row)
    if scored is not None:
        return scored
    return located


def _goal_weight(row: Dict[str, str]) -> Optional[float]:
    """Goal reward for one shot row.

    Every shot is rewarded with its xG, scored or not. Without an xG value a
    scored shot falls back to the full reward 1.0 and an un-scored shot to
    0.0. Returns ``None`` only when the row has neither a score flag nor xG.
    """
    xg = _to_float(row.get("xg"))
    if xg is not None:
        return max(0.0, xg)
    scored = _score_flag(row)
    if scored is None:
        return None
    return 1.0 if scored else 0.0


def load_xthreat_events(
    csv_path: Optional[Path] = None, team: Optional[str] = None
) -> XThreatEvents:
    """Parse the CSV into shots, goal weights, passes and dribbles.

    With no path, the single CSV in ``input/events`` is loaded. ``team``
    restricts the parsed events to one team's rows; attack directions are
    still inferred from the whole file so the rotation is unchanged.
    """
    if csv_path is None:
        csv_path = find_event_csv(default_events_dir())
    csv_path = Path(csv_path)
    rows = list(read_event_rows(csv_path))
    directions = infer_attack_directions(rows)

    teams = sorted({_team(row) for row in rows if _team(row)})
    events = XThreatEvents(
        attack_directions=directions,
        team_names={team: team_label(team) for team in teams},
    )
    team_filter = str(team) if team is not None else None

    for row in rows:
        event = _event_name(row)
        half, row_team = _half(row), _team(row)
        if team_filter is not None and row_team != team_filter:
            continue

        if event in ("pass", "cross", "dribble"):
            origin = _raw_coordinate(row, "from_x", "from_y")
            destination = _raw_coordinate(row, "to_x", "to_y")
            if origin is None or destination is None or not half or not row_team:
                if event == "dribble":
                    events.skipped_dribbles += 1
                else:
                    events.skipped_passes += 1
                continue
            direction = directions.get((half, row_team), "right")
            move = (
                _normalize(origin, direction),
                _normalize(destination, direction),
            )
            if event == "dribble":
                events.dribbles.append(move)
            else:
                events.passes.append(move)

        elif event == "shot":
            coordinate = _raw_coordinate(row, "from_x", "from_y")
            if coordinate is None or not half or not row_team:
                events.skipped_shots += 1
                continue
            direction = directions.get((half, row_team), "right")
            normalized = _normalize(coordinate, direction)

            weight = _goal_weight(row)
            if weight is None:
                events.missing_goal_weight += 1
                weight = 0.0

            events.shots.append(normalized)
            events.goal_weights.append((normalized, weight))
            events.shots_by_team[row_team] = (
                events.shots_by_team.get(row_team, 0) + 1
            )

            if _score_flag(row):
                events.on_target_shots.append(normalized)
                events.on_target_by_team[row_team] = (
                    events.on_target_by_team.get(row_team, 0) + 1
                )

        elif event == "penalty":
            # Penalties carry no location, so they are outside the open-play
            # xThreat surface. Count the scored ones so the exclusion is visible.
            events.skipped_penalties += 1
            if _score_flag(row):
                events.penalty_on_target += 1

    times = [value for row in rows if (value := _time(row)) is not None]
    events.match_end = max(times) if times else 0.0

    return events
