"""Data types shared by the passing-network and expected-threat models.

There is no match-retrieval layer any more: the only input is the event CSV,
which ``csv_adapter.load_event_data`` turns into an :class:`EventData` and
``csv_adapter.load_xthreat_events`` into :class:`XThreatEvents`.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, TypeAlias

import numpy as np


@dataclass
class PlayerCoordinate:
    """A point on the normalized pitch (0-100 in x and y)."""

    x: float
    y: float


@dataclass
class PassEvent:
    """One pass (or cross), in normalized Opta-style coordinates (0-100).

    ``successful`` comes from the CSV ``score`` column (1 completed to a
    teammate, 0 not completed); legacy rows without a score keep True, as
    before. Coordinates are already rotated so both teams attack toward
    x=100 (see ``csv_adapter.infer_attack_directions``). A cross without a
    recorded recipient keeps an empty ``destination_player``; its origin and
    destination still describe the played ball.
    """

    origin_player: str
    destination_player: str
    team_id: str = ""
    time: float = 0.0
    origin_pos_x: float = 0.0
    origin_pos_y: float = 0.0
    destination_pos_x: float = 0.0
    destination_pos_y: float = 0.0
    successful: bool = True


@dataclass
class DribbleEvent:
    """One dribble, in normalized attack-right coordinates (0-100)."""

    player: str
    team_id: str = ""
    time: float = 0.0
    origin_pos_x: float = 0.0
    origin_pos_y: float = 0.0
    destination_pos_x: float = 0.0
    destination_pos_y: float = 0.0
    successful: bool = True


@dataclass
class ActionAttempt:
    """One pass/cross or dribble attempt, located or not, with its outcome."""

    team_id: str
    player: str
    kind: str
    successful: bool = True


@dataclass
class ShotEvent:
    """Where a player took a shot, in normalized attack-right coordinates."""

    player: str
    team_id: str = ""
    time: float = 0.0
    pos_x: float = 0.0
    pos_y: float = 0.0
    xg: float = 0.0
    """The shot's xG (the CSV ``xg`` cell), 0.0 when the cell is blank."""
    scored: bool = False
    """True when the CSV ``score`` flag marks the shot as a goal."""


@dataclass
class PenaltyEvent:
    """One penalty attempt.

    A penalty has no pitch location, so it contributes no xT tile; it is kept
    only so the shooter's accumulated xG includes it.
    """

    player: str
    team_id: str = ""
    time: float = 0.0
    xg: float = 0.0
    scored: bool = False
    """True when the CSV ``score`` flag marks the penalty as a goal."""


@dataclass
class EventData:
    """Everything the passing-network model needs from one event CSV."""

    match_id: str = ""
    match_end: float = 0.0
    team_ids: List[str] = field(default_factory=list)
    team_names: Dict[str, str] = field(default_factory=dict)
    passes: List[PassEvent] = field(default_factory=list)
    dribbles: List[DribbleEvent] = field(default_factory=list)
    shots: List[ShotEvent] = field(default_factory=list)
    penalties: List[PenaltyEvent] = field(default_factory=list)
    action_attempts: List[ActionAttempt] = field(default_factory=list)
    attack_directions: Dict[Tuple[str, str], str] = field(default_factory=dict)
    skipped_passes: int = 0
    skipped_dribbles: int = 0
    skipped_shots: int = 0
    skipped_penalties: int = 0


TileID: TypeAlias = int
"""Index of a tile in the 8 x 6 pitch graph (0-47)."""

ConversionRate: TypeAlias = float
"""Goals (or summed xG) divided by shots inside one tile."""


@dataclass
class TileStateDistribution:
    """Probability that play in a tile ends as a shot or as a pass."""

    shot_prob: float
    pass_prob: float


@dataclass
class TileVertex:
    x: float
    y: float


@dataclass
class TilePosFeatures:
    top_left_x: float
    top_left_y: float
    bot_right_x: float
    bot_right_y: float
    center_x: float
    center_y: float


@dataclass
class TileStatsFeatures:
    shot_count: float
    goal_count: float
    pass_count_surface: np.ndarray
