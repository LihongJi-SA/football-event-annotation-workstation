"""Team passing networks built directly from parsed event data.

There is no match-retrieval / starting-XI / substitution step. Every player
who appears as a passer or receiver for a team during the whole match is a
node of that team's network.

The edge attribute is a weight dictionary over the two supported components::

    {"pass_count": 1, "xT": 0}   # edges are pass counts
    {"pass_count": 0, "xT": 1}   # edges are accumulated xThreat added
    {"pass_count": 1, "xT": 1}   # mixed edge weight

Two products are offered:

* a dense ``n x n`` matrix over the whole match (the default model output);
* a period network (``start <= time < end``) that carries the graph needed for
  visualization: nodes are positioned at the player's average pass *start*
  point (or, for a receiving view, at the average point where they received a
  pass), node size uses the total edge weight the player accumulated (passes
  made, or xT added), and edge width uses the configured edge weight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np

from PitchData import pitch_graph
from config import team_label
from data_type import EventData, PassEvent, PlayerCoordinate
from i18n import tr
from xthreat_surface import get_tile_id, load_seasonal_xthreat

EDGE_ATTRIBUTES = ("pass_count", "xT")
EdgeWeights = Dict[str, float]

_EDGE_ALIASES = {
    "pass_count": "pass_count",
    "pass": "pass_count",
    "count": "pass_count",
    "xT": "xT",
    "xt": "xT",
    "xthreat": "xT",
    "x_threat": "xT",
}


def normalize_edge_attribute(
    edge_attribute: Union[str, Mapping[str, float]],
) -> EdgeWeights:
    """Return ``{"pass_count": w, "xT": w}`` with non-negative weights."""
    if isinstance(edge_attribute, str):
        key = _EDGE_ALIASES.get(edge_attribute.strip())
        if key is None:
            raise ValueError(
                f"Unknown edge attribute {edge_attribute!r}; "
                f"use {EDGE_ATTRIBUTES} or a weight dict."
            )
        return {
            attribute: (1.0 if attribute == key else 0.0)
            for attribute in EDGE_ATTRIBUTES
        }

    if not isinstance(edge_attribute, Mapping):
        raise ValueError(
            "edge_attribute must be a dict like "
            '{"pass_count": 1, "xT": 0}, got '
            f"{type(edge_attribute).__name__}."
        )

    unknown = set(edge_attribute) - set(EDGE_ATTRIBUTES)
    if unknown:
        raise ValueError(
            f"Unknown edge attribute key(s) {sorted(unknown)}; "
            f"allowed: {list(EDGE_ATTRIBUTES)}."
        )

    weights = {
        attribute: float(edge_attribute.get(attribute, 0.0))
        for attribute in EDGE_ATTRIBUTES
    }
    if any(value < 0 for value in weights.values()):
        raise ValueError(f"Edge weights must be non-negative, got {weights}.")
    if not any(value > 0 for value in weights.values()):
        raise ValueError("At least one edge weight must be greater than zero.")
    return weights


def edge_slug(weights: EdgeWeights) -> str:
    """Short filename-safe label, e.g. ``pass_count`` or ``pass_count_xthreat``."""
    weights = normalize_edge_attribute(weights)
    parts = []
    if weights["pass_count"]:
        parts.append("pass_count")
    if weights["xT"]:
        parts.append("xthreat")
    return "_".join(parts)


def edge_label(weights: EdgeWeights) -> str:
    """Human-readable label used in figure titles, without the weights."""
    weights = normalize_edge_attribute(weights)
    parts = []
    if weights["pass_count"]:
        parts.append(tr("传球次数", "Pass count"))
    if weights["xT"]:
        parts.append(tr("预期威胁", "xThreat"))
    return " + ".join(parts)


def _ordered_players(passes: Sequence[PassEvent]) -> List[str]:
    """Players in first-appearance order (passer before receiver per pass)."""
    seen: Dict[str, None] = {}
    for pass_event in passes:
        for player in (pass_event.origin_player, pass_event.destination_player):
            if player:
                seen.setdefault(player, None)
    return list(seen)


def _mean_position(points: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    if not points:
        # A player without a usable sample is drawn at the pitch centre.
        return (50.0, 50.0)
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )


@dataclass
class PeriodNetwork:
    """A team's passing network restricted to one time window."""

    team_id: str
    team_name: str
    start: float
    end: float
    edge_attribute: EdgeWeights
    players: List[str]
    index: Dict[str, int]
    matrix: np.ndarray
    graph: nx.DiGraph
    positions: Dict[str, Tuple[float, float]]
    receive_positions: Dict[str, Tuple[float, float]]
    out_pass_counts: Dict[str, int]
    in_pass_counts: Dict[str, int]
    out_weights: Dict[str, float]
    in_weights: Dict[str, float]
    total_passes: int


class TeamPassingNetwork:
    """Whole-match passes of one team and derived matrices / period networks."""

    def __init__(
        self,
        events: EventData,
        team_id: str,
        xthreat_surface: Optional[np.ndarray] = None,
    ):
        self.events = events
        self.team_id = team_id
        self.team_name = events.team_names.get(team_id) or team_label(team_id)
        self.xthreat_surface = xthreat_surface

        self.passes: List[PassEvent] = [
            pass_event
            for pass_event in events.passes
            if pass_event.team_id == team_id
        ]
        # Every player of this team who appears anywhere in the match.
        self.players: List[str] = _ordered_players(self.passes)
        self.index: Dict[str, int] = {
            player: index for index, player in enumerate(self.players)
        }

    # ------------------------------------------------------------------ xT
    def surface(self) -> np.ndarray:
        if self.xthreat_surface is None:
            self.xthreat_surface = load_seasonal_xthreat()
        surface = np.asarray(self.xthreat_surface, dtype=float)
        if surface.ndim != 1 or surface.shape[0] != len(pitch_graph.nodes):
            raise ValueError(
                "xThreat surface must be a 1-D array of length "
                f"{len(pitch_graph.nodes)}, got shape {surface.shape}."
            )
        return surface

    # ------------------------------------------------------------- matrices
    def whole_match_matrix(
        self, edge_attribute: Union[str, Mapping[str, float]] = "pass_count"
    ) -> np.ndarray:
        """Dense matrix over every team player for the whole match."""
        return self._weighted_matrix(
            self.passes, self.players, edge_attribute
        )

    def _weighted_matrix(
        self,
        passes: Sequence[PassEvent],
        players: Sequence[str],
        edge_attribute: Union[str, Mapping[str, float]],
    ) -> np.ndarray:
        weights = normalize_edge_attribute(edge_attribute)
        matrix = np.zeros((len(players), len(players)), dtype=float)

        if weights["pass_count"]:
            matrix += weights["pass_count"] * self._pass_count_matrix(
                passes, players
            )
        if weights["xT"]:
            matrix += weights["xT"] * self._xthreat_matrix(passes, players)
        return matrix

    @staticmethod
    def _pass_count_matrix(
        passes: Sequence[PassEvent], players: Sequence[str]
    ) -> np.ndarray:
        index = {player: position for position, player in enumerate(players)}
        matrix = np.zeros((len(players), len(players)), dtype=float)
        for pass_event in passes:
            origin = index.get(pass_event.origin_player)
            destination = index.get(pass_event.destination_player)
            if origin is None or destination is None:
                continue
            matrix[origin, destination] += 1.0
        return matrix

    def _xthreat_matrix(
        self, passes: Sequence[PassEvent], players: Sequence[str]
    ) -> np.ndarray:
        surface = self.surface()
        index = {player: position for position, player in enumerate(players)}
        matrix = np.zeros((len(players), len(players)), dtype=float)
        for pass_event in passes:
            origin = index.get(pass_event.origin_player)
            destination = index.get(pass_event.destination_player)
            if origin is None or destination is None:
                continue
            origin_tile = get_tile_id(
                PlayerCoordinate(
                    pass_event.origin_pos_x, pass_event.origin_pos_y
                )
            )
            destination_tile = get_tile_id(
                PlayerCoordinate(
                    pass_event.destination_pos_x, pass_event.destination_pos_y
                )
            )
            threat_added = max(
                0.0, float(surface[destination_tile] - surface[origin_tile])
            )
            matrix[origin, destination] += threat_added
        return matrix

    # ------------------------------------------------------------ time slice
    def period_network(
        self,
        start: float,
        end: float,
        edge_attribute: Union[str, Mapping[str, float]] = "pass_count",
    ) -> PeriodNetwork:
        """Build the graph and matrix for the window ``[start, end)``."""
        if start > end:
            raise ValueError(f"start ({start}) must not be after end ({end}).")
        weights = normalize_edge_attribute(edge_attribute)

        passes = [p for p in self.passes if start <= p.time < end]
        players = _ordered_players(passes)
        matrix = self._weighted_matrix(passes, players, weights)
        positions = self._average_positions(passes, players, receiving=False)
        receive_positions = self._average_positions(
            passes, players, receiving=True
        )
        out_pass_counts = self._pass_counts(passes, players, received=False)
        in_pass_counts = self._pass_counts(passes, players, received=True)
        out_weights = {
            player: float(matrix[row].sum())
            for row, player in enumerate(players)
        }
        in_weights = {
            player: float(matrix[:, column].sum())
            for column, player in enumerate(players)
        }
        graph = self._positive_weight_graph(players, matrix)

        return PeriodNetwork(
            team_id=self.team_id,
            team_name=self.team_name,
            start=start,
            end=end,
            edge_attribute=weights,
            players=players,
            index={player: index for index, player in enumerate(players)},
            matrix=matrix,
            graph=graph,
            positions=positions,
            receive_positions=receive_positions,
            out_pass_counts=out_pass_counts,
            in_pass_counts=in_pass_counts,
            out_weights=out_weights,
            in_weights=in_weights,
            total_passes=len(passes),
        )

    @staticmethod
    def _average_positions(
        passes: Sequence[PassEvent],
        players: Sequence[str],
        receiving: bool = False,
    ) -> Dict[str, Tuple[float, float]]:
        """Mean pass position per player in the model's attack-right frame.

        With ``receiving=False`` the player's average pass *origin* point is
        used (where they pass from), falling back to destinations for players
        who never passed. With ``receiving=True`` it is the average point where
        they *received* a pass, falling back to origins for players who never
        received one.
        """
        own_points: Dict[str, List[Tuple[float, float]]] = {
            player: [] for player in players
        }
        other_points: Dict[str, List[Tuple[float, float]]] = {
            player: [] for player in players
        }

        for pass_event in passes:
            origin_player = pass_event.origin_player
            origin_point = (
                pass_event.origin_pos_x,
                pass_event.origin_pos_y,
            )
            destination_player = pass_event.destination_player
            destination_point = (
                pass_event.destination_pos_x,
                pass_event.destination_pos_y,
            )
            if receiving:
                own_player, own_point = destination_player, destination_point
                other_player, other_point = origin_player, origin_point
            else:
                own_player, own_point = origin_player, origin_point
                other_player, other_point = destination_player, destination_point

            if own_player in own_points:
                own_points[own_player].append(own_point)
            if other_player in other_points:
                other_points[other_player].append(other_point)

        positions: Dict[str, Tuple[float, float]] = {}
        for player in players:
            samples = own_points[player] or other_points[player]
            positions[player] = _mean_position(samples)
        return positions

    @staticmethod
    def _pass_counts(
        passes: Sequence[PassEvent],
        players: Sequence[str],
        received: bool = False,
    ) -> Dict[str, int]:
        """Passes each player made, or (``received=True``) received."""
        counts = {player: 0 for player in players}
        for pass_event in passes:
            player = (
                pass_event.destination_player
                if received
                else pass_event.origin_player
            )
            if player in counts:
                counts[player] += 1
        return counts

    @staticmethod
    def _positive_weight_graph(
        players: Sequence[str], matrix: np.ndarray
    ) -> nx.DiGraph:
        graph = nx.DiGraph()
        graph.add_nodes_from(players)
        for row, passer in enumerate(players):
            for column, receiver in enumerate(players):
                if row == column:
                    continue
                weight = float(matrix[row, column])
                if weight > 0.0:
                    graph.add_edge(passer, receiver, weight=weight)
        return graph
