"""Expected threat (xThreat) model.

The pitch is an 8x6 grid of states (``PitchMeta``). A Markov chain is estimated from shots,
goals and ball-movement transitions (passes, and optionally dribbles/carries),
then value iteration produces one xThreat value per tile.

All events are supplied in memory; this module has no database dependency.
"""

import math
from typing import Dict, Iterable, Sequence, Tuple, Union

import networkx as nx
import numpy as np

from PitchData import pitch_graph
from config import EPOCHS, PitchMeta
from data_type import (
    ConversionRate,
    PlayerCoordinate,
    TileID,
    TileStateDistribution,
    TileStatsFeatures,
)

CoordinateLike = Union[PlayerCoordinate, Sequence[float]]
PassLike = Tuple[CoordinateLike, CoordinateLike]


_TILE_IDS: Tuple[int, ...] | None = None
_TILE_CENTERS: Tuple[Tuple[float, float], ...] | None = None


def _tile_lookup() -> Tuple[Tuple[int, ...], Tuple[Tuple[float, float], ...]]:
    global _TILE_IDS, _TILE_CENTERS
    if _TILE_IDS is None or _TILE_CENTERS is None:
        ids = []
        centers = []
        for tile_id in pitch_graph.nodes:
            pos_info = pitch_graph.nodes[tile_id]["pos_info"]
            ids.append(tile_id)
            centers.append((pos_info.center_x, pos_info.center_y))
        _TILE_IDS = tuple(ids)
        _TILE_CENTERS = tuple(centers)
    return _TILE_IDS, _TILE_CENTERS


def get_tile_id(player_pos: PlayerCoordinate) -> int:
    """Return the tile whose center is closest to ``player_pos``."""
    ids, centers = _tile_lookup()
    player_x, player_y = player_pos.x, player_pos.y
    best_id = ids[0]
    best_distance = float("inf")
    for index, (center_x, center_y) in enumerate(centers):
        current_distance = math.sqrt(
            (player_x - center_x) ** 2 + (player_y - center_y) ** 2
        )
        if current_distance < best_distance:
            best_distance = current_distance
            best_id = ids[index]
    return best_id


class xThreat:
    """Expected-threat surface estimated with value iteration.

    Example
    -------
    >>> model = xThreat()
    >>> surface = model.fit(
    ...     shots=[(85, 50), (90, 45)],
    ...     goals=[(90, 45)],
    ...     passes=[((60, 50), (70, 50))],
    ...     epochs=5,
    ... )
    >>> model.surface_2d().shape
    (6, 8)
    """

    def __init__(self):
        self.pitch_graph: nx.Graph = pitch_graph
        self.xThreat_surface: np.ndarray = np.zeros(len(self.pitch_graph.nodes))

        self._state_prob_distribution_dict: Dict[TileID, TileStateDistribution] = {}
        self._tile_conversion_dict: Dict[TileID, ConversionRate] = {}
        self._tile_pass_distribution_dict: Dict[TileID, np.ndarray] = {}

    @staticmethod
    def _to_coordinate(value: CoordinateLike) -> PlayerCoordinate:
        if isinstance(value, PlayerCoordinate):
            return value
        x, y = value
        return PlayerCoordinate(float(x), float(y))

    def fit(
        self,
        shots: Iterable[CoordinateLike],
        goals: Iterable[CoordinateLike],
        passes: Iterable[PassLike],
        epochs: int = EPOCHS,
        verbose: bool = True,
    ) -> np.ndarray:
        """Estimate the xThreat surface from shot, goal and pass locations.

        Parameters
        ----------
        shots, goals:
            Iterables of ``(x, y)`` tuples or ``PlayerCoordinate`` objects.
        passes:
            Iterable of ``(origin, destination)`` ball-movement pairs, where
            each point is an ``(x, y)`` tuple or ``PlayerCoordinate``. Passes
            are the canonical transition; dribbles/carries may be included.
        epochs:
            Number of value-iteration passes.
        verbose:
            Print the loss after each epoch.

        Returns
        -------
        np.ndarray
            A copy of the 48-value xThreat surface.
        """
        return self.fit_weighted(
            shots=shots,
            goals=((goal, 1.0) for goal in goals),
            passes=passes,
            epochs=epochs,
            verbose=verbose,
        )

    def fit_weighted(
        self,
        shots: Iterable[CoordinateLike],
        goals: Iterable[Tuple[CoordinateLike, float]],
        passes: Iterable[PassLike],
        epochs: int = EPOCHS,
        verbose: bool = True,
    ) -> np.ndarray:
        """Estimate the surface with weighted goal rewards (e.g. shot xG).

        ``goals`` is an iterable of ``(coordinate, weight)`` pairs. Each weight
        is added to its tile's reward; the tile's conversion term is the *sum*
        of those rewards, not the per-shot average. Weight 1.0 gives the
        goal-count model; using xG sums a tile's expected goals instead.

        Parameters
        ----------
        shots, passes:
            See :meth:`fit`.
        goals:
            Iterable of ``(coordinate, weight)`` pairs. The weight is added to
            the tile's goal_count (it may be fractional).
        epochs:
            Number of value-iteration passes.
        verbose:
            Print the loss after each epoch.

        Returns
        -------
        np.ndarray
            A copy of the 48-value xThreat surface.
        """
        self._reset_stats()
        self.xThreat_surface = np.zeros(len(self.pitch_graph.nodes))

        self._load_events(shots, goals, passes)
        self._train(epochs=epochs, verbose=verbose)
        return self.xThreat_surface.copy()

    def surface_2d(self) -> np.ndarray:
        """The xThreat surface reshaped to the pitch grid (6 x 8)."""
        return self.xThreat_surface.reshape(PitchMeta.y, PitchMeta.x)

    def value_at(self, x: float, y: float) -> float:
        """xThreat value of the tile nearest to ``(x, y)``."""
        return float(self.xThreat_surface[get_tile_id(PlayerCoordinate(x, y))])

    def _reset_stats(self) -> None:
        for tile_id in self.pitch_graph.nodes:
            stats_info: TileStatsFeatures = self.pitch_graph.nodes[tile_id]["stats_info"]
            stats_info.shot_count = 0.0
            stats_info.goal_count = 0.0
            stats_info.pass_count_surface = np.zeros_like(
                stats_info.pass_count_surface
            )

    def _load_events(
        self,
        shots: Iterable[CoordinateLike],
        goals: Iterable[Tuple[CoordinateLike, float]],
        passes: Iterable[PassLike],
    ) -> None:
        for shot in shots:
            tile_id = get_tile_id(self._to_coordinate(shot))
            stats_info: TileStatsFeatures = self.pitch_graph.nodes[tile_id]["stats_info"]
            stats_info.shot_count += 1

        for goal, weight in goals:
            tile_id = get_tile_id(self._to_coordinate(goal))
            stats_info: TileStatsFeatures = self.pitch_graph.nodes[tile_id]["stats_info"]
            stats_info.goal_count += float(weight)

        for origin, destination in passes:
            origin_tile_id = get_tile_id(self._to_coordinate(origin))
            destination_tile_id = get_tile_id(self._to_coordinate(destination))
            stats_info: TileStatsFeatures = self.pitch_graph.nodes[origin_tile_id][
                "stats_info"
            ]
            stats_info.pass_count_surface[destination_tile_id] += 1

    def _get_state_prob_distribution(self) -> None:
        for tile_id in self.pitch_graph.nodes:
            stats_info: TileStatsFeatures = self.pitch_graph.nodes[tile_id]["stats_info"]
            shot_count = stats_info.shot_count
            pass_count = np.sum(stats_info.pass_count_surface)
            shot_pass_sum = shot_count + pass_count

            shot_prob = shot_count / shot_pass_sum if shot_pass_sum > 0 else 0
            pass_prob = pass_count / shot_pass_sum if shot_pass_sum > 0 else 0

            self._state_prob_distribution_dict[tile_id] = TileStateDistribution(
                shot_prob, pass_prob
            )

    def _get_tile_conversion(self) -> None:
        """Total shot reward per tile — summed, not averaged.

        ``goal_count`` already accumulates the reward of every shot in the
        tile (xG, or 1.0 per goal for the count model), so it is used directly
        instead of being divided by the tile's shot count.
        """
        for tile_id in self.pitch_graph.nodes:
            stats_info: TileStatsFeatures = self.pitch_graph.nodes[tile_id]["stats_info"]
            self._tile_conversion_dict[tile_id] = float(stats_info.goal_count)

    def _get_pass_distribution(self) -> None:
        for tile_id in self.pitch_graph.nodes:
            stats_info: TileStatsFeatures = self.pitch_graph.nodes[tile_id]["stats_info"]
            pass_count_surface = stats_info.pass_count_surface
            total_pass_count = np.sum(pass_count_surface)

            self._tile_pass_distribution_dict[tile_id] = (
                pass_count_surface / total_pass_count
                if total_pass_count != 0
                else np.zeros_like(pass_count_surface)
            )

    def _compute_xThreat(self, _xThreat: np.ndarray) -> np.ndarray:
        self._get_state_prob_distribution()
        self._get_tile_conversion()
        self._get_pass_distribution()

        assert _xThreat.shape[0] == len(self.pitch_graph.nodes), (
            "xThreat shape does not match pitch graph key number"
        )

        current_xThreat = _xThreat.copy()
        for tile_id in self.pitch_graph.nodes:
            assert self._tile_pass_distribution_dict[tile_id].shape == _xThreat.shape, (
                "Transmission matrix does not match xThreat shape"
            )

            pass_payoff = np.sum(
                self._tile_pass_distribution_dict[tile_id] * current_xThreat
            )
            pass_value = self._state_prob_distribution_dict[tile_id].pass_prob * pass_payoff
            shot_value = (
                self._state_prob_distribution_dict[tile_id].shot_prob
                * self._tile_conversion_dict[tile_id]
            )
            _xThreat[tile_id] = pass_value + shot_value

        return _xThreat

    def _train(self, epochs: int = EPOCHS, verbose: bool = True) -> np.ndarray:
        for epoch in range(epochs):
            xThreat_buffer = self.xThreat_surface.copy()
            self.xThreat_surface = self._compute_xThreat(self.xThreat_surface)
            error = abs(float(np.sum(xThreat_buffer - self.xThreat_surface)))
            if verbose:
                print(f"epoch: {epoch + 1} -> loss: {error}")
        return self.xThreat_surface
