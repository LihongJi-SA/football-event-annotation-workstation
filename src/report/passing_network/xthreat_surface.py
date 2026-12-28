"""Helpers for using the expected-threat surface in the passing network.

The xThreat model itself lives in :mod:`xthreat` in this folder. This module
provides the two things the passing-network model needs: a coordinate -> tile
mapping (re-exported from :mod:`xthreat`) and a loader for a pre-trained
48-value surface.
"""

from pathlib import Path
from typing import Optional, Union

import numpy as np

from xthreat import get_tile_id

__all__ = ["get_tile_id", "load_seasonal_xthreat"]


def load_seasonal_xthreat(path: Optional[Union[str, Path]] = None) -> np.ndarray:
    """Load a pre-trained xThreat surface (one value per pitch tile)."""
    if path is None:
        path = Path(__file__).resolve().with_name("seasonal_xThreat.csv")
    return np.genfromtxt(path, delimiter=",")
