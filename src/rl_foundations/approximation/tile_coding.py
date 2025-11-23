"""Simple deterministic tile coding for two continuous dimensions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class TileCoder:
    """Map position, velocity, and action to sparse overlapping tile features."""

    position_range: tuple[float, float]
    velocity_range: tuple[float, float]
    n_actions: int
    n_tilings: int = 8
    tiles_per_dimension: int = 8

    def __post_init__(self) -> None:
        """Validate feature-space dimensions and ranges."""
        if self.position_range[0] >= self.position_range[1]:
            raise ValueError("position_range must have increasing bounds")
        if self.velocity_range[0] >= self.velocity_range[1]:
            raise ValueError("velocity_range must have increasing bounds")
        if self.n_actions <= 0:
            raise ValueError("n_actions must be positive")
        if self.n_tilings <= 0:
            raise ValueError("n_tilings must be positive")
        if self.tiles_per_dimension <= 1:
            raise ValueError("tiles_per_dimension must be greater than one")

    @property
    def n_features(self) -> int:
        """Return the total number of action-specific tile features."""
        return (
            self.n_actions
            * self.n_tilings
            * self.tiles_per_dimension
            * self.tiles_per_dimension
        )

    def active_indices(self, position: float, velocity: float, action: int) -> np.ndarray:
        """Return one active tile index per tiling."""
        if action < 0 or action >= self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions})")

        position_unit = self._normalize(position, self.position_range)
        velocity_unit = self._normalize(velocity, self.velocity_range)
        indices = np.empty(self.n_tilings, dtype=np.int64)
        tiles = self.tiles_per_dimension
        tiles_per_tiling = tiles * tiles
        action_offset = action * self.n_tilings * tiles_per_tiling

        for tiling in range(self.n_tilings):
            fraction = tiling / self.n_tilings
            position_shift = fraction / tiles
            velocity_shift = ((tiling * 3) % self.n_tilings) / self.n_tilings / tiles
            position_tile = min(int((position_unit + position_shift) * tiles), tiles - 1)
            velocity_tile = min(int((velocity_unit + velocity_shift) * tiles), tiles - 1)
            indices[tiling] = (
                action_offset
                + tiling * tiles_per_tiling
                + position_tile * tiles
                + velocity_tile
            )

        return indices

    @staticmethod
    def _normalize(value: float, bounds: tuple[float, float]) -> float:
        """Map a bounded scalar to the closed unit interval."""
        lower, upper = bounds
        if value < lower or value > upper:
            raise ValueError(f"value must be in [{lower}, {upper}]")
        return (value - lower) / (upper - lower)
