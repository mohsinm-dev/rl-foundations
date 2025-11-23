"""Continuous Mountain Car control task from Sutton & Barto Chapter 10."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class MountainCar:
    """A deterministic car that must build momentum to reach the hilltop."""

    min_position: float = -1.2
    max_position: float = 0.5
    max_speed: float = 0.07
    start_position: float = -0.5

    @property
    def n_actions(self) -> int:
        """Return reverse, neutral, and forward actions."""
        return 3

    def start_state(self) -> tuple[float, float]:
        """Return the fixed initial position and zero velocity."""
        return self.start_position, 0.0

    def step(
        self,
        position: float,
        velocity: float,
        action: int,
    ) -> tuple[float, float, float, bool]:
        """Advance the car by one deterministic physics step."""
        if action < 0 or action >= self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions})")
        if position < self.min_position or position > self.max_position:
            raise ValueError("position is outside the environment bounds")
        if velocity < -self.max_speed or velocity > self.max_speed:
            raise ValueError("velocity is outside the environment bounds")

        force = action - 1
        next_velocity = velocity + 0.001 * force - 0.0025 * np.cos(3.0 * position)
        next_velocity = float(np.clip(next_velocity, -self.max_speed, self.max_speed))
        next_position = float(np.clip(position + next_velocity, self.min_position, self.max_position))

        if next_position == self.min_position and next_velocity < 0.0:
            next_velocity = 0.0

        terminal = next_position >= self.max_position
        return next_position, next_velocity, -1.0, terminal
