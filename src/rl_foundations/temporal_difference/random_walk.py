"""The small random-walk prediction task from Sutton & Barto Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class RandomWalk:
    """A symmetric one-dimensional random walk with two terminal states.

    Non-terminal states are numbered ``1`` through ``n_states``. State ``0`` is
    the left terminal and ``n_states + 1`` is the right terminal. A transition
    into the right terminal yields reward 1; every other transition yields 0.
    """

    n_states: int = 5

    def __post_init__(self) -> None:
        """Validate the number of non-terminal states."""
        if self.n_states <= 0:
            raise ValueError("n_states must be positive")

    @property
    def start_state(self) -> int:
        """Return the middle non-terminal state."""
        return (self.n_states + 1) // 2

    @property
    def right_terminal(self) -> int:
        """Return the right terminal-state index."""
        return self.n_states + 1

    @property
    def true_values(self) -> np.ndarray:
        """Return exact values under the equiprobable left/right policy."""
        denominator = self.n_states + 1
        return np.arange(1, self.n_states + 1, dtype=float) / denominator

    def step(
        self,
        state: int,
        rng: np.random.Generator,
    ) -> tuple[int, float, bool]:
        """Take one equiprobable left/right step from a non-terminal state."""
        if state <= 0 or state > self.n_states:
            raise ValueError(f"state must be in [1, {self.n_states}]")

        direction = -1 if rng.random() < 0.5 else 1
        next_state = state + direction
        terminal = next_state == 0 or next_state == self.right_terminal
        reward = 1.0 if next_state == self.right_terminal else 0.0
        return next_state, reward, terminal
