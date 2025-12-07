"""Short-corridor task from Sutton & Barto Chapter 13."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ShortCorridor:
    """A four-state corridor with reversed action effects in one state."""

    start_state: int = 0
    terminal_state: int = 3
    reversed_state: int = 1

    @property
    def n_actions(self) -> int:
        """Return left and right actions."""
        return 2

    def step(self, state: int, action: int) -> tuple[int, float, bool]:
        """Apply one corridor transition with reward -1 until termination."""
        if state < self.start_state or state >= self.terminal_state:
            raise ValueError(f"state must be in [0, {self.terminal_state})")
        if action < 0 or action >= self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions})")

        direction = -1 if action == 0 else 1
        if state == self.reversed_state:
            direction *= -1

        next_state = min(max(state + direction, self.start_state), self.terminal_state)
        terminal = next_state == self.terminal_state
        return next_state, -1.0, terminal
