"""The cliff-walking control task from Sutton & Barto Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass

from rl_foundations.mdp.gridworld import Action


_ACTION_DELTAS = {
    Action.UP: (-1, 0),
    Action.RIGHT: (0, 1),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
}


@dataclass(frozen=True, slots=True)
class CliffWalking:
    """A rectangular grid with a high-cost cliff between start and goal.

    The default task is the 4x12 environment from Sutton & Barto. Every step
    receives reward -1. Entering a cliff cell receives reward -100 and returns
    the agent to the start without terminating the episode.
    """

    rows: int = 4
    columns: int = 12

    def __post_init__(self) -> None:
        """Validate dimensions required for a start, cliff, and goal row."""
        if self.rows < 2:
            raise ValueError("rows must be at least two")
        if self.columns < 3:
            raise ValueError("columns must be at least three")

    @property
    def n_states(self) -> int:
        """Return the number of grid states."""
        return self.rows * self.columns

    @property
    def n_actions(self) -> int:
        """Return the number of cardinal actions."""
        return len(Action)

    @property
    def start_state(self) -> int:
        """Return the lower-left start state."""
        return (self.rows - 1) * self.columns

    @property
    def goal_state(self) -> int:
        """Return the lower-right goal state."""
        return self.rows * self.columns - 1

    @property
    def cliff_states(self) -> frozenset[int]:
        """Return cliff cells between start and goal."""
        row_start = self.start_state
        return frozenset(range(row_start + 1, self.goal_state))

    def step(self, state: int, action: int) -> tuple[int, float, bool]:
        """Apply one deterministic transition from ``state`` using ``action``."""
        self._validate_state(state)
        try:
            action_enum = Action(action)
        except ValueError as exc:
            raise ValueError(f"action must be in [0, {self.n_actions})") from exc

        if state == self.goal_state:
            return self.goal_state, 0.0, True

        row, column = divmod(state, self.columns)
        row_delta, column_delta = _ACTION_DELTAS[action_enum]
        next_row = min(max(row + row_delta, 0), self.rows - 1)
        next_column = min(max(column + column_delta, 0), self.columns - 1)
        next_state = next_row * self.columns + next_column

        if next_state in self.cliff_states:
            return self.start_state, -100.0, False
        if next_state == self.goal_state:
            return self.goal_state, -1.0, True

        return next_state, -1.0, False

    def _validate_state(self, state: int) -> None:
        """Validate a grid-state index."""
        if state < 0 or state >= self.n_states:
            raise ValueError(f"state must be in [0, {self.n_states})")
