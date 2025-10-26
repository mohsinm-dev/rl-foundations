"""Nonstationary maze used to compare Dyna-Q and Dyna-Q+."""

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
class ChangingMaze:
    """A maze whose barrier moves to reveal a much shorter route."""

    rows: int = 6
    columns: int = 9
    change_step: int = 2_000

    def __post_init__(self) -> None:
        """Validate dimensions and the change time."""
        if self.rows < 4 or self.columns < 4:
            raise ValueError("changing maze must be at least 4x4")
        if self.change_step <= 0:
            raise ValueError("change_step must be positive")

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
        """Return the upper-left goal state."""
        return 0

    def blocked_cells(self, time_step: int) -> frozenset[tuple[int, int]]:
        """Return the barrier configuration active at ``time_step``."""
        if time_step < 0:
            raise ValueError("time_step must be non-negative")

        barrier_row = self.rows // 2
        if time_step < self.change_step:
            return frozenset((barrier_row, column) for column in range(self.columns - 1))

        return frozenset((barrier_row, column) for column in range(1, self.columns))

    def step(self, state: int, action: int, *, time_step: int) -> tuple[int, float, bool]:
        """Apply one transition using the barrier active at the current time."""
        self._validate_state(state)
        try:
            action_enum = Action(action)
        except ValueError as exc:
            raise ValueError(f"action must be in [0, {self.n_actions})") from exc

        row, column = divmod(state, self.columns)
        row_delta, column_delta = _ACTION_DELTAS[action_enum]
        candidate = (
            min(max(row + row_delta, 0), self.rows - 1),
            min(max(column + column_delta, 0), self.columns - 1),
        )

        if candidate in self.blocked_cells(time_step):
            candidate = row, column

        next_state = candidate[0] * self.columns + candidate[1]
        terminal = next_state == self.goal_state
        reward = 1.0 if terminal else 0.0
        return next_state, reward, terminal

    def _validate_state(self, state: int) -> None:
        """Validate a state index."""
        if state < 0 or state >= self.n_states:
            raise ValueError(f"state must be in [0, {self.n_states})")
