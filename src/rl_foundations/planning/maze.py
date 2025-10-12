"""Small deterministic maze for tabular planning experiments."""

from __future__ import annotations

from dataclasses import dataclass, field

from rl_foundations.mdp.gridworld import Action


_ACTION_DELTAS = {
    Action.UP: (-1, 0),
    Action.RIGHT: (0, 1),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
}


@dataclass(frozen=True, slots=True)
class Maze:
    """A deterministic grid maze with a sparse terminal reward."""

    rows: int = 6
    columns: int = 9
    blocked_cells: frozenset[tuple[int, int]] = field(
        default_factory=lambda: frozenset(
            {
                (1, 2),
                (2, 2),
                (3, 2),
                (4, 2),
                (1, 5),
                (2, 5),
                (3, 5),
                (4, 5),
            }
        )
    )

    def __post_init__(self) -> None:
        """Validate maze dimensions and obstacle coordinates."""
        if self.rows < 2 or self.columns < 2:
            raise ValueError("maze dimensions must be at least 2x2")
        if any(
            row < 0 or row >= self.rows or column < 0 or column >= self.columns
            for row, column in self.blocked_cells
        ):
            raise ValueError("blocked cell is outside the maze")
        if self.start_position in self.blocked_cells or self.goal_position in self.blocked_cells:
            raise ValueError("start and goal must not be blocked")

    @property
    def n_states(self) -> int:
        """Return the number of grid states, including blocked cells."""
        return self.rows * self.columns

    @property
    def n_actions(self) -> int:
        """Return the number of cardinal actions."""
        return len(Action)

    @property
    def start_position(self) -> tuple[int, int]:
        """Return the lower-left start coordinate."""
        return self.rows - 1, 0

    @property
    def goal_position(self) -> tuple[int, int]:
        """Return the upper-right goal coordinate."""
        return 0, self.columns - 1

    @property
    def start_state(self) -> int:
        """Return the state index of the start coordinate."""
        return self._state(*self.start_position)

    @property
    def goal_state(self) -> int:
        """Return the state index of the goal coordinate."""
        return self._state(*self.goal_position)

    def step(self, state: int, action: int) -> tuple[int, float, bool]:
        """Apply one deterministic maze transition."""
        self._validate_state(state)
        try:
            action_enum = Action(action)
        except ValueError as exc:
            raise ValueError(f"action must be in [0, {self.n_actions})") from exc

        if state == self.goal_state:
            return self.goal_state, 0.0, True

        row, column = divmod(state, self.columns)
        row_delta, column_delta = _ACTION_DELTAS[action_enum]
        candidate = (
            min(max(row + row_delta, 0), self.rows - 1),
            min(max(column + column_delta, 0), self.columns - 1),
        )

        if candidate in self.blocked_cells:
            candidate = row, column

        next_state = self._state(*candidate)
        terminal = next_state == self.goal_state
        reward = 1.0 if terminal else 0.0
        return next_state, reward, terminal

    def _state(self, row: int, column: int) -> int:
        """Convert a row-column coordinate into a state index."""
        return row * self.columns + column

    def _validate_state(self, state: int) -> None:
        """Validate a state index."""
        if state < 0 or state >= self.n_states:
            raise ValueError(f"state must be in [0, {self.n_states})")
